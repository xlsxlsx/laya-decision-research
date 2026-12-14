"""Matched-budget ordinal RPS training from original Laya on helpfulness."""

from __future__ import annotations

import json
import math
import random
import time
from datetime import datetime, timezone

import torch
from laya import load
from safetensors.torch import save_file

from evaluate_helpsteer2 import ROOT, model_identity, predict_rows, score_rows
from prepare_helpsteer2_ordinal import MANIFEST as STUDY_MANIFEST, read_study_split
from retrieve_banking77_candidates import sha256_file
from train_banking77 import write_json
from train_helpsteer2 import (EPOCHS, GRAD_ACCUM, MANIFEST, MICRO_BATCH, SEED,
                             training_items)
from train_typed_decisions import collate

RUN = ROOT / "artifacts/helpsteer2/ordinal_rps"
CHECKPOINT = RUN / "best_checkpoint"
SUMMARY = ROOT / "reports/helpsteer2_ordinal_training.json"
LOSS = "ordinal_rps_cdf_mse_4_cutpoints"


def ordinal_rps_loss(logits, target, mask):
    if logits.shape[-1] != 5 or target.shape != logits.shape or not bool(mask.all()):
        raise ValueError("RPS requires five valid ordered levels")
    p = torch.softmax(logits.float(), dim=-1)
    delta = torch.cumsum(p, dim=-1)[..., :4] - torch.cumsum(target.float(), dim=-1)[..., :4]
    return delta.square().mean()


def save_checkpoint(agent, epoch, metrics, starting_sha):
    CHECKPOINT.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().float().contiguous().cpu()
             for key, value in agent.model.state_dict().items()}
    save_file(state, str(CHECKPOINT / "model.safetensors"))
    agent.model.encoder.config.save_pretrained(CHECKPOINT / "encoder")
    agent.tok.save_pretrained(CHECKPOINT / "tokenizer")
    cfg = dict(agent.cfg)
    cfg.update(fine_tuned=True, model_name="laya-helpsteer2-helpfulness-ordinal-rps",
               parent_model_sha256=starting_sha)
    write_json(CHECKPOINT / "rl_agent_config.json", cfg)
    model_sha = sha256_file(CHECKPOINT / "model.safetensors")
    write_json(CHECKPOINT / "checkpoint_meta.json", {
        "epoch": epoch, "model_sha256": model_sha, "selection_metric": "validation MAE",
        "validation_mae": metrics["mae"], "serialization_dtype": "float32", "loss": LOSS,
        "manifest_sha256": sha256_file(MANIFEST),
        "study_manifest_sha256": sha256_file(STUDY_MANIFEST),
    })
    return model_sha


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    train, manifest = read_study_split("train")
    validation, checked_manifest = read_study_split("validation")
    if manifest != checked_manifest or {r["prompt_group_id"] for r in train} & \
            {r["prompt_group_id"] for r in validation}:
        raise ValueError("Frozen study or training/validation groups differ")
    if SUMMARY.exists():
        old = json.loads(SUMMARY.read_text(encoding="utf-8"))
        if old["manifest_sha256"] != sha256_file(MANIFEST) or \
                old["study_manifest_sha256"] != sha256_file(STUDY_MANIFEST) or \
                old["selected_model_sha256"] != sha256_file(CHECKPOINT / "model.safetensors"):
            raise ValueError("Existing completed RPS experiment changed")
        print("Verified completed ordinal RPS training; no retraining", flush=True)
        return
    if CHECKPOINT.exists() or (RUN / "history.json").exists():
        raise FileExistsError("Preserving incomplete ordinal training")
    model_path, base_id = model_identity("base")
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    agent = load(model_path, device="cuda")
    if agent.device.type != "cuda":
        raise RuntimeError("Model did not load on CUDA")
    model = agent.model
    model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.head_checkpointing = True
    items = training_items(train, agent)
    encoder = [p for name, p in model.named_parameters() if name.startswith("encoder.")]
    head = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
    optimizer = torch.optim.AdamW([
        {"params": encoder, "lr": 2.5e-5}, {"params": head, "lr": 1e-4},
    ], weight_decay=0.01)
    micro_steps = math.ceil(len(items) / MICRO_BATCH)
    updates = math.ceil(micro_steps / GRAD_ACCUM)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=updates * EPOCHS,
                                                          eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=agent.dtype == torch.float16)
    RUN.mkdir(parents=True, exist_ok=True)
    best_mae, best_epoch, best_sha = float("inf"), None, None
    history = []
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    print(f"HelpSteer2 ordinal RPS train={len(train)} validation={len(validation)} "
          f"epochs={EPOCHS} updates/epoch={updates} seed={SEED}", flush=True)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = list(range(len(items)))
        random.Random(SEED + epoch).shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for step in range(micro_steps):
            indices = order[step * MICRO_BATCH:(step + 1) * MICRO_BATCH]
            ids, attention, markers, mask, qtype, target = collate(
                [items[i] for i in indices], agent.tok.pad_token_id, agent.device)
            with torch.autocast("cuda", dtype=agent.dtype):
                logits, act = model(ids, attention, markers, mask, qtype)
            loss = ordinal_rps_loss(logits, target, mask) + 0.0 * act.float().sum()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite ordinal training loss")
            divisor = min(GRAD_ACCUM, micro_steps - (step // GRAD_ACCUM) * GRAD_ACCUM)
            scaler.scale(loss / divisor).backward()
            losses.append(loss.item())
            if (step + 1) % GRAD_ACCUM == 0 or step + 1 == micro_steps:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            if (step + 1) % 250 == 0 or step + 1 == micro_steps:
                print(f"RPS epoch={epoch} step={step+1}/{micro_steps} "
                      f"loss={sum(losses[-250:])/min(250,len(losses)):.5f} "
                      f"minutes={(time.perf_counter()-started)/60:.1f}", flush=True)
        predictions = predict_rows(agent, validation)
        metrics = score_rows(predictions)
        path = RUN / f"epoch_{epoch}_validation_predictions.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in predictions:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        entry = {"epoch": epoch, "train_loss": sum(losses)/len(losses),
                 "validation_mae": metrics["mae"], "validation_rmse": metrics["rmse"],
                 "validation_predictions_sha256": sha256_file(path),
                 "elapsed_minutes": (time.perf_counter()-started)/60}
        history.append(entry)
        if metrics["mae"] < best_mae:
            best_mae, best_epoch = metrics["mae"], epoch
            best_sha = save_checkpoint(agent, epoch, metrics, base_id["model_sha256"])
        write_json(RUN / "history.json", history)
        print(json.dumps({**entry, "selected_epoch_so_far": best_epoch}), flush=True)
    summary = {
        "dataset": "nvidia/HelpSteer2", "task": "human helpfulness ordinal SCORE 0-4",
        "seed": SEED, "epochs": EPOCHS, "micro_batch": MICRO_BATCH,
        "gradient_accumulation": GRAD_ACCUM, "optimizer_updates_per_epoch": updates,
        "lr_encoder": 2.5e-5, "lr_head": 1e-4, "optimizer": "AdamW", "weight_decay": 0.01,
        "loss": LOSS, "scheduler": "cosine", "training_cases": len(train),
        "validation_cases": len(validation), "manifest_sha256": sha256_file(MANIFEST),
        "study_manifest_sha256": sha256_file(STUDY_MANIFEST),
        "source_model": base_id, "selected_epoch": best_epoch,
        "selection_metric": "minimum validation expected-score MAE",
        "selected_model_sha256": best_sha, "serialization_dtype": "float32",
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)).replace("\\", "/"),
        "history": history, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated()/2**30,
        "elapsed_minutes": (time.perf_counter()-started)/60,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "training_script_sha256": sha256_file(ROOT / "scripts/train_helpsteer2_ordinal.py"),
    }
    write_json(SUMMARY, summary)
    print(json.dumps({"selected_epoch": best_epoch, "summary": str(SUMMARY)}), flush=True)


if __name__ == "__main__":
    main()
