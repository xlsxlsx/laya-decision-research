"""Train original Laya's score head on frozen human helpfulness ratings."""

from __future__ import annotations

import json
import math
import random
import time
from datetime import datetime, timezone

import torch
from laya import load
from laya.common import QTYPES, build_sequence, render_options
from safetensors.torch import save_file

from evaluate_helpsteer2 import (ROOT, assert_full_context, model_identity, predict_rows, read_frozen,
                                score_rows)
from retrieve_banking77_candidates import sha256_file
from train_banking77 import write_json
from train_typed_decisions import collate

SEED = 20261116
EPOCHS = 3
MICRO_BATCH = 4
GRAD_ACCUM = 8
RUN = ROOT / "artifacts/helpsteer2/sft"
CHECKPOINT = RUN / "best_checkpoint"
SUMMARY = ROOT / "reports/helpsteer2_sft_training.json"
MANIFEST = ROOT / "reports/helpsteer2_manifest.json"


def training_items(rows, agent):
    items = []
    for row in rows:
        assert_full_context(agent, row)
        question = row["question"]
        internal = {"t": "score", "ins": question["instructions"], "crit": question["criteria"]}
        ids, markers = build_sequence(agent.tok, row["state"], internal,
                                      agent.cfg["max_len"], agent.cfg["head_max_len"])
        if len(markers) != 5 or len(render_options(internal)) != 5:
            raise ValueError(f"Truncated score options: {row['id']}")
        target = row["target_probabilities"]
        if len(target) != 5 or sum(target) != 1 or target[int(row["target_score"])] != 1:
            raise ValueError("Expected original integer helpfulness label as one-hot target")
        items.append({"ids": ids, "markers": markers, "qtype": QTYPES["score"],
                      "target": target})
    return items


def save_checkpoint(agent, epoch, metrics, starting_sha):
    CHECKPOINT.mkdir(parents=True, exist_ok=True)
    # Keep optimizer-updated precision; avoid the extra FP16 serialization step
    # that caused small live-versus-reloaded differences in the earlier pilot.
    state = {key: value.detach().float().contiguous().cpu()
             for key, value in agent.model.state_dict().items()}
    save_file(state, str(CHECKPOINT / "model.safetensors"))
    agent.model.encoder.config.save_pretrained(CHECKPOINT / "encoder")
    agent.tok.save_pretrained(CHECKPOINT / "tokenizer")
    cfg = dict(agent.cfg)
    cfg.update(fine_tuned=True, model_name="laya-helpsteer2-helpfulness-score",
               parent_model_sha256=starting_sha)
    write_json(CHECKPOINT / "rl_agent_config.json", cfg)
    model_sha = sha256_file(CHECKPOINT / "model.safetensors")
    write_json(CHECKPOINT / "checkpoint_meta.json", {
        "epoch": epoch, "model_sha256": model_sha, "selection_metric": "validation MAE",
        "validation_mae": metrics["mae"], "serialization_dtype": "float32",
        "manifest_sha256": sha256_file(MANIFEST),
    })
    return model_sha


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    train, manifest = read_frozen("train")
    validation, other_manifest = read_frozen("validation")
    if manifest != other_manifest or {r["prompt_group_id"] for r in train} & \
            {r["prompt_group_id"] for r in validation}:
        raise ValueError("Frozen prompt groups overlap")
    if SUMMARY.exists():
        old = json.loads(SUMMARY.read_text(encoding="utf-8"))
        if old["manifest_sha256"] != sha256_file(MANIFEST) or \
                old["selected_model_sha256"] != sha256_file(CHECKPOINT / "model.safetensors"):
            raise ValueError("Existing completed experiment changed")
        print("Verified existing HelpSteer2 SFT; no retraining", flush=True)
        return
    if CHECKPOINT.exists() or (RUN / "history.json").exists():
        raise FileExistsError("Preserving incomplete training run")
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
    print(f"HelpSteer2 SCORE train={len(train)} val={len(validation)} epochs={EPOCHS} "
          f"updates/epoch={updates} dtype={agent.dtype}", flush=True)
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
            logp = torch.log_softmax(logits.float().masked_fill(~mask, -1e4), dim=-1)
            loss = -(target * logp).sum(dim=-1).mean() + 0.0 * act.float().sum()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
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
                print(f"epoch={epoch} step={step+1}/{micro_steps} "
                      f"CE={sum(losses[-250:])/min(250,len(losses)):.4f} "
                      f"minutes={(time.perf_counter()-started)/60:.1f}", flush=True)
        predictions = predict_rows(agent, validation)
        metrics = score_rows(predictions)
        # Preserve the exact predictions used for model selection.
        path = RUN / f"epoch_{epoch}_validation_predictions.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in predictions:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        entry = {"epoch": epoch, "train_ce": sum(losses)/len(losses),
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
        "loss": "cross entropy against original consensus integer rating",
        "scheduler": "cosine", "training_cases": len(train),
        "validation_cases": len(validation), "manifest_sha256": sha256_file(MANIFEST),
        "source_model": base_id, "selected_epoch": best_epoch,
        "selection_metric": "minimum validation expected-score MAE",
        "selected_model_sha256": best_sha, "serialization_dtype": "float32",
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)).replace("\\", "/"),
        "history": history, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated()/2**30,
        "elapsed_minutes": (time.perf_counter()-started)/60,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(SUMMARY, summary)
    print(json.dumps({"selected_epoch": best_epoch, "summary": str(SUMMARY)}), flush=True)


if __name__ == "__main__":
    main()
