"""Train CLINC150 SFT or a matched ordinary/hard one-epoch continuation."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from laya import load
from safetensors.torch import save_file

from evaluate_clinc150 import (frozen_data, model_identity, predict_rows, read_jsonl,
                               score150)
from prepare_clinc150 import MANIFEST, ROOT
from retrieve_banking77_candidates import sha256_file
from train_banking77 import training_items, write_json
from train_typed_decisions import collate


def save_checkpoint(agent, checkpoint: Path, epoch: int, metrics: dict,
                    mode: str, seed: int, starting_sha: str) -> str:
    checkpoint.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().half().contiguous().cpu()
             for key, value in agent.model.state_dict().items()}
    save_file(state, str(checkpoint / "model.safetensors"))
    agent.model.encoder.config.save_pretrained(checkpoint / "encoder")
    agent.tok.save_pretrained(checkpoint / "tokenizer")
    cfg = dict(agent.cfg)
    cfg.update(fine_tuned=True, model_name=f"laya-clinc150-{mode}-local",
               parent_model_sha256=starting_sha)
    write_json(checkpoint / "rl_agent_config.json", cfg)
    model_sha = sha256_file(checkpoint / "model.safetensors")
    write_json(checkpoint / "checkpoint_meta.json", {
        "mode": mode, "seed": seed, "epoch": epoch, "model_sha256": model_sha,
        "selection_metric": "validation non-oracle end-to-end 150-class Brier",
        "validation_brier_150": metrics["brier_150_end_to_end"],
        "validation_accuracy": metrics["end_to_end_accuracy"],
        "data_manifest_sha256": sha256_file(MANIFEST),
    })
    return model_sha


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("sft", "control", "hard"), required=True)
    parser.add_argument("--seed", type=int, default=20261115)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    validation, categories, checked_manifest = frozen_data("validation")
    if manifest != checked_manifest:
        raise AssertionError("Data manifest changed during load")
    training_name = "train_hard8" if args.mode == "hard" else "train_random8"
    entry = manifest["files"][training_name]
    training_path = ROOT / entry["path"]
    if sha256_file(training_path) != entry["sha256"]:
        raise ValueError("Frozen CLINC150 training data changed")
    train = read_jsonl(training_path)
    if len(train) != 13495 or any(row["split"] != "train" or row["gold_intent"] not in
                                  row["candidate_intents"] for row in train):
        raise ValueError("Invalid gradient training split")
    if {row["source_id"] for row in train} & {row["source_id"] for row in validation}:
        raise ValueError("Training and validation overlap")
    if args.mode == "hard":
        control_entry = manifest["files"]["train_random8"]
        control_path = ROOT / control_entry["path"]
        if sha256_file(control_path) != control_entry["sha256"]:
            raise ValueError("Control training data changed")
        control_rows = read_jsonl(control_path)
        if len(control_rows) != len(train) or any(
                a["source_id"] != b["source_id"] or a["gold_intent"] != b["gold_intent"] or
                a["candidate_intents"].index(a["gold_intent"]) !=
                b["candidate_intents"].index(b["gold_intent"])
                for a, b in zip(control_rows, train)):
            raise ValueError("Hard and ordinary training cases/gold positions are not paired")

    summary_path = ROOT / "reports" / f"clinc150_{args.mode}_training.json"
    run_dir = ROOT / "artifacts" / "clinc150" / args.mode
    checkpoint = run_dir / "best_checkpoint"
    if summary_path.exists():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        if previous["seed"] != args.seed or previous["training_data_sha256"] != entry["sha256"] or \
                previous["selected_model_sha256"] != sha256_file(checkpoint / "model.safetensors"):
            raise ValueError("Existing completed training differs from requested run")
        print(f"Verified completed CLINC150 {args.mode}; training skipped", flush=True)
        return
    if checkpoint.exists() or (run_dir / "train_history.json").exists():
        raise FileExistsError("Incomplete experiment exists; preserve it before starting a new run")
    source_mode = "base" if args.mode == "sft" else "sft"
    model_path, source_identity = model_identity(source_mode)
    starting_sha = source_identity["model_sha256"]
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    agent = load(model_path, device="cuda")
    if agent.device.type != "cuda":
        raise RuntimeError("Starting Laya did not load on CUDA")
    model = agent.model
    model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.head_checkpointing = True
    items = training_items(train, agent)
    epochs = 4 if args.mode == "sft" else 1
    lr_encoder, lr_head = (2.5e-5, 1e-4) if args.mode == "sft" else (1e-5, 4e-5)
    micro_batch, grad_accum = 4, 8
    encoder = [p for name, p in model.named_parameters() if name.startswith("encoder.")]
    head = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
    optimizer = torch.optim.AdamW([
        {"params": encoder, "lr": lr_encoder}, {"params": head, "lr": lr_head},
    ], weight_decay=0.01)
    micro_steps = math.ceil(len(items) / micro_batch)
    updates_per_epoch = math.ceil(micro_steps / grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=updates_per_epoch * epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=agent.dtype == torch.float16)
    history = []
    best_brier = float("inf")
    best_epoch = None
    best_sha = None
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"CLINC150 mode={args.mode} seed={args.seed} train={len(items)} "
          f"validation={len(validation)} epochs={epochs} updates/epoch={updates_per_epoch} "
          f"dtype={agent.dtype}", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(items)))
        random.Random(args.seed + epoch).shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for step in range(micro_steps):
            indices = order[step * micro_batch:(step + 1) * micro_batch]
            ids, attention, markers, mask, qtype, target = collate(
                [items[index] for index in indices], agent.tok.pad_token_id, agent.device)
            with torch.autocast("cuda", dtype=agent.dtype):
                logits, act = model(ids, attention, markers, mask, qtype)
            log_probs = torch.log_softmax(logits.float().masked_fill(~mask, -1e4), dim=-1)
            loss = -(target * log_probs).sum(dim=-1).mean() + 0.0 * act.float().sum()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch={epoch}, step={step}")
            divisor = min(grad_accum, micro_steps - (step // grad_accum) * grad_accum)
            scaler.scale(loss / divisor).backward()
            losses.append(loss.item())
            if (step + 1) % grad_accum == 0 or step + 1 == micro_steps:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            if (step + 1) % 400 == 0 or step + 1 == micro_steps:
                print(f"{args.mode} epoch={epoch} step={step + 1}/{micro_steps} "
                      f"loss={sum(losses[-400:])/min(400,len(losses)):.4f} "
                      f"minutes={(time.perf_counter()-started)/60:.1f}", flush=True)
        metrics = score150(predict_rows(agent, validation), categories)
        entry_history = {"epoch": epoch, "train_ce": sum(losses) / len(losses),
                         "validation_accuracy": metrics["end_to_end_accuracy"],
                         "validation_macro_f1_150": metrics["macro_f1_150_end_to_end"],
                         "validation_brier_150": metrics["brier_150_end_to_end"],
                         "validation_nll_on_hits": metrics["nll_on_retrieval_hits"],
                         "elapsed_minutes": (time.perf_counter() - started) / 60}
        history.append(entry_history)
        print(json.dumps(entry_history), flush=True)
        if metrics["brier_150_end_to_end"] < best_brier:
            best_brier = metrics["brier_150_end_to_end"]
            best_epoch = epoch
            best_sha = save_checkpoint(agent, checkpoint, epoch, metrics,
                                       args.mode, args.seed, starting_sha)
            print(f"Saved selected checkpoint epoch={epoch} sha256={best_sha}", flush=True)
        write_json(run_dir / "train_history.json", history)
    summary = {
        "dataset": "CLINC150 full", "mode": args.mode, "seed": args.seed,
        "source_commit": manifest["source_commit"], "source_model": source_identity,
        "starting_checkpoint_sha256": starting_sha,
        "training_data_sha256": entry["sha256"], "data_manifest_sha256": sha256_file(MANIFEST),
        "training_cases": len(train), "validation_cases": len(validation),
        "calibration_cases": 1500, "test_cases": 4500,
        "epochs": epochs, "micro_batch": micro_batch, "gradient_accumulation": grad_accum,
        "optimizer_updates_per_epoch": updates_per_epoch, "lr_encoder": lr_encoder,
        "lr_head": lr_head, "optimizer": "AdamW", "weight_decay": 0.01,
        "loss": "hard-label cross entropy", "scheduler": "cosine", "history": history,
        "selection_metric": "minimum validation non-oracle end-to-end 150-class Brier",
        "selected_epoch": best_epoch, "selected_model_sha256": best_sha,
        "checkpoint": str(checkpoint.relative_to(ROOT)).replace("\\", "/"),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "elapsed_minutes": (time.perf_counter() - started) / 60,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(summary_path, summary)
    print(json.dumps({"mode": args.mode, "selected_epoch": best_epoch,
                      "selected_model_sha256": best_sha,
                      "elapsed_minutes": summary["elapsed_minutes"],
                      "summary": str(summary_path)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
