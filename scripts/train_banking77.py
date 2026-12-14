"""Fine-tune original English Laya on frozen BANKING77 eight-choice training rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from laya import load
from laya.common import QTYPES, build_sequence, render_options
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_banking77_base import DATA, MANIFEST, MODEL_ID, MODEL_REVISION, ROOT, score  # noqa: E402
from train_typed_decisions import collate  # noqa: E402

RUN_DIR = ROOT / "artifacts" / "banking77" / "sft"
CHECKPOINT = RUN_DIR / "best_checkpoint"
SUMMARY = ROOT / "reports" / "banking77_sft_training.json"
SEED = 20260924


def write_json(path: Path, value: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_frozen() -> tuple[list[dict], list[dict], dict, str]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    data_sha = hashlib.sha256(DATA.read_bytes()).hexdigest()
    baseline = json.loads((ROOT / "reports" / "banking77_base_candidate8.json").read_text(
        encoding="utf-8"))
    if data_sha != baseline["derived_data_sha256"]:
        raise ValueError("Derived data no longer matches frozen base benchmark")
    if hashlib.sha256(MANIFEST.read_bytes()).hexdigest() != baseline["manifest_sha256"]:
        raise ValueError("Split manifest no longer matches frozen base benchmark")
    if manifest["source_commit"] != baseline["source_commit"]:
        raise ValueError("Source commit mismatch")
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line]
    train = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "validation"]
    if len(train) != 6993 or len(validation) != 1997:
        raise ValueError("Unexpected frozen training/validation counts")
    if {row["source_id"] for row in train} & {row["source_id"] for row in validation}:
        raise ValueError("Train/validation case overlap")
    return train, validation, manifest, data_sha


def training_items(rows: list[dict], agent) -> list[dict]:
    items = []
    for row in rows:
        question = {"t": "choice", "ins": row["instructions"], "crit": row["criteria"]}
        ids, markers = build_sequence(agent.tok, row["state"], question,
                                      agent.cfg["max_len"], agent.cfg["head_max_len"])
        keys = list(row["criteria"])
        if len(markers) != 8 or len(render_options(question)) != 8:
            raise ValueError(f"Truncated option markers: {row['id']}")
        target = [float(key == row["gold"]) for key in keys]
        items.append({"ids": ids, "markers": markers, "qtype": QTYPES["choice"],
                      "target": target})
    return items


def predict_validation(agent, rows: list[dict]) -> dict:
    agent.model.eval()
    predictions = []
    with torch.inference_mode():
        for row in rows:
            question = {"intent": {"type": "choice", "instructions": row["instructions"],
                                   "criteria": row["criteria"]}}
            answer = agent.predict(row["state"], question)["answers"]["intent"]
            keys = list(row["criteria"])
            probs = [float(answer["probabilities"][key]) for key in keys]
            total = sum(probs)
            probs = [p / total for p in probs]
            prediction_key = keys[max(range(len(keys)), key=probs.__getitem__)]
            predictions.append({
                "id": row["id"], "state": row["state"],
                "gold_intent": row["gold_intent"],
                "candidate_intents": row["candidate_intents"],
                "prediction_intent": row["candidate_intents"][keys.index(prediction_key)],
                "probabilities": probs, "latency_ms": 0.0,
            })
    return score(predictions)


def save_checkpoint(agent, epoch: int, metrics: dict, data_sha: str) -> str:
    CHECKPOINT.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().half().contiguous().cpu()
             for key, value in agent.model.state_dict().items()}
    save_file(state, str(CHECKPOINT / "model.safetensors"))
    agent.model.encoder.config.save_pretrained(CHECKPOINT / "encoder")
    agent.tok.save_pretrained(CHECKPOINT / "tokenizer")
    cfg = dict(agent.cfg)
    cfg["fine_tuned"] = True
    cfg["model_name"] = "laya-banking77-candidate8-local-sft"
    cfg["source_model_revision"] = MODEL_REVISION
    write_json(CHECKPOINT / "rl_agent_config.json", cfg)
    model_sha = hashlib.sha256((CHECKPOINT / "model.safetensors").read_bytes()).hexdigest()
    write_json(CHECKPOINT / "checkpoint_meta.json", {
        "epoch": epoch, "selection_metric": "validation_brier_8way",
        "validation_brier_8way": metrics["brier_8way"],
        "validation_accuracy": metrics["accuracy"],
        "data_sha256": data_sha, "model_sha256": model_sha,
        "split_manifest": str(MANIFEST.relative_to(ROOT)).replace("\\", "/"),
    })
    return model_sha


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    args = parser.parse_args()
    if min(args.epochs, args.micro_batch, args.grad_accum) < 1:
        parser.error("epochs, micro-batch and grad-accum must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    train, validation, manifest, data_sha = read_frozen()
    model_dir = snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True,
                                  allow_patterns=["rl_agent_config.json", "model.safetensors",
                                                  "tokenizer/*", "encoder/*"])
    agent = load(model_dir, device="cuda")
    if agent.device.type != "cuda":
        raise RuntimeError("Original model did not load on CUDA")
    model = agent.model
    model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.head_checkpointing = True
    items = training_items(train, agent)
    encoder = [p for name, p in model.named_parameters() if name.startswith("encoder.")]
    head = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
    optimizer = torch.optim.AdamW([
        {"params": encoder, "lr": 2.5e-5},
        {"params": head, "lr": 1e-4},
    ], weight_decay=0.01)
    updates_per_epoch = math.ceil(math.ceil(len(items) / args.micro_batch) / args.grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=updates_per_epoch * args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=agent.dtype == torch.float16)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    history = []
    best_brier = float("inf")
    best_model_sha = None
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    print(f"BANKING77 train={len(train)} validation={len(validation)} calibration=1002 "
          f"test=3080; epochs={args.epochs}; micro_batch={args.micro_batch}; "
          f"grad_accum={args.grad_accum}; dtype={agent.dtype}", flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(items)))
        random.Random(SEED + epoch).shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        micro_steps = math.ceil(len(order) / args.micro_batch)
        for step in range(micro_steps):
            indices = order[step * args.micro_batch:(step + 1) * args.micro_batch]
            ids, attention, markers, mask, qtype, target = collate(
                [items[i] for i in indices], agent.tok.pad_token_id, agent.device)
            with torch.autocast("cuda", dtype=agent.dtype):
                logits, act = model(ids, attention, markers, mask, qtype)
            log_probs = torch.log_softmax(logits.float().masked_fill(~mask, -1e4), dim=-1)
            loss = -(target * log_probs).sum(dim=-1).mean() + 0.0 * act.float().sum()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch={epoch}, step={step}")
            divisor = min(args.grad_accum,
                          micro_steps - (step // args.grad_accum) * args.grad_accum)
            scaler.scale(loss / divisor).backward()
            losses.append(loss.item())
            if (step + 1) % args.grad_accum == 0 or step + 1 == micro_steps:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            if (step + 1) % 100 == 0:
                print(f"epoch={epoch} micro_steps={step + 1}/{micro_steps} "
                      f"loss={sum(losses[-100:]) / min(100, len(losses)):.4f}", flush=True)
        validation_metrics = predict_validation(agent, validation)
        entry = {"epoch": epoch, "train_ce": sum(losses) / len(losses),
                 "validation_accuracy": validation_metrics["accuracy"],
                 "validation_macro_f1_77": validation_metrics["macro_f1_77"],
                 "validation_brier_8way": validation_metrics["brier_8way"],
                 "validation_nll": validation_metrics["nll"],
                 "elapsed_minutes": (time.perf_counter() - started) / 60}
        history.append(entry)
        print(json.dumps(entry), flush=True)
        if validation_metrics["brier_8way"] < best_brier:
            best_brier = validation_metrics["brier_8way"]
            best_model_sha = save_checkpoint(agent, epoch, validation_metrics, data_sha)
            print(f"saved best checkpoint: epoch {epoch}, sha256={best_model_sha}", flush=True)
        write_json(RUN_DIR / "train_history.json", history)

    selected = json.loads((CHECKPOINT / "checkpoint_meta.json").read_text(encoding="utf-8"))
    summary = {
        "dataset": "BANKING77", "source_commit": manifest["source_commit"],
        "data_sha256": data_sha,
        "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "source_model": MODEL_ID, "source_model_revision": MODEL_REVISION,
        "seed": SEED, "train_count": len(train), "validation_count": len(validation),
        "calibration_count": 1002, "test_count": 3080,
        "epochs": args.epochs, "micro_batch": args.micro_batch,
        "gradient_accumulation": args.grad_accum,
        "effective_batch": args.micro_batch * args.grad_accum,
        "optimizer": "AdamW", "loss": "hard-label cross entropy",
        "lr_encoder": 2.5e-5, "lr_head": 1e-4,
        "checkpoint_selection": "minimum validation eight-way one-hot Brier",
        "selected_epoch": selected["epoch"], "selected_model_sha256": best_model_sha,
        "history": history,
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "elapsed_minutes": (time.perf_counter() - started) / 60,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(SUMMARY, summary)
    print(json.dumps({"selected_epoch": selected["epoch"],
                      "selected_model_sha256": best_model_sha,
                      "elapsed_minutes": summary["elapsed_minutes"],
                      "summary": str(SUMMARY)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
