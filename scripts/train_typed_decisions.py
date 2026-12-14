"""Single-GPU supervised fine-tuning with a case-level 70/20/10 split."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
from safetensors.torch import save_file

from laya import load
from laya.common import QTYPES, build_sequence, render_options

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_typed_decisions import DATASET_ID, DATASET_REVISION, MODEL_ID, MODEL_REVISION, score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEED = 20260924
MANIFEST = ROOT / "reports" / "typed_decisions_split_7_2_1.json"
RUN_DIR = ROOT / "artifacts" / "typed_decisions_sft"
CHECKPOINT = RUN_DIR / "best_checkpoint"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def dataset_rows(split):
    data = load_dataset(DATASET_ID, "all", split=split, revision=DATASET_REVISION)
    return [dict(row) for row in data]


def create_split(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["workflow"]].append(row)
    rng = random.Random(SEED)
    parts = {name: [] for name in ("train", "validation", "test_10")}
    for workflow, group in sorted(grouped.items()):
        if len(group) != 300:
            raise RuntimeError(f"Expected 300 original training cases for {workflow}")
        group = sorted(group, key=lambda row: row["id"])
        rng.shuffle(group)
        parts["train"].extend(group[:210])
        parts["validation"].extend(group[210:270])
        parts["test_10"].extend(group[270:])
    for group in parts.values():
        group.sort(key=lambda row: row["id"])
    ids = {name: [row["id"] for row in group] for name, group in parts.items()}
    if len(set(sum(ids.values(), []))) != 1200:
        raise RuntimeError("Case IDs overlap across split boundaries")
    state_splits = defaultdict(set)
    for name, group in parts.items():
        for row in group:
            state_splits[(row["workflow"], row["state"])].add(name)
    if any(len(splits) > 1 for splits in state_splits.values()):
        raise RuntimeError("Identical workflow/state appears in more than one split")
    manifest = {
        "dataset": DATASET_ID, "revision": DATASET_REVISION, "source_split": "train",
        "seed": SEED, "method": "shuffle sorted case IDs within each workflow; 210/60/30 per workflow",
        "case_counts": {name: len(group) for name, group in parts.items()},
        "decision_counts": {name: 5 * len(group) for name, group in parts.items()},
        "case_ids": ids,
        "source_case_id_sha256": hashlib.sha256("\n".join(sorted(row["id"] for row in rows)).encode()).hexdigest(),
        "original_test_split": "kept separate as final public benchmark; never trained on",
    }
    if MANIFEST.exists():
        previous = json.loads(MANIFEST.read_text(encoding="utf-8"))
        if previous != manifest:
            raise RuntimeError("Existing split manifest differs; refusing to change a frozen split")
    else:
        write_json(MANIFEST, manifest)
    return parts


def training_items(rows, agent):
    items = []
    for row in rows:
        state = json.loads(row["state"])
        questions = json.loads(row["questions"])
        gold = json.loads(row["gold"])
        for qid, question in questions.items():
            kind = question["type"]
            criteria = question.get("criteria", {})
            keys = (["false", "true"] if kind == "noul" else
                    list(criteria) if kind == "choice" else
                    [str(i) for i in range(len(criteria))])
            target = [float(gold[qid]["probabilities"][key]) for key in keys]
            total = sum(target)
            if total <= 0:
                raise RuntimeError(f"Zero teacher mass: {row['id']}/{qid}")
            target = [value / total for value in target]
            internal = {"t": kind, "ins": question["instructions"], "crit": criteria}
            ids, markers = build_sequence(agent.tok, state, internal,
                                          agent.cfg["max_len"], agent.cfg["head_max_len"])
            if len(markers) != len(keys) or len(render_options({"t": kind, "crit": criteria})) != len(keys):
                raise RuntimeError(f"Truncated options: {row['id']}/{qid}")
            items.append({"ids": ids, "markers": markers, "qtype": QTYPES[kind],
                          "target": target})
    if len(items) != 5 * len(rows):
        raise RuntimeError("Unexpected number of training decisions")
    return items


def collate(items, pad_id, device):
    length = max(len(item["ids"]) for item in items)
    max_options = max(len(item["markers"]) for item in items)
    ids = torch.full((len(items), length), pad_id, dtype=torch.long)
    attention = torch.zeros_like(ids)
    markers = torch.zeros((len(items), max_options), dtype=torch.long)
    mask = torch.zeros((len(items), max_options), dtype=torch.bool)
    target = torch.zeros((len(items), max_options), dtype=torch.float32)
    for i, item in enumerate(items):
        ids[i, :len(item["ids"])] = torch.tensor(item["ids"])
        attention[i, :len(item["ids"])] = 1
        markers[i, :len(item["markers"])] = torch.tensor(item["markers"])
        mask[i, :len(item["markers"])] = True
        target[i, :len(item["target"])] = torch.tensor(item["target"])
    return (ids.to(device), attention.to(device), markers.to(device), mask.to(device),
            torch.tensor([item["qtype"] for item in items], device=device), target.to(device))


def predict_cases(agent, rows):
    agent.model.eval()
    cases = []
    with torch.inference_mode():
        for row in rows:
            state = json.loads(row["state"])
            questions = json.loads(row["questions"])
            answers = agent.predict(state, questions)["answers"]
            cases.append({"id": row["id"], "workflow": row["workflow"],
                          "questions": questions, "gold": json.loads(row["gold"]), "pred": answers})
    return cases


def save_checkpoint(agent, epoch, validation):
    CHECKPOINT.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().half().contiguous().cpu()
             for key, value in agent.model.state_dict().items()}
    save_file(state, str(CHECKPOINT / "model.safetensors"))
    agent.model.encoder.config.save_pretrained(CHECKPOINT / "encoder")
    agent.tok.save_pretrained(CHECKPOINT / "tokenizer")
    cfg = dict(agent.cfg)
    cfg["fine_tuned"] = True
    cfg["model_name"] = "laya-typed-decisions-local-sft"
    cfg["source_model_revision"] = MODEL_REVISION
    write_json(CHECKPOINT / "rl_agent_config.json", cfg)
    write_json(CHECKPOINT / "checkpoint_meta.json", {
        "epoch": epoch, "validation_soft_brier": validation["soft_brier"],
        "validation_accuracy": validation["accuracy"], "split_manifest": str(MANIFEST.relative_to(ROOT)),
    })


def main():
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
    rows = dataset_rows("train")
    if len(rows) != 1200 or len({row["id"] for row in rows}) != 1200:
        raise RuntimeError("Unexpected original training dataset")
    parts = create_split(rows)
    model_dir = snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=[
        "rl_agent_config.json", "model.safetensors", "tokenizer/*", "encoder/*",
    ])
    agent = load(model_dir, device="cuda")
    if agent.device.type != "cuda":
        raise RuntimeError("Laya did not load on CUDA")
    model = agent.model
    model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.head_checkpointing = True
    items = training_items(parts["train"], agent)
    encoder = [p for name, p in model.named_parameters() if name.startswith("encoder.")]
    head = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
    optimizer = torch.optim.AdamW([
        {"params": encoder, "lr": 2.5e-5}, {"params": head, "lr": 1e-4},
    ], weight_decay=0.01)
    updates_per_epoch = math.ceil(math.ceil(len(items) / args.micro_batch) / args.grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=updates_per_epoch * args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=agent.dtype == torch.float16)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    history = []
    best_brier = float("inf")
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    print(f"Split: 840/240/120 cases; {len(items)} training decisions; {args.epochs} epochs; "
          f"micro_batch={args.micro_batch}, grad_accum={args.grad_accum}, dtype={agent.dtype}", flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(items)))
        random.Random(SEED + epoch).shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        micro_steps = math.ceil(len(order) / args.micro_batch)
        for step in range(micro_steps):
            indices = order[step * args.micro_batch:(step + 1) * args.micro_batch]
            batch = collate([items[i] for i in indices], agent.tok.pad_token_id, agent.device)
            ids, attention, markers, mask, qtype, target = batch
            with torch.autocast("cuda", dtype=agent.dtype):
                logits, act = model(ids, attention, markers, mask, qtype)
            log_probs = torch.log_softmax(logits.float().masked_fill(~mask, -1e4), dim=-1)
            loss = -(target * log_probs).sum(dim=-1).mean() + 0.0 * act.float().sum()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch={epoch} step={step}")
            divisor = min(args.grad_accum, micro_steps - (step // args.grad_accum) * args.grad_accum)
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

        validation = score(predict_cases(agent, parts["validation"]))
        entry = {"epoch": epoch, "train_soft_ce": sum(losses) / len(losses),
                 "validation_accuracy": validation["accuracy"],
                 "validation_soft_brier": validation["soft_brier"],
                 "elapsed_minutes": (time.perf_counter() - start) / 60}
        history.append(entry)
        print(json.dumps(entry), flush=True)
        if validation["soft_brier"] < best_brier:
            best_brier = validation["soft_brier"]
            save_checkpoint(agent, epoch, validation)
            print(f"saved best checkpoint: epoch {epoch}", flush=True)
        write_json(RUN_DIR / "train_history.json", history)

    summary = {"split_manifest": str(MANIFEST.relative_to(ROOT)), "seed": SEED,
               "source_model": MODEL_ID, "source_model_revision": MODEL_REVISION,
               "dataset": DATASET_ID, "dataset_revision": DATASET_REVISION,
               "epochs": args.epochs, "micro_batch": args.micro_batch,
               "gradient_accumulation": args.grad_accum,
               "effective_batch_decisions": args.micro_batch * args.grad_accum,
               "optimizer": "AdamW", "loss": "soft-label cross entropy",
               "lr_encoder": 2.5e-5, "lr_head": 1e-4,
               "selected_epoch": json.loads((CHECKPOINT / "checkpoint_meta.json").read_text())["epoch"],
               "history": history, "gpu": torch.cuda.get_device_name(0),
               "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
               "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
               "elapsed_minutes": (time.perf_counter() - start) / 60,
               "timestamp_utc": datetime.now(timezone.utc).isoformat()}
    write_json(RUN_DIR / "training_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
