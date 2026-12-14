"""Run matched one-epoch ordinary and hard-candidate BANKING77 continuations."""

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
from laya import load
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_banking77 import CHECKPOINT as PARENT_CHECKPOINT  # noqa: E402
from train_banking77 import SUMMARY as PARENT_SUMMARY  # noqa: E402
from train_banking77 import read_frozen, training_items, write_json  # noqa: E402
from train_typed_decisions import collate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HARD_DATA = ROOT / "data" / "processed" / "banking77_hard7_train.jsonl"
HARD_MANIFEST = ROOT / "reports" / "banking77_hard7_train_manifest.json"
SEED = 20261010
MICRO_BATCH = 4
GRAD_ACCUM = 8
LR_ENCODER = 1e-5
LR_HEAD = 4e-5


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("control", "hard"), required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--multiseed", action="store_true",
                        help="Use frozen, position-aligned per-seed training data")
    args = parser.parse_args()
    if args.multiseed and args.seed == SEED:
        parser.error("Choose one of the additional replication seeds")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    parent = json.loads(PARENT_SUMMARY.read_text(encoding="utf-8"))
    parent_sha = sha256_file(PARENT_CHECKPOINT / "model.safetensors")
    if parent_sha != parent["selected_model_sha256"]:
        raise ValueError("Starting checkpoint changed")
    original, _, _, source_sha = read_frozen()
    data_manifest_sha = None
    if args.multiseed:
        manifest_path = ROOT / "reports" / "banking77_multiseed" / f"seed_{args.seed}_data.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["seed"] != args.seed or manifest["source_data_sha256"] != source_sha:
            raise ValueError("Replication manifest differs from frozen data")
        data_path = ROOT / manifest[args.arm]["path"]
        train_sha = sha256_file(data_path)
        if train_sha != manifest[args.arm]["sha256"]:
            raise ValueError("Replication training data changed")
        rows = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line]
        data_manifest_sha = sha256_file(manifest_path)
    elif args.arm == "hard":
        manifest = json.loads(HARD_MANIFEST.read_text(encoding="utf-8"))
        if sha256_file(HARD_DATA) != manifest["train_data_sha256"]:
            raise ValueError("Hard candidate data changed")
        rows = [json.loads(line) for line in HARD_DATA.read_text(encoding="utf-8").splitlines() if line]
        train_sha = manifest["train_data_sha256"]
    else:
        rows = original
        train_sha = source_sha
    if len(rows) != len(original) or any(a["source_id"] != b["source_id"] or
                                         a["gold_intent"] != b["gold_intent"]
                                         for a, b in zip(rows, original)):
        raise ValueError("The arms must use identical training cases and labels")
    if args.multiseed and any(a["candidate_intents"].index(a["gold_intent"]) !=
                              b["candidate_intents"].index(b["gold_intent"])
                              for a, b in zip(rows, original)):
        raise ValueError("Replication gold positions must match original rows")

    if args.multiseed:
        run_dir = ROOT / "artifacts" / "banking77" / "multiseed" / f"seed_{args.seed}" / args.arm
        summary_path = ROOT / "reports" / "banking77_multiseed" / f"seed_{args.seed}_{args.arm}_training.json"
    else:
        run_dir = ROOT / "artifacts" / "banking77" / "continuation" / args.arm
        summary_path = ROOT / "reports" / f"banking77_continuation_{args.arm}_training.json"
    checkpoint = run_dir / "checkpoint"
    if checkpoint.exists() or summary_path.exists():
        raise FileExistsError(f"Existing {args.arm} run; refusing to overwrite")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    agent = load(str(PARENT_CHECKPOINT), device="cuda")
    if agent.device.type != "cuda":
        raise RuntimeError("Checkpoint did not load on CUDA")
    model = agent.model
    model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.head_checkpointing = True
    items = training_items(rows, agent)
    encoder = [p for name, p in model.named_parameters() if name.startswith("encoder.")]
    head = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
    optimizer = torch.optim.AdamW([
        {"params": encoder, "lr": LR_ENCODER},
        {"params": head, "lr": LR_HEAD},
    ], weight_decay=0.01)
    micro_steps = math.ceil(len(items) / MICRO_BATCH)
    updates = math.ceil(micro_steps / GRAD_ACCUM)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=updates, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=agent.dtype == torch.float16)
    order = list(range(len(items)))
    random.Random(args.seed + 1).shuffle(order)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    losses = []
    print(f"seed={args.seed} arm={args.arm} train={len(items)} steps={micro_steps} updates={updates} "
          f"start_sha256={parent_sha} dtype={agent.dtype}", flush=True)
    for step in range(micro_steps):
        indices = order[step * MICRO_BATCH:(step + 1) * MICRO_BATCH]
        ids, attention, markers, mask, qtype, target = collate(
            [items[i] for i in indices], agent.tok.pad_token_id, agent.device)
        with torch.autocast("cuda", dtype=agent.dtype):
            logits, act = model(ids, attention, markers, mask, qtype)
        log_probs = torch.log_softmax(logits.float().masked_fill(~mask, -1e4), dim=-1)
        loss = -(target * log_probs).sum(dim=-1).mean() + 0.0 * act.float().sum()
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step={step}")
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
        if (step + 1) % 200 == 0 or step + 1 == micro_steps:
            print(f"arm={args.arm} step={step + 1}/{micro_steps} "
                  f"loss={sum(losses[-200:]) / min(200, len(losses)):.4f} "
                  f"minutes={(time.perf_counter() - started)/60:.1f}", flush=True)

    checkpoint.mkdir(parents=True, exist_ok=False)
    state = {key: value.detach().half().contiguous().cpu()
             for key, value in model.state_dict().items()}
    save_file(state, str(checkpoint / "model.safetensors"))
    model.encoder.config.save_pretrained(checkpoint / "encoder")
    agent.tok.save_pretrained(checkpoint / "tokenizer")
    cfg = dict(agent.cfg)
    cfg["fine_tuned"] = True
    cfg["model_name"] = f"laya-banking77-{args.arm}-continuation"
    cfg["parent_model_sha256"] = parent_sha
    write_json(checkpoint / "rl_agent_config.json", cfg)
    model_sha = sha256_file(checkpoint / "model.safetensors")
    summary = {
        "arm": args.arm, "starting_checkpoint_sha256": parent_sha,
        "training_data_sha256": train_sha, "training_cases": len(rows),
        "seed": args.seed, "multiseed_position_aligned": args.multiseed,
        "training_data_manifest_sha256": data_manifest_sha,
        "epochs": 1, "micro_batch": MICRO_BATCH,
        "gradient_accumulation": GRAD_ACCUM, "optimizer_updates": updates,
        "lr_encoder": LR_ENCODER, "lr_head": LR_HEAD,
        "weight_decay": 0.01, "scheduler": "cosine", "loss": "hard-label cross entropy",
        "mean_train_ce": sum(losses) / len(losses),
        "checkpoint_sha256": model_sha,
        "checkpoint": str(checkpoint.relative_to(ROOT)).replace("\\", "/"),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "elapsed_minutes": (time.perf_counter() - started) / 60,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(summary_path, summary)
    print(json.dumps({"arm": args.arm, "checkpoint_sha256": model_sha,
                      "elapsed_minutes": summary["elapsed_minutes"],
                      "summary": str(summary_path)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
