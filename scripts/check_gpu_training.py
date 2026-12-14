"""Run one real Laya training step on CUDA without saving modified weights.

This checks the installed CUDA wheel, model forward pass, backward pass, and
optimizer update. It is a smoke check, not a fine-tuning experiment.
"""

from __future__ import annotations

import argparse
import json
import math

import torch
import torch.nn.functional as F
from laya import load
from laya.common import QTYPES, build_sequence
from laya_research.core import gold_index, read_jsonl, validate_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/sample.jsonl")
    parser.add_argument("--model", default="convaiinnovations/laya")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable in this Python environment")
    rows = read_jsonl(args.data)
    validate_rows(rows)
    row = next((item for item in rows if item["split"] == "train"), None)
    if row is None:
        raise SystemExit("no training decision in the dataset")

    torch.manual_seed(13)
    agent = load(args.model, device="cuda")
    question = {"t": row["type"], "ins": row["instructions"],
                "crit": row.get("criteria", {})}
    token_ids, markers = build_sequence(
        agent.tok, row["state"], question,
        agent.cfg["max_len"], agent.cfg["head_max_len"],
    )
    if len(markers) <= gold_index(row):
        raise RuntimeError("gold decision was truncated during tokenization")

    device = torch.device("cuda")
    ids = torch.tensor([token_ids], device=device, dtype=torch.long)
    attention = torch.ones_like(ids)
    positions = torch.tensor([markers], device=device, dtype=torch.long)
    mask = torch.ones_like(positions, dtype=torch.bool)
    qtype = torch.tensor([QTYPES[row["type"]]], device=device)
    target = torch.tensor([gold_index(row)], device=device)
    model = agent.model
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=agent.dtype == torch.float16)
    before = model.scorer[-1].weight.detach().clone()
    torch.cuda.reset_peak_memory_stats()

    with torch.autocast("cuda", dtype=agent.dtype):
        logits, act = model(ids, attention, positions, mask, qtype)
        loss = F.cross_entropy(logits.float(), target) + 0.0 * act.float().sum()
    if not math.isfinite(loss.item()):
        raise RuntimeError("non-finite training loss")
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
    torch.cuda.synchronize()
    delta = (model.scorer[-1].weight.detach() - before).abs().max().item()
    if delta <= 0:
        raise RuntimeError("optimizer did not update the Laya decision head")

    print(json.dumps({
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "sample_id": row["id"],
        "loss": loss.item(),
        "decision_head_max_update": delta,
        "peak_gpu_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "result": "one CUDA forward/backward/optimizer step passed",
    }, indent=2))


if __name__ == "__main__":
    main()
