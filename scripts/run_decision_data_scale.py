"""Compare 10K and 50K unique decisions under matched total training exposure."""

from __future__ import annotations

import argparse
import math
import random
import time
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoTokenizer

import prepare_decision_corpus_v2 as release
import run_final_model_calibration as final
import run_multitask_decisions as study
from laya_research.core import read_jsonl, write_json
from run_multitask_replication import read_json
from train_typed_decisions import collate

PLAN = study.ROOT / "reports/decision_data_scale_plan.json"
RESULTS = study.ROOT / "reports/decision_data_scale_results.json"
SEED = 20261217
PER_UPDATE = {"banking77": 12, "clinc150": 20, "helpsteer2": 12, "goemotions": 56}
UPDATES_PER_PASS = 100
PASSES = 5
UPDATE_SIZE = sum(PER_UPDATE.values())
MAX_MICRO = 32
PADDED_TOKEN_LIMIT = 4096
ARMS = ("10k", "50k")
EXTRA_CELLS = {"helpsteer3_feedback_hard": "helpsteer3_feedback", "helpsteer3_preference_hard": "helpsteer3_preference"}


def read_inputs():
    manifest = read_json(release.MANIFEST)
    path = study.ROOT / manifest["corpus"]
    if study.sha256_file(path) != manifest["corpus_sha256"]:
        raise ValueError("Revised corpus differs from its freeze")
    data = read_jsonl(path)
    by_id = {row["id"]: row for row in data}
    if len(data) != len(by_id) or len(data) != manifest["decisions"]:
        raise ValueError("Unexpected or duplicate revised corpus IDs")
    return data, by_id, manifest


def strata(row):
    return row["dataset"], row["gold"], bisect_left((80, 160, 320, 640, 1280), len(row["state"]))


def sample_blocks(data):
    groups = defaultdict(list)
    for row in data:
        if row["split"] == "train" and row["dataset"] in PER_UPDATE:
            groups[strata(row)].append(row["id"])
    blocks_by_domain = defaultdict(list)
    for key, row_ids in groups.items():
        row_ids.sort(key=lambda row_id: study.digest([SEED, "stratum-shuffle", row_id]))
        full_blocks = len(row_ids) // PASSES
        for b in range(full_blocks):
            blocks_by_domain[key[0]].append(row_ids[b*PASSES:(b+1)*PASSES])
    selected = {}
    for domain, per_update in PER_UPDATE.items():
        bucket = sorted(blocks_by_domain[domain], key=lambda block: study.digest([SEED, "pick-block", block]))
        count = per_update * UPDATES_PER_PASS
        if len(bucket) < count:
            raise ValueError(f"Not enough stratified rows for {domain}: {len(bucket) * PASSES}")
        selected[domain] = bucket[:count]
    return selected


def training_order(blocks, seed=SEED):
    orders = {mode: [] for mode in ARMS}
    for epoch in range(PASSES):
        order = {domain: random.Random(study.digest([seed, "pass-order", epoch, domain])).sample(rows, len(rows))
                 for domain, rows in blocks.items()}
        for step in range(UPDATES_PER_PASS):
            matched = [block for domain, count in PER_UPDATE.items() for block in order[domain][step*count:(step+1)*count]]
            random.Random(study.digest([seed, "update-order", epoch, step])).shuffle(matched)
            orders["10k"].extend(block[0] for block in matched)
            orders["50k"].extend(block[epoch] for block in matched)
    return orders


def freeze_plan(data, by_id, manifest, base):
    parent = read_json(study.PLAN)
    evaluation = dict(parent["evaluation_ids"])
    for cell, domain in EXTRA_CELLS.items():
        added = [row_id for row_id in manifest["hard_test_ids_added"] if by_id[row_id]["dataset"] == domain]
        if added:
            evaluation[cell] = added
    orders = training_order(sample_blocks(data))
    small, large = map(set, (orders["10k"], orders["50k"]))
    if (not small < large or len(small) != 10_000 or len(large) != 50_000 or
        any(len(ids) != 50_000 for ids in orders.values()) or orders["10k"][:10_000] != orders["50k"][:10_000]):
        raise ValueError("Scale arms must have equal exposure, nested IDs, and the same initial pass")
    small_exposure, large_exposure = (Counter(strata(by_id[row_id]) for row_id in orders[mode]) for mode in ARMS)
    if small_exposure != large_exposure:
        raise ValueError("Training label or length strata differ between arms")
    if any(strata(by_id[a]) != strata(by_id[b]) for a,b in zip(orders["10k"], orders["50k"], strict=True)):
        raise ValueError("Scale arms have different per-position strata")
    eval_groups = {by_id[row_id]["group_id"] for ids in evaluation.values() for row_id in ids}
    if any(by_id[row_id]["split"] != "train" or by_id[row_id]["group_id"] in eval_groups for row_id in large):
        raise ValueError("Training is not isolated from evaluation")
    train_counts = {mode: dict(Counter(by_id[row_id]["dataset"] for row_id in set(ids))) for mode, ids in orders.items()}
    exposures = {mode: dict(Counter(by_id[row_id]["dataset"] for row_id in ids)) for mode, ids in orders.items()}
    plan = {"base_model": base, "corpus_sha256": manifest["corpus_sha256"],
            "corpus_manifest_sha256": study.sha256_file(release.MANIFEST), "protocol_sha256": study.sha256_file(release.PROTOCOL),
            "seed": SEED, "passes": PASSES, "update_size": UPDATE_SIZE, "optimizer_updates": PASSES * UPDATES_PER_PASS,
            "padded_tokens_per_microbatch_limit": PADDED_TOKEN_LIMIT, "max_microbatch_rows": MAX_MICRO,
            "train_counts": train_counts, "exposure_counts": exposures, "train_ids": orders, "evaluation_ids": evaluation}
    final.frozen_json(PLAN, plan)
    return plan


def microbatches(rows):
    order = sorted(rows, key=lambda row: len(row["ids"]), reverse=True)
    start = 0
    while start < len(order):
        longest = len(order[start]["ids"])
        size = min(MAX_MICRO, PADDED_TOKEN_LIMIT // longest)
        if size < 1:
            raise ValueError("Input misses fixed microbatch budget")
        yield order[start:start+size]
        start += size


def train(mode, base, artifact_dir, plan, items, *, plan_path=PLAN):
    if study.check_completed(mode, plan, run=artifact_dir, plan_path=plan_path):
        print(f"Verified existing {mode} checkpoint", flush=True)
        return
    torch.manual_seed(plan["seed"])
    torch.cuda.manual_seed_all(plan["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    agent = study.load_agent(base)
    model = agent.model
    model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.head_checkpointing = True
    encoder, head = [], []
    for name, parameter in model.named_parameters():
        (encoder if name.startswith("encoder.") else head).append(parameter)
    optimizer = torch.optim.AdamW([{"params": encoder, "lr": 2.5e-5}, {"params": head, "lr": 1e-4}],
                                  weight_decay=0.01, fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=plan["optimizer_updates"], eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=agent.dtype == torch.float16)
    tokens = padded = microsteps = 0
    started = time.perf_counter()
    losses = []
    ids = plan["train_ids"][mode]
    torch.cuda.reset_peak_memory_stats()
    model.train()
    print(f"{mode} full SFT: {len(set(ids))} unique decisions, {len(ids)} exposures, {plan['optimizer_updates']} updates", flush=True)
    for step, start in enumerate(range(0, len(ids), UPDATE_SIZE), start=1):
        optimizer.zero_grad(set_to_none=True)
        update_items = [items[i] for i in ids[start:start+UPDATE_SIZE]]
        update_loss = torch.zeros((), device=agent.device)
        for batch in microbatches(update_items):
            x, attn, markers, mask, types, targets = collate(batch, agent.tok.pad_token_id, agent.device)
            with torch.autocast("cuda", dtype=agent.dtype, enabled=agent.dtype in (torch.float16, torch.bfloat16)):
                logits, _ = model(x, attn, markers, mask, types)
            loss = -(targets * logits.float().log_softmax(dim=-1)).sum() / UPDATE_SIZE
            scaler.scale(loss).backward()
            update_loss += loss.detach()
            tokens += sum(len(row["ids"]) for row in batch)
            padded += x.numel()
            microsteps += 1
        value = update_loss.item()
        if not math.isfinite(value):
            raise RuntimeError(f"Nonfinite loss for {mode} at update {step}")
        losses.append(value)
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        if step % 25 == 0:
            print(f"{mode}: {step}/{plan['optimizer_updates']} CE={np.mean(losses[-25:]):.5f} "
                  f"elapsed={(time.perf_counter()-started)/60:.1f}min", flush=True)

    path = study.checkpoint_path(mode, artifact_dir)
    study.save_checkpoint(agent, path, mode, plan["base_model"]["model_sha256"])
    write_json(artifact_dir / mode / "training.json", {"arm": mode, "plan_sha256": study.sha256_file(plan_path),
               "optimizer_updates": plan["optimizer_updates"], "train_counts": plan["train_counts"][mode],
               "actual_order_sha256": study.digest(ids), "non_padding_tokens": tokens, "tokens_with_padding": padded,
               "microsteps": microsteps, "train_cross_entropy": float(np.mean(losses)), "first_pass_loss": losses[:UPDATES_PER_PASS],
               "training_seconds": time.perf_counter() - started, "peak_gpu_gib": torch.cuda.max_memory_allocated()/2**30,
               "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "checkpoint": path.as_posix(),
               "checkpoint_hashes": study.model_hashes(path)})


def cell_metrics(cell, rows, catalogs):
    if cell == "helpsteer3_feedback_hard":
        return final.reliability(rows, 1.0)
    if cell == "helpsteer3_preference_hard":
        labels = [option["label"] for option in release.PREFERENCE_OPTIONS]
        scored = study.choice_metrics(rows, labels)
        return {name: scored[name] for name in ("count", "accuracy", "macro_f1")}
    return study.cell_metrics(cell, rows, catalogs)


def evaluate(base, artifact_dir, plan, by_id, *, plan_path=PLAN, results_path=RESULTS, reuse_scale_base=False):
    training = {mode: study.check_completed(mode, plan, run=artifact_dir, plan_path=plan_path) for mode in ARMS}
    if not all(training.values()):
        raise ValueError("Both scale checkpoints must be complete before evaluating")
    paths = {"base": base, **{mode: study.checkpoint_path(mode, artifact_dir) for mode in ARMS}}
    identities = {mode: study.model_hashes(path) for mode, path in paths.items()}
    eval_rows = {cell: [by_id[row_id] for row_id in ids] for cell, ids in plan["evaluation_ids"].items()}
    catalogs = study.read_catalogs()
    original = read_json(study.RESULTS)
    original_sha = study.sha256_file(study.PLAN)
    if original["plan_sha256"] != original_sha or original["checkpoint_hashes"]["base"] != identities["base"]:
        raise ValueError("Reused baseline does not match the prior matrix")
    baseline = read_json(RESULTS) if reuse_scale_base else None
    scale_plan_sha = study.sha256_file(PLAN)
    if baseline is not None and (baseline["plan_sha256"] != scale_plan_sha or
                                 baseline["checkpoint_hashes"]["base"] != identities["base"] or
                                 read_json(PLAN)["evaluation_ids"] != plan["evaluation_ids"]):
        raise ValueError("Reused scale baseline does not match the frozen evaluation matrix")
    metrics, raw, hashes = {}, {}, {}
    plan_sha = study.sha256_file(plan_path)
    items = None
    for mode, path in paths.items():
        all_baseline_cached = mode == "base" and baseline is not None
        agent = None if all_baseline_cached else study.load_agent(path)
        if items is None and agent is not None:
            items = study.encode(agent, [row for rows in eval_rows.values() for row in rows])
        metrics[mode], raw[mode], hashes[mode] = {}, {}, {}
        for cell, rows in eval_rows.items():
            expected_checksum = None
            if mode == "base" and cell in study.CELLS:
                run, source_plan = study.RUN, original_sha
                expected_checksum = original["predictions_sha256"]["base"][cell]
            elif all_baseline_cached:
                run, source_plan = Path(baseline["artifact_dir"]) / "evaluation", scale_plan_sha
                expected_checksum = baseline["predictions_sha256"]["base"][cell]
            else:
                run, source_plan = artifact_dir / "evaluation", plan_sha
            predictions, checksum = study.eval_cell(None if expected_checksum else agent, rows, items, mode, cell,
                                                   {"plan_sha256": source_plan, "model": identities[mode]}, run=run)
            if expected_checksum is not None and checksum != expected_checksum:
                raise ValueError(f"Historical baseline changed for {cell}")
            metrics[mode][cell] = cell_metrics(cell, predictions, catalogs)
            raw[mode][cell], hashes[mode][cell] = predictions, checksum
            print(f"Evaluated {mode}/{cell}: {len(predictions)}", flush=True)
        del agent
        study.cleanup_cuda()

    comparisons = {}
    pairs = (("10k", "50k"), ("base", "10k"), ("base", "50k"))
    for cell, rows in eval_rows.items():
        kind = rows[0]["type"]
        comparisons[cell] = {f"{b}_minus_{a}": study.paired_interval(raw[a][cell], raw[b][cell], kind) for a,b in pairs}
        if cell == "goemotions":
            hard = {mode: [r for r in result[cell] if r["category"] == "difficult"] for mode, result in raw.items()}
            comparisons["goemotions_human_disagreement"] = {f"{b}_minus_{a}": study.paired_interval(hard[a], hard[b], kind)
                                                           for a,b in pairs}
    first_pass_diff = float(np.max(np.abs(np.asarray(training["10k"]["first_pass_loss"]) - training["50k"]["first_pass_loss"])))
    result = {"plan_sha256": plan_sha, "corpus_sha256": plan["corpus_sha256"], "artifact_dir": artifact_dir.as_posix(),
              "first_pass_max_loss_difference": first_pass_diff, "training": training, "checkpoint_hashes": identities,
              "metrics": metrics, "paired_comparisons": comparisons, "predictions_sha256": hashes}
    final.frozen_json(results_path, result)
    print(f"Wrote {study.relative(results_path)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("train", "evaluate", "all"), default="all")
    args = parser.parse_args()
    data, by_id, manifest = read_inputs()
    base_path, identity = study.model_identity("base")
    base = Path(base_path)
    plan = freeze_plan(data, by_id, manifest, identity)
    artifact_dir = args.artifact_dir.resolve()
    if args.stage != "evaluate":
        base_tokenizer = AutoTokenizer.from_pretrained(base / "tokenizer", local_files_only=True)
        base_config = read_json(base / "rl_agent_config.json")
        vocabulary = SimpleNamespace(tok=base_tokenizer, cfg=base_config)
        items = study.encode(vocabulary, [by_id[i] for i in plan["train_ids"]["50k"]])
        for mode in ARMS:
            train(mode, base, artifact_dir, plan, items)
            study.cleanup_cuda()
        del items
    if args.stage != "train":
        evaluate(base, artifact_dir, plan, by_id)


if __name__ == "__main__":
    main()
