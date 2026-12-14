"""Rerun the frozen Laya decision matrix with two paired training seeds."""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter
from pathlib import Path

import run_multitask_decisions as study
from laya_research.core import write_json

PROTOCOL = study.ROOT / "docs/multitask_replication_protocol.md"
REPORTS = study.ROOT / "reports/multitask_replication"
SUMMARY = study.ROOT / "reports/multitask_replication_summary.json"
SEEDS = (20261210, 20261211)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def seed_plan(original, seed, by_id):
    def shuffle_rows(ids):
        return sorted(ids, key=lambda row_id: study.digest([seed, "replica-order", row_id]))

    orders = {task: shuffle_rows(original["train_ids"][task]) for task in study.TASKS}
    mixed = original["train_ids"]["mixed"]
    per_task = {task: shuffle_rows([row_id for row_id in mixed if by_id[row_id]["type"] == task])
                for task in study.TASKS}
    rng = random.Random(seed)
    orders["mixed"] = []
    size = study.UPDATE_SIZE
    for start in range(0, study.TRAIN_COUNT // 3, size):
        window = [row_id for task in study.TASKS for row_id in per_task[task][start:start+size]]
        if Counter(by_id[row_id]["type"] for row_id in window) != dict.fromkeys(study.TASKS, size):
            raise ValueError("Unbalanced mixed window")
        rng.shuffle(window)
        orders["mixed"].extend(window)

    for arm, ids in orders.items():
        if len(ids) != study.TRAIN_COUNT or set(ids) != set(original["train_ids"][arm]):
            raise ValueError(f"Training membership changed: {seed}/{arm}")
        if ids == original["train_ids"][arm] or any(by_id[row_id]["split"] != "train" for row_id in ids):
            raise ValueError(f"Invalid replicated training order: {seed}/{arm}")
    return dict(original, seed=seed, train_ids=orders,
                replication_protocol_sha256=study.sha256_file(PROTOCOL),
                original_plan_sha256=study.sha256_file(study.PLAN))


def freeze_plans(original, by_id):
    plans = {}
    for seed in SEEDS:
        path = REPORTS / f"seed_{seed}_plan.json"
        plan = seed_plan(original, seed, by_id)
        if path.exists():
            if read_json(path) != plan:
                raise ValueError(f"Existing replication plan changed: {seed}")
        else:
            write_json(path, plan)
        plans[seed] = (plan, path)
    return plans


def stats(values):
    return {"mean": statistics.mean(values), "sd": statistics.stdev(values),
            "min": min(values), "max": max(values)}


def summarize(results, artifact_dir):
    original_seed = study.SEED
    first = results[original_seed]
    comparisons = {}
    for cell, pairs in first["paired_comparisons"].items():
        comparisons[cell] = {}
        for comparison in pairs:
            by_seed = {str(seed): value["paired_comparisons"][cell][comparison] for seed, value in results.items()}
            deltas = [entry["delta"] for entry in by_seed.values()]
            comparisons[cell][comparison] = {
                **stats(deltas), "positive_seeds": sum(delta > 0 for delta in deltas),
                "negative_seeds": sum(delta < 0 for delta in deltas), "by_seed": by_seed,
            }

    metrics = {}
    endpoints = {"banking77": "accuracy", "clinc150": "accuracy", "helpsteer2_confirmation": "mae",
                 "helpsteer2_challenge": "mae", "goemotions": "macro_f1"}
    for arm in ("base", *study.ARMS):
        metrics[arm] = {}
        for cell, metric in endpoints.items():
            values = [value["metrics"][arm][cell][metric] for value in results.values()]
            metrics[arm][cell] = {**stats(values), "metric": metric, "by_seed": dict(zip(results, values, strict=True))}
        values = [value["metrics"][arm]["goemotions"]["human_disagreement"]["macro_f1"] for value in results.values()]
        metrics[arm]["goemotions_human_disagreement"] = {
            **stats(values), "metric": "macro_f1", "by_seed": dict(zip(results, values, strict=True)),
        }
    write_json(SUMMARY, {"training_seeds": list(results), "replication_protocol_sha256": study.sha256_file(PROTOCOL),
                         "original_plan_sha256": study.sha256_file(study.PLAN),
                         "replication_artifacts": artifact_dir.as_posix(), "metrics": metrics,
                         "paired_comparisons": comparisons,
                         "seed_results": {str(seed): study.relative(REPORTS / f"seed_{seed}_results.json") for seed in SEEDS}})
    print(f"Wrote {study.relative(SUMMARY)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, required=True, help="Directory for new checkpoints and predictions")
    args = parser.parse_args()
    artifact_dir = args.artifact_dir.resolve()
    if artifact_dir == study.RUN.resolve():
        raise ValueError("Use a separate directory for replicated runs")
    original = read_json(study.PLAN)
    original_results = read_json(study.RESULTS)
    if original["seed"] != study.SEED or original_results["plan_sha256"] != study.sha256_file(study.PLAN):
        raise ValueError("Original result does not match its seed and plan")
    _, by_id, corpus_hash = study.read_corpus()
    base, base_identity = study.model_identity("base")
    if original["corpus_sha256"] != corpus_hash or original["base_model"] != base_identity:
        raise ValueError("Corpus or starting model differs from the original run")
    if original["catalog_sha256"] != {name: study.sha256_file(path) for name, path in study.CATALOGS.items()}:
        raise ValueError("Frozen intent catalog changed")
    plans = freeze_plans(original, by_id)
    results = {study.SEED: original_results}
    for seed, (plan, path) in plans.items():
        run = artifact_dir / f"seed_{seed}"
        print(f"Training replication seed {seed}", flush=True)
        for arm in study.ARMS:
            study.train_arm(Path(base), arm, plan, by_id, run=run, plan_path=path)
            study.cleanup_cuda()
        print(f"Evaluating replication seed {seed}", flush=True)
        destination = REPORTS / f"seed_{seed}_results.json"
        study.evaluate(Path(base), plan, by_id, run=run, plan_path=path, results_path=destination, reuse_base=True)
        results[seed] = read_json(destination)
        if results[seed]["predictions_sha256"]["base"] != original_results["predictions_sha256"]["base"]:
            raise ValueError("Replicated metrics used different baseline predictions")
    summarize(results, artifact_dir)


if __name__ == "__main__":
    main()
