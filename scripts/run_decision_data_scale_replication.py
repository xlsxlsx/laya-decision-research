"""Replicate the 10K/50K full-SFT comparison with two additional paired seeds."""

from __future__ import annotations

import argparse
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

from transformers import AutoTokenizer

import run_decision_data_scale as scale
import run_final_model_calibration as final
import run_multitask_decisions as study
from laya_research.core import write_json
from run_multitask_replication import read_json

SEEDS = (20261218, 20261219)
PROTOCOL = study.ROOT / "docs/decision_data_scale_replication_protocol.md"
REPORTS = study.ROOT / "reports/decision_data_scale_replication"
SUMMARY = study.ROOT / "reports/decision_data_scale_replication_summary.json"


def recover_blocks(original, by_id):
    groups = defaultdict(list)
    for anchor, alternative in zip(original["train_ids"]["10k"], original["train_ids"]["50k"], strict=True):
        groups[anchor].append(alternative)
    blocks = defaultdict(list)
    for anchor, values in groups.items():
        if values[0] != anchor or len(values) != scale.PASSES or len(set(values)) != scale.PASSES:
            raise ValueError("Original scale plan does not have one representative and four matched alternatives")
        if any(scale.strata(by_id[i]) != scale.strata(by_id[anchor]) for i in values):
            raise ValueError(f"Original sample matching changed: {anchor}")
        blocks[by_id[anchor]["dataset"]].append(values)
    return blocks


def freeze_replication(original, by_id, blocks, seed):
    rng = random.Random(seed)
    shuffled = {domain: [[block[0], *rng.sample(block[1:], len(block) - 1)] for block in values]
                for domain, values in blocks.items()}
    orders = scale.training_order(shuffled, seed=seed)
    for mode, ids in orders.items():
        if Counter(ids) != Counter(original["train_ids"][mode]) or ids == original["train_ids"][mode]:
            raise ValueError(f"Changed sample membership or unchanged order: {seed}/{mode}")
    a, b = orders["10k"], orders["50k"]
    if a[:10_000] != b[:10_000] or any(scale.strata(by_id[x]) != scale.strata(by_id[y]) for x,y in zip(a,b,strict=True)):
        raise ValueError(f"Training arms are no longer matched: {seed}")
    result = dict(original, train_ids=orders, seed=seed, original_scale_plan_sha256=study.sha256_file(scale.PLAN),
                  replication_protocol_sha256=study.sha256_file(PROTOCOL))
    path = REPORTS / f"seed_{seed}_plan.json"
    final.frozen_json(path, result)
    return result, path


def endpoint(metrics, cell):
    if cell == "goemotions_human_disagreement":
        return metrics["goemotions"]["human_disagreement"]["macro_f1"]
    key = {"goemotions": "macro_f1", "helpsteer2_confirmation": "mae", "helpsteer2_challenge": "mae",
           "helpsteer3_feedback_hard": "mae"}.get(cell, "accuracy")
    return metrics[cell][key]


def distribution(values):
    return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values), "min": min(values), "max": max(values)}


def summarize(results, artifact_root):
    cells = list(results[scale.SEED]["paired_comparisons"])
    comparisons, metrics = {}, {}
    for cell in cells:
        by_seed = {str(seed): result["paired_comparisons"][cell]["50k_minus_10k"] for seed, result in results.items()}
        changes = [entry["delta"] for entry in by_seed.values()]
        sign = -1 if cell in ("helpsteer2_confirmation", "helpsteer2_challenge", "helpsteer3_feedback_hard") else 1
        comparisons[cell] = {**distribution(changes), "50k_better_seeds": sum(sign*x > 0 for x in changes),
                             "10k_better_seeds": sum(sign*x < 0 for x in changes), "by_seed": by_seed}
        metrics[cell] = {}
        for mode in ("base", *scale.ARMS):
            values = {str(seed): endpoint(result["metrics"][mode], cell) for seed, result in results.items()}
            metrics[cell][mode] = {**distribution(list(values.values())), "by_seed": values}

    report = {"training_seeds": list(results), "replication_artifact_root": artifact_root.as_posix(),
              "original_scale_plan_sha256": study.sha256_file(scale.PLAN),
              "replication_protocol_sha256": study.sha256_file(PROTOCOL), "metrics": metrics,
              "50k_minus_10k": comparisons,
              "individual_results": {str(seed): study.relative(scale.RESULTS if seed == scale.SEED else REPORTS / f"seed_{seed}_results.json")
                                     for seed in results}}
    write_json(SUMMARY, report)
    print(f"Wrote {study.relative(SUMMARY)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=study.ROOT / "artifacts/decision_data_scale_replication")
    args = parser.parse_args()
    artifact_root = args.artifact_dir.resolve()
    _, by_id, manifest = scale.read_inputs()
    original = read_json(scale.PLAN)
    first_result = read_json(scale.RESULTS)
    base_path, identity = study.model_identity("base")
    if (study.sha256_file(scale.PLAN) != first_result["plan_sha256"] or identity != original["base_model"] or
        manifest["corpus_sha256"] != original["corpus_sha256"]):
        raise ValueError("Original result, starting model or corpus differs from its freeze")
    if artifact_root == Path(first_result["artifact_dir"]).resolve():
        raise ValueError("Use a separate output folder for multi-seed replication")
    base = Path(base_path)
    blocks = recover_blocks(original, by_id)
    plans = {seed: freeze_replication(original, by_id, blocks, seed) for seed in SEEDS}
    base_tokenizer = AutoTokenizer.from_pretrained(base / "tokenizer", local_files_only=True)
    items = study.encode(SimpleNamespace(tok=base_tokenizer, cfg=read_json(base / "rl_agent_config.json")),
                         [by_id[i] for i in original["train_ids"]["50k"]])
    results = {scale.SEED: first_result}
    for seed, (plan, plan_path) in plans.items():
        run = artifact_root / f"seed_{seed}"
        print(f"Training scale replication seed {seed}", flush=True)
        for mode in scale.ARMS:
            scale.train(mode, base, run, plan, items, plan_path=plan_path)
            study.cleanup_cuda()
        result_path = REPORTS / f"seed_{seed}_results.json"
        print(f"Evaluating scale replication seed {seed}", flush=True)
        scale.evaluate(base, run, plan, by_id, plan_path=plan_path, results_path=result_path, reuse_scale_base=True)
        results[seed] = read_json(result_path)
    summarize(results, artifact_root)


if __name__ == "__main__":
    main()
