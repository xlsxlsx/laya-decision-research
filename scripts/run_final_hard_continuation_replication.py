"""Replicate the final mixed model's matched hard-example continuation."""

import argparse
import random
from collections import Counter
from pathlib import Path

from sklearn.metrics import roc_auc_score

import evaluate_hard_and_cross_source as evaluation
import prepare_hard_cross_source as external
import run_final_hard_continuation as hard
import run_final_model_calibration as final
import run_multitask_decisions as study
from run_multitask_replication import read_json, stats

SEEDS = (20261221, 20261222)
PROTOCOL = study.ROOT / "docs/final_hard_continuation_replication_protocol.md"
REPORTS = study.ROOT / "reports/final_hard_continuation_replication"
SUMMARY = study.ROOT / "reports/final_hard_continuation_replication_summary.json"
ART = study.ROOT / "artifacts/final_hard_continuation_replication"
PRIMARY = "goemotions_human_disagreement"
COMPARISON = "hard_mix_minus_ordinary"


def freeze_plans(original, by_id):
    shared = set(original["shared_training_ids"])
    replacements = original["replacements"]
    expected_pairs = set(zip(*(replacements[arm] for arm in hard.ROLES), strict=True))
    ordered = [original["train_ids"][arm] for arm in hard.ROLES]
    changed = {(a, b) for a, b in zip(*ordered, strict=True) if a != b}
    if changed != expected_pairs or len(shared) != 3584 or len(expected_pairs) != 512:
        raise ValueError("Original matched training pairs changed")
    if (any(a != b and hard.stratum(by_id[a]) != hard.stratum(by_id[b]) for a, b in changed) or
            {a for a, b in zip(*ordered, strict=True) if a == b} != shared):
        raise ValueError("Original shared or replacement strata changed")
    eval_groups = {by_id[i]["group_id"] for ids in original["evaluation_ids"].values() for i in ids}
    if any(by_id[i]["split"] != "train" or by_id[i]["group_id"] in eval_groups for ids in ordered for i in ids):
        raise ValueError("Continuation training crossed the evaluation split")

    plans = {}
    size = study.UPDATE_SIZE
    updates = original["optimizer_updates"]
    for seed in SEEDS:
        rng = random.Random(seed)
        indices = [block * size + offset for block in rng.sample(range(updates), updates)
                   for offset in rng.sample(range(size), size)]
        orders = {arm: [original["train_ids"][arm][i] for i in indices] for arm in hard.ROLES}
        if any(Counter(ids) != Counter(original["train_ids"][arm]) or ids == original["train_ids"][arm]
               for arm, ids in orders.items()):
            raise ValueError(f"Invalid replicated training order for {seed}")
        plan = dict(original, seed=seed, train_ids=orders, original_plan_sha256=study.sha256_file(hard.PLAN),
                    replication_protocol_sha256=study.sha256_file(PROTOCOL),
                    external_manifest_sha256=study.sha256_file(external.MANIFEST))
        path = REPORTS / f"seed_{seed}_plan.json"
        final.frozen_json(path, plan)
        plans[seed] = plan, path
    return plans


def historical_outputs(modes, inputs, original):
    data, hashes = {}, {}
    for mode, cells in modes.items():
        data[mode], hashes[mode] = {}, {}
        for cell in cells:
            identity = {"continuation_plan_sha256": original["continuation_plan_sha256"],
                        "external_manifest_sha256": original["external_manifest_sha256"],
                        "parent_sha256": original["checkpoint_hashes"]["final"], "model": original["checkpoint_hashes"][mode]}
            records, digest = study.eval_cell(None, inputs[cell], None, mode, cell, identity, run=evaluation.RUN)
            if digest != original["predictions_sha256"][mode][cell]:
                raise ValueError(f"Archived test predictions changed: {mode}/{cell}")
            data[mode][cell], hashes[mode][cell] = records, digest
    return data, hashes


def binary_diagnostics(raw):
    diagnostics = {}
    for cell in ("goemotions", *external.EMOTION_DOMAINS):
        diagnostics[cell] = {}
        for arm in ("final", *hard.ROLES):
            predictions = raw[arm][cell]
            p = [row["probabilities"][1] for row in predictions]
            diagnostics[cell][arm] = {
                "neutral_count": sum(row["prediction"] is True for row in predictions),
                "count": len(predictions),
                "max_neutral_probability": max(p),
                "auroc": float(roc_auc_score([row["gold"] for row in predictions], p)),
            }
    return diagnostics


def endpoints(result):
    domain = result["in_domain"]
    metric_names = {"banking77": "accuracy", "clinc150": "accuracy", "helpsteer2_confirmation": "mae",
                    "helpsteer2_challenge": "mae", "goemotions": "macro_f1", PRIMARY: "macro_f1"}
    for cell, metric in metric_names.items():
        values = {arm: (domain["metrics"][arm]["goemotions"]["human_disagreement"][metric] if cell == PRIMARY
                       else domain["metrics"][arm][cell][metric]) for arm in ("final", *hard.ROLES)}
        yield cell, metric, values, domain["paired_comparisons"][cell][COMPARISON]
    cross = result["cross_source"]
    values = {arm: cross["helpsteer1"]["metrics"][arm]["mae"] for arm in ("final", *hard.ROLES)}
    yield "helpsteer1", "mae", values, cross["helpsteer1"]["paired_comparisons"][COMPARISON]
    for cell in external.EMOTION_DOMAINS:
        metrics = cross[cell]["metrics"]
        for subset in metrics["final"]:
            values = {arm: metrics[arm][subset]["macro_f1"] for arm in ("final", *hard.ROLES)}
            name = cell if subset == "overall" else f"{cell}_{subset}"
            yield name, "macro_f1", values, cross[cell]["paired_comparisons"][subset][COMPARISON]


def summarize(runs, diagnostics, artifact_dir):
    cells = {}
    for seed, result in runs.items():
        for name, metric, values, delta in endpoints(result):
            cell = cells.setdefault(name, {"metric": metric, "by_seed": {}})
            cell["by_seed"][str(seed)] = {"values": values, **delta}
    for cell in cells.values():
        deltas = [record["delta"] for record in cell["by_seed"].values()]
        sign = -1 if cell["metric"] == "mae" else 1
        cell["difference"] = {**stats(deltas), "hard_mix_better_seeds": sum(sign * value > 0 for value in deltas),
                              "ordinary_better_seeds": sum(sign * value < 0 for value in deltas)}
    paths = {str(seed): study.relative(evaluation.REPORT if seed == hard.SEED else REPORTS / f"seed_{seed}_results.json")
             for seed in runs}
    result = {"training_seeds": list(runs), "primary_endpoint": PRIMARY, "artifact_dir": artifact_dir.as_posix(),
              "protocol_sha256": study.sha256_file(PROTOCOL), "original_plan_sha256": study.sha256_file(hard.PLAN),
              "external_manifest_sha256": study.sha256_file(external.MANIFEST), "individual_results": paths,
              "endpoints": cells, "binary_diagnostics_by_seed": {str(seed): values for seed, values in diagnostics.items()}}
    final.frozen_json(SUMMARY, result)
    print(f"Wrote {study.relative(SUMMARY)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", default=ART, type=Path)
    args = parser.parse_args()
    artifact_dir = args.artifact_dir.resolve()
    if artifact_dir == hard.ART.resolve() or artifact_dir.is_relative_to(hard.ART.resolve()):
        raise ValueError("Replicas require a separate output directory")
    data, by_id, corpus_hash = study.read_corpus()
    selected = read_json(final.SELECTION)
    parent = study.ROOT / selected["selected_model"]["checkpoint"]
    if not hard.PLAN.is_file():
        raise FileNotFoundError("Run the original continuation experiment before replication")
    original = hard.make_plan(data, by_id, corpus_hash, parent, selected)
    original_result = read_json(evaluation.REPORT)
    if (original["seed"] != hard.SEED or original["learning_rates"] != list(hard.LEARNING_RATES) or
            original_result["continuation_plan_sha256"] != study.sha256_file(hard.PLAN) or
            original_result["checkpoint_hashes"]["final"] != original["identity"]["parent_checkpoint_hashes"] or
            original_result["external_manifest_sha256"] != study.sha256_file(external.MANIFEST)):
        raise ValueError("Original result or its training/test freeze changed")
    if study.sha256_file(final.TEMPERATURES) != original_result["temperatures_sha256"]:
        raise ValueError("Original calibration changed")
    temperatures = read_json(final.TEMPERATURES)
    plans = freeze_plans(original, by_id)

    in_domain = {cell: [by_id[i] for i in ids] for cell, ids in original["evaluation_ids"].items()}
    outside = external.prepare(data, corpus_hash)
    inputs = {**in_domain, **outside}
    unchanged = {"base": tuple(outside), "final": tuple(outside), "score_specialist": ("helpsteer1",),
                 "noul_specialist": external.EMOTION_DOMAINS}
    raw, history_hashes = historical_outputs({**unchanged, **{arm: tuple(inputs) for arm in hard.ROLES}}, inputs, original_result)
    starting = read_json(study.RESULTS)
    for cell, rows in in_domain.items():
        raw["final"][cell], history_hashes["final"][cell] = evaluation.parent_predictions(cell, rows, starting)
        if history_hashes["final"][cell] != original_result["predictions_sha256"]["final"][cell]:
            raise ValueError(f"Initial mixed-model baseline changed: {cell}")
    diagnostics = {hard.SEED: binary_diagnostics(raw)}
    fixed = {arm: raw[arm] for arm in unchanged}
    fixed_hashes = {arm: history_hashes[arm] for arm in unchanged}
    runs = {hard.SEED: original_result}

    for seed, (plan, plan_path) in plans.items():
        print(f"Training paired continuation seed {seed}", flush=True)
        run = artifact_dir / f"seed_{seed}"
        for arm in hard.ROLES:
            study.train_arm(parent, arm, plan, by_id, run=run, plan_path=plan_path, learning_rates=hard.LEARNING_RATES)
            study.cleanup_cuda()
        training = {arm: study.check_completed(arm, plan, run=run, plan_path=plan_path) for arm in hard.ROLES}
        paths = {arm: study.checkpoint_path(arm, run) for arm in hard.ROLES}
        fresh, hashes = evaluation.evaluate_checkpoints(paths, inputs, dict.fromkeys(hard.ROLES, tuple(inputs)), plan,
                                                        plan_path=plan_path, run=run / "evaluation")
        raw = {**fixed, **fresh}
        diagnostics[seed] = binary_diagnostics(raw)
        result = {"seed": seed, "continuation_plan_sha256": study.sha256_file(plan_path),
                  "external_manifest_sha256": original_result["external_manifest_sha256"],
                  "temperatures_sha256": original_result["temperatures_sha256"], "training": training,
                  "predictions_sha256": {**fixed_hashes, **hashes},
                  "checkpoint_hashes": {**{arm: original_result["checkpoint_hashes"][arm] for arm in fixed},
                                        **{arm: record["checkpoint_hashes"] for arm, record in training.items()}},
                  "in_domain": evaluation.in_domain_results(raw, in_domain),
                  "cross_source": evaluation.cross_results(raw, outside, temperatures),
                  "binary_diagnostics": diagnostics[seed]}
        target = REPORTS / f"seed_{seed}_results.json"
        final.frozen_json(target, result)
        print(f"Wrote {study.relative(target)}", flush=True)
        runs[seed] = result
    summarize(runs, diagnostics, artifact_dir)


if __name__ == "__main__":
    main()
