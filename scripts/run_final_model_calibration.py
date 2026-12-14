"""Select a mixed Laya checkpoint using validation and fit independent temperatures."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

import run_multitask_decisions as study
import run_multitask_replication as replication
from laya_research.core import read_jsonl, write_json

ART = study.ROOT / "artifacts/final_multitask_model"
PROTOCOL = study.ROOT / "docs/final_multitask_model_protocol.md"
PLAN = study.ROOT / "reports/final_multitask_model_plan.json"
SELECTION = study.ROOT / "reports/final_multitask_model_selection.json"
TEMPERATURES = study.ROOT / "reports/final_multitask_temperatures.json"
RESULTS = study.ROOT / "reports/final_multitask_calibration.json"
DOMAINS = ("banking77", "clinc150", "helpsteer2", "goemotions")
VALIDATION_COUNTS = (1997, 3000, 1055, 3277)
CALIBRATION_COUNTS = (1002, 1498, 523, 2334)


def frozen_json(path, data):
    if path.exists():
        if replication.read_json(path) != data:
            raise ValueError(f"Existing frozen file changed: {path}")
    else:
        write_json(path, data)


def path_label(path):
    return study.relative(path) if path.is_relative_to(study.ROOT) else path.as_posix()


def checkpoints():
    summary = replication.read_json(replication.SUMMARY)
    artifact_dir = Path(summary["replication_artifacts"])
    models = {}
    for seed in summary["training_seeds"]:
        run = study.RUN if seed == study.SEED else artifact_dir / f"seed_{seed}"
        result_path = study.RESULTS if seed == study.SEED else study.ROOT / summary["seed_results"][str(seed)]
        result = replication.read_json(result_path)
        path = study.checkpoint_path("mixed", run)
        identity = study.model_hashes(path)
        if identity != result["checkpoint_hashes"]["mixed"]:
            raise ValueError(f"Mixed model no longer matches prior run: {seed}")
        models[str(seed)] = {"checkpoint": path_label(path), "checkpoint_hashes": identity,
                             "result_path": path_label(result_path), "result_sha256": study.sha256_file(result_path)}
    return models


def make_plan(data, corpus_hash, models):
    study_plan = replication.read_json(study.PLAN)
    if study_plan["corpus_sha256"] != corpus_hash:
        raise ValueError("Final evaluation must use the original corpus")
    splits = {}
    for split, expected in (("validation", VALIDATION_COUNTS), ("calibration", CALIBRATION_COUNTS)):
        splits[split] = {domain: [row["id"] for row in data if row["dataset"] == domain and row["split"] == split]
                         for domain in DOMAINS}
        if tuple(map(len, splits[split].values())) != expected:
            raise ValueError(f"Unexpected counts in frozen {split} role")
    groups_by_split = {}
    for row in data:
        old_split = groups_by_split.setdefault(row["group_id"], row["split"])
        if old_split != row["split"]:
            raise ValueError("Evaluation group crosses split roles")
    return {"protocol_sha256": study.sha256_file(PROTOCOL), "original_plan_sha256": study.sha256_file(study.PLAN),
            "corpus_sha256": corpus_hash, "candidates": models, "validation_ids": splits["validation"],
            "calibration_ids": splits["calibration"], "evaluation_ids": study_plan["evaluation_ids"]}


def validate_models(plan, by_id):
    validation = {domain: [by_id[row_id] for row_id in ids] for domain, ids in plan["validation_ids"].items()}
    catalogs = study.read_catalogs()
    measurements, files = {}, {}
    items = None
    for seed, model in plan["candidates"].items():
        agent = study.load_agent(study.ROOT / model["checkpoint"])
        if items is None:
            items = study.encode(agent, [row for rows in validation.values() for row in rows])
        measurements[seed], files[seed] = {}, {}
        for domain, rows in validation.items():
            p, checksum = study.eval_cell(agent, rows, items, seed, domain,
                                          {"plan_sha256": study.sha256_file(PLAN), "role": "validation",
                                           "model": model["checkpoint_hashes"]}, run=ART / "validation")
            if domain in catalogs:
                measurement = study.choice_metrics(p, catalogs[domain])["accuracy"]
            elif domain == "helpsteer2":
                measurement = float(np.mean([abs(row["expected_score"] - row["gold"]) for row in p]))
            else:
                measurement = study.binary_metrics(p)["macro_f1"]
            measurements[seed][domain] = measurement
            files[seed][domain] = checksum
            print(f"Validation seed {seed} {domain}: {measurement:.6f}", flush=True)
        del agent
        study.cleanup_cuda()
    axes = {seed: {"choice": (m["banking77"] + m["clinc150"]) / 2,
                   "score": -m["helpsteer2"], "noul": m["goemotions"]} for seed, m in measurements.items()}
    ranks = {seed: {a: 1 + sum(other[a] > val for other in axes.values()) for a, val in values.items()}
             for seed, values in axes.items()}
    winner = min(ranks, key=lambda seed: (sum(ranks[seed].values()), int(seed)))
    return {"plan_sha256": study.sha256_file(PLAN), "selected_seed": int(winner),
            "selected_model": plan["candidates"][winner], "validation_metrics": measurements,
            "endpoint_ranks": ranks, "sum_of_ranks": {seed: sum(x.values()) for seed, x in ranks.items()},
            "validation_predictions_sha256": files}


def gold_position(row):
    if "candidate_labels" in row:
        return row["candidate_labels"].index(row["gold"]) if row["candidate_contains_gold"] else -1
    return int(row["gold"])


def fit_temperature(rows, predictions):
    if any(row["split"] != "calibration" for row in rows):
        raise ValueError("Temperature fitting requires calibration rows")
    labels = np.asarray([gold_position(p) for p in predictions])
    hits = labels >= 0
    z = np.asarray([p["log_probabilities"] for p in predictions], dtype=np.float64)[hits]
    targets = labels[hits]
    if len(z) < 20 or not np.isfinite(z).all():
        raise ValueError("Insufficient valid calibration rows")

    def loss(log_t):
        scaled = z / math.exp(log_t)
        return float((logsumexp(scaled, axis=1) - scaled[np.arange(len(z)), targets]).mean())

    before = loss(0)
    fit = minimize_scalar(loss, bounds=(math.log(0.05), math.log(20)), method="bounded",
                          options={"xatol": 1e-10})
    if not fit.success or not math.isfinite(fit.fun):
        raise RuntimeError("Temperature fitting failed")
    best = min((0.0, float(fit.x)), key=loss)
    t = math.exp(best)
    return {"relative_temperature": t, "eligible_count": len(rows), "fit_count": len(z),
            "retrieval_misses": len(rows) - len(z), "fit_nll_before": before, "fit_nll_after": loss(best),
            "at_search_boundary": t < 0.0501 or t > 19.999}


def probabilities(log_probabilities, temperature):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")
    z = np.asarray(log_probabilities, dtype=np.float64) / temperature
    logp = z - logsumexp(z, axis=-1, keepdims=True)
    return np.exp(logp), logp


def reliability(rows, temperature):
    p, logp = probabilities([row["log_probabilities"] for row in rows], temperature)
    labels = np.asarray([gold_position(row) for row in rows])
    modes = p.argmax(axis=1)
    hits = labels >= 0
    index = np.arange(len(rows))[hits]
    confidence = p.max(axis=1)
    correct = modes == labels
    bins = np.minimum((15 * confidence).astype(int), 14)
    gap = np.bincount(bins, weights=confidence - correct, minlength=15)
    result = {"count": len(rows), "hits": int(hits.sum()), "accuracy": float(correct.mean()),
              "ece_15": float(np.abs(gap).sum() / len(rows)),
              "brier_multiclass": float(((p ** 2).sum() + len(rows) - 2 * p[index, labels[hits]].sum()) / len(rows)),
              "nll": float(-logp[index, labels[hits]].mean()),
              "mean_confidence": float(confidence.mean())}
    if "expected_score" in rows[0]:
        error = p @ np.arange(5) - labels
        result.update(mae=float(np.abs(error).mean()), rmse=float(np.sqrt((error ** 2).mean())))
    return result


def calibrate(selection, plan, by_id):
    model = selection["selected_model"]
    agent = study.load_agent(study.ROOT / model["checkpoint"])
    calibration = {domain: [by_id[row_id] for row_id in ids] for domain, ids in plan["calibration_ids"].items()}
    items = study.encode(agent, [row for rows in calibration.values() for row in rows])
    temperatures, paths = {}, {}
    for domain, rows in calibration.items():
        predictions, checksum = study.eval_cell(agent, rows, items, "selected", domain,
                                                {"selection_sha256": study.sha256_file(SELECTION), "role": "calibration",
                                                 "model": model["checkpoint_hashes"]}, run=ART / "calibration")
        temperatures[domain] = fit_temperature(rows, predictions)
        paths[domain] = checksum
        print(f"Fitted {domain} T={temperatures[domain]['relative_temperature']:.5f}", flush=True)
    return {"selection_sha256": study.sha256_file(SELECTION), "checkpoint_sha256": model["checkpoint_hashes"],
            "method": "Domain-wise relative temperature on unrounded NLL",
            "nll_bounds": [0.05, 20], "by_domain": temperatures, "calibration_predictions_sha256": paths}


def evaluate_temperatures(selection, plan, temperatures, by_id):
    selected_seed = selection["selected_seed"]
    replica = replication.read_json(replication.SUMMARY)
    run = study.RUN if selected_seed == study.SEED else Path(replica["replication_artifacts"]) / f"seed_{selected_seed}"
    prior_result_path = study.ROOT / selection["selected_model"]["result_path"]
    if study.sha256_file(prior_result_path) != selection["selected_model"]["result_sha256"]:
        raise ValueError("Prior results changed after model selection")
    prior_result = replication.read_json(prior_result_path)
    results, hashes = {}, {}
    for cell, ids in plan["evaluation_ids"].items():
        path = run / "mixed" / f"{cell}_predictions.jsonl"
        checksum = study.sha256_file(path)
        if checksum != prior_result["predictions_sha256"]["mixed"][cell]:
            raise ValueError(f"Frozen test cache changed for {cell}")
        predictions = read_jsonl(path)
        if [(p["id"], p["gold"], p["group_id"]) for p in predictions] != [
            (row_id, by_id[row_id]["gold"], by_id[row_id]["group_id"]) for row_id in ids]:
            raise ValueError(f"Mismatched test prediction rows for {cell}")
        domain = study.CELLS[cell][0]
        t = temperatures["by_domain"][domain]["relative_temperature"]
        after, _ = probabilities([p["log_probabilities"] for p in predictions], t)
        before = np.asarray([p["probabilities"] for p in predictions])
        if not np.array_equal(before.argmax(axis=1), after.argmax(axis=1)):
            raise ValueError(f"Positive scaling changed classifications for {cell}")
        results[cell] = {"before": reliability(predictions, 1.0), "after": reliability(predictions, t)}
        hashes[cell] = checksum
        if cell == "goemotions":
            hard = [p for p in predictions if p["category"] == "difficult"]
            results["goemotions_human_disagreement"] = {"before": reliability(hard, 1.0), "after": reliability(hard, t)}
    return {"selection_sha256": study.sha256_file(SELECTION), "temperatures_sha256": study.sha256_file(TEMPERATURES),
            "shipped_test_predictions_sha256": hashes, "metrics": results}


def main():
    data, by_id, corpus_hash = study.read_corpus()
    plan = make_plan(data, corpus_hash, checkpoints())
    frozen_json(PLAN, plan)
    selection = validate_models(plan, by_id)
    frozen_json(SELECTION, selection)
    print(f"Frozen final checkpoint: seed {selection['selected_seed']}", flush=True)
    temperatures = calibrate(selection, plan, by_id)
    frozen_json(TEMPERATURES, temperatures)
    result = evaluate_temperatures(selection, plan, temperatures, by_id)
    frozen_json(RESULTS, result)
    print(f"Wrote {study.relative(RESULTS)}", flush=True)


if __name__ == "__main__":
    main()
