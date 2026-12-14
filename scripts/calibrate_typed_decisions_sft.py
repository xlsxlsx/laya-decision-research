"""Fit post-hoc relative temperatures on validation predictions only."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from laya.common import answer_confidence, confidence_from_probs
from laya_research.core import temperature_scale

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_typed_decisions import ROOT, score  # noqa: E402

SOURCE_REPORT = ROOT / "reports" / "typed_decisions_sft_7_2_1.json"
SPLIT_MANIFEST = ROOT / "reports" / "typed_decisions_split_7_2_1.json"
PARAMETERS = ROOT / "reports" / "typed_decisions_temperatures.json"
RESULTS = ROOT / "reports" / "typed_decisions_temperature_calibration.json"
PREDICTIONS_DIR = ROOT / "artifacts" / "typed_decisions_sft" / "calibration"
PRIMARY = "by_type_hard_nll"
BOUNDS_BETA = (0.05, 20.0)  # relative T in [0.05, 20]


def read_cases(path):
    with Path(path).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Empty or duplicate case IDs: {path}")
    return rows


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def decision_records(cases):
    records = []
    for case in cases:
        for qid, question in case["questions"].items():
            kind = question["type"]
            answer = case["pred"][qid]
            gold = case["gold"][qid]
            keys = (["false", "true"] if kind == "noul" else
                    list(question["criteria"]) if kind == "choice" else
                    [str(i) for i in range(len(question["criteria"]))])
            probabilities = ([1 - answer["noul"], answer["noul"]] if kind == "noul" else
                             [answer["probabilities"][key] for key in keys])
            target = [gold["probabilities"][key] for key in keys]
            truth = str(gold["label"]).lower() if kind == "noul" else str(gold["label"])
            if truth not in keys:
                raise ValueError(f"Gold label absent: {case['id']}/{qid}")
            if any(not math.isfinite(p) or p < 0 for p in probabilities + target):
                raise ValueError(f"Invalid probability: {case['id']}/{qid}")
            total = sum(target)
            if total <= 0:
                raise ValueError(f"Zero gold mass: {case['id']}/{qid}")
            records.append({"case_id": case["id"], "type": kind, "gold_index": keys.index(truth),
                            "log_probabilities": [math.log(max(p, 1e-12)) for p in probabilities],
                            "target": [p / total for p in target]})
    return records


def fit_temperature(records, objective):
    if objective not in ("hard_nll", "soft_ce") or len(records) < 20:
        raise ValueError("Expected hard_nll or soft_ce and at least 20 validation decisions")
    n = len(records)
    width = max(len(record["target"]) for record in records)
    logp = np.full((n, width), -1e4, dtype=np.float64)
    target = np.zeros((n, width), dtype=np.float64)
    gold_index = np.zeros(n, dtype=np.int64)
    for index, record in enumerate(records):
        k = len(record["target"])
        logp[index, :k] = record["log_probabilities"]
        target[index, :k] = record["target"]
        gold_index[index] = record["gold_index"]

    def loss(beta):
        z = logp * beta
        peak = z.max(axis=1)
        log_partition = peak + np.log(np.exp(z - peak[:, None]).sum(axis=1))
        logq = z - log_partition[:, None]
        if objective == "hard_nll":
            return float(-logq[np.arange(n), gold_index].mean())
        return float(-(target * logq).sum(axis=1).mean())

    low, high = BOUNDS_BETA
    inverse_phi = (math.sqrt(5) - 1) / 2
    c = high - inverse_phi * (high - low)
    d = low + inverse_phi * (high - low)
    fc, fd = loss(c), loss(d)
    for _ in range(85):
        if fc < fd:
            high, d, fd = d, c, fc
            c = high - inverse_phi * (high - low)
            fc = loss(c)
        else:
            low, c, fc = c, d, fd
            d = low + inverse_phi * (high - low)
            fd = loss(d)
    beta = (low + high) / 2
    return {"temperature": 1 / beta, "beta": beta, "count": n,
            "objective": objective, "loss_before": loss(1.0), "loss_after": loss(beta),
            "at_search_boundary": beta < BOUNDS_BETA[0] + 1e-4 or beta > BOUNDS_BETA[1] - 1e-4}


def calibrate_cases(cases, temperatures):
    updated = copy.deepcopy(cases)
    for case in updated:
        for qid, question in case["questions"].items():
            kind = question["type"]
            answer = case["pred"][qid]
            keys = (["false", "true"] if kind == "noul" else
                    list(question["criteria"]) if kind == "choice" else
                    [str(i) for i in range(len(question["criteria"]))])
            p = ([1 - answer["noul"], answer["noul"]] if kind == "noul" else
                 [answer["probabilities"][key] for key in keys])
            old_index = max(range(len(p)), key=p.__getitem__)
            q = np.asarray(temperature_scale(p, temperatures[kind]), dtype=np.float64)
            new_index = int(q.argmax())
            if new_index != old_index:
                raise RuntimeError(f"Temperature changed argmax: {case['id']}/{qid}")
            if kind == "noul":
                answer["noul"] = float(q[1])
                answer["confidence"] = float(q.max())
            else:
                answer["probabilities"] = {key: float(value) for key, value in zip(keys, q)}
                answer["confidence"] = confidence_from_probs(q, len(q))
                if kind == "choice":
                    answer["choice"] = keys[new_index]
                else:
                    answer["score"] = float(sum(index * value for index, value in enumerate(q)))
            answer["answer_confidence"] = answer_confidence(q, len(q))
    return updated


def concise(metrics):
    return {key: metrics[key] for key in (
        "count", "correct", "accuracy", "ece_15", "nll", "hard_brier",
        "soft_brier", "soft_accuracy", "score_mae")}


def case_metric_arrays(cases):
    values = []
    for case in cases:
        rows = []
        for qid, question in case["questions"].items():
            kind = question["type"]
            answer = case["pred"][qid]
            gold = case["gold"][qid]
            keys = (["false", "true"] if kind == "noul" else
                    list(question["criteria"]) if kind == "choice" else
                    [str(i) for i in range(len(question["criteria"]))])
            p = np.asarray(([1 - answer["noul"], answer["noul"]] if kind == "noul" else
                            [answer["probabilities"][key] for key in keys]), dtype=np.float64)
            p /= p.sum()
            g = np.asarray([gold["probabilities"][key] for key in keys], dtype=np.float64)
            g /= g.sum()
            truth = str(gold["label"]).lower() if kind == "noul" else str(gold["label"])
            true_index = keys.index(truth)
            rows.append((float(p.max()), int(p.argmax() == true_index),
                         -math.log(max(float(p[true_index]), 1e-12)), float(((p - g) ** 2).sum())))
        if len(rows) != 5:
            raise RuntimeError(f"Expected five decisions in {case['id']}")
        values.append(rows)
    return np.asarray(values, dtype=np.float64)


def type_breakdown(cases):
    grouped = defaultdict(list)
    for case in cases:
        for qid, question in case["questions"].items():
            kind = question["type"]
            answer = case["pred"][qid]
            keys = (["false", "true"] if kind == "noul" else
                    list(question["criteria"]) if kind == "choice" else
                    [str(i) for i in range(len(question["criteria"]))])
            p = np.asarray(([1 - answer["noul"], answer["noul"]] if kind == "noul" else
                            [answer["probabilities"][key] for key in keys]), dtype=np.float64)
            p /= p.sum()
            gold = case["gold"][qid]
            g = np.asarray([gold["probabilities"][key] for key in keys], dtype=np.float64)
            g /= g.sum()
            truth = str(gold["label"]).lower() if kind == "noul" else str(gold["label"])
            grouped[kind].append((float(p.max()), int(p.argmax() == keys.index(truth)),
                                  -math.log(max(float(p[keys.index(truth)]), 1e-12)),
                                  float(((p - g) ** 2).sum())))
    result = {}
    for kind, rows in sorted(grouped.items()):
        values = np.asarray(rows, dtype=np.float64)
        bins = np.minimum((values[:, 0] * 15).astype(int), 14)
        ece = float(np.abs(np.bincount(bins, weights=values[:, 0] - values[:, 1], minlength=15)).sum() / len(rows))
        result[kind] = {"count": len(rows), "accuracy": float(values[:, 1].mean()),
                        "mean_confidence": float(values[:, 0].mean()), "ece_15": ece,
                        "nll": float(values[:, 2].mean()), "soft_brier": float(values[:, 3].mean())}
    return result


def case_bootstrap_delta(raw_cases, calibrated_cases, repetitions=1000, seed=20260924):
    before = case_metric_arrays(raw_cases)
    after = case_metric_arrays(calibrated_cases)
    if before.shape != after.shape:
        raise ValueError("Paired bootstrap requires identical case and question counts")
    rng = np.random.default_rng(seed)
    changes = {name: [] for name in ("ece_15", "nll", "soft_brier")}

    def ece(values):
        confidence = values[:, 0]
        correct = values[:, 1]
        bins = np.minimum((confidence * 15).astype(int), 14)
        return float(np.abs(np.bincount(bins, weights=confidence - correct, minlength=15)).sum() / len(values))

    for _ in range(repetitions):
        index = rng.integers(0, len(before), size=len(before))
        old = before[index].reshape(-1, 4)
        new = after[index].reshape(-1, 4)
        changes["ece_15"].append(ece(new) - ece(old))
        changes["nll"].append(float(new[:, 2].mean() - old[:, 2].mean()))
        changes["soft_brier"].append(float(new[:, 3].mean() - old[:, 3].mean()))
    return {name: {"lower_95": float(np.quantile(values, 0.025)),
                   "upper_95": float(np.quantile(values, 0.975))}
            for name, values in changes.items()}


def main():
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    manifest = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    cases = {}
    for split in ("validation", "test_10", "public_test"):
        info = source["splits"][split]
        cases[split] = read_cases(ROOT / info["predictions"])
        if len(cases[split]) != info["cases"]:
            raise RuntimeError(f"Case count changed in {split}")
        if split in manifest["case_ids"] and set(row["id"] for row in cases[split]) != set(manifest["case_ids"][split]):
            raise RuntimeError(f"Frozen split IDs changed in {split}")
        current = score(cases[split])
        for key in ("accuracy", "ece_15", "soft_brier", "nll"):
            if abs(current[key] - info["metrics"][key]) > 1e-10:
                raise RuntimeError(f"Prediction/report mismatch: {split}/{key}")
    if set(row["id"] for row in cases["validation"]) & set(row["id"] for row in cases["test_10"] + cases["public_test"]):
        raise RuntimeError("Calibration and test cases overlap")

    validation = decision_records(cases["validation"])
    by_type = defaultdict(list)
    for record in validation:
        by_type[record["type"]].append(record)
    if set(by_type) != {"choice", "noul", "score"}:
        raise RuntimeError("Not all decision types are present in validation data")
    checkpoint = ROOT / source["checkpoint"] / "model.safetensors"
    digest = hashlib.sha256()
    with checkpoint.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    sha = digest.hexdigest()
    configurations = {}
    for objective in ("hard_nll", "soft_ce"):
        global_fit = fit_temperature(validation, objective)
        per_type = {kind: fit_temperature(group, objective) for kind, group in sorted(by_type.items())}
        configurations[f"global_{objective}"] = {
            "fit": {"all": global_fit}, "temperatures": {kind: global_fit["temperature"] for kind in by_type}}
        configurations[f"by_type_{objective}"] = {
            "fit": per_type, "temperatures": {kind: result["temperature"] for kind, result in per_type.items()}}
    write_json(PARAMETERS, {
        "method": "posthoc_relative_temperature_on_rounded_laya_probabilities",
        "fit_source": "validation predictions only; 240 cases and 1200 decisions",
        "source_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_sha256": sha, "primary": PRIMARY,
        "beta_search_bounds": BOUNDS_BETA, "configurations": configurations,
    })

    results = {"source_report": str(SOURCE_REPORT.relative_to(ROOT)).replace("\\", "/"),
               "split_manifest": str(SPLIT_MANIFEST.relative_to(ROOT)).replace("\\", "/"),
               "checkpoint_sha256": sha, "parameters": str(PARAMETERS.relative_to(ROOT)).replace("\\", "/"),
               "primary": PRIMARY, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
               "splits": {}}
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    for split, raw in cases.items():
        raw_metrics = score(raw)
        split_results = {"case_count": len(raw), "uncalibrated": concise(raw_metrics),
                         "uncalibrated_by_type": type_breakdown(raw),
                         "candidates": {}, "candidate_by_type": {}, "prediction_files": {}}
        bootstrap_candidates = {}
        for name, config in configurations.items():
            updated = calibrate_cases(raw, config["temperatures"])
            metrics = score(updated)
            if metrics["correct"] != raw_metrics["correct"]:
                raise RuntimeError(f"Hard labels changed in {split}/{name}")
            split_results["candidates"][name] = concise(metrics)
            split_results["candidate_by_type"][name] = type_breakdown(updated)
            if name in (PRIMARY, "by_type_soft_ce"):
                bootstrap_candidates[name] = updated
            if name in (PRIMARY, "by_type_soft_ce"):
                output_path = PREDICTIONS_DIR / f"predictions_{split}_{name}.jsonl"
                with output_path.open("w", encoding="utf-8", newline="\n") as output:
                    for case in updated:
                        output.write(json.dumps(case, ensure_ascii=False, sort_keys=True) + "\n")
                split_results["prediction_files"][name] = str(output_path.relative_to(ROOT)).replace("\\", "/")
        if split != "validation":
            split_results["bootstrap_case_level_1000"] = {
                name: case_bootstrap_delta(raw, updated)
                for name, updated in bootstrap_candidates.items()}
        results["splits"][split] = split_results
        print(f"{split}: raw ECE={raw_metrics['ece_15']:.4f}, "
              f"primary ECE={split_results['candidates'][PRIMARY]['ece_15']:.4f}; "
              f"raw NLL={raw_metrics['nll']:.4f}, "
              f"primary NLL={split_results['candidates'][PRIMARY]['nll']:.4f}", flush=True)
    write_json(RESULTS, results)
    print(f"Parameters: {PARAMETERS}\nResults: {RESULTS}", flush=True)


if __name__ == "__main__":
    main()
