"""Fit one temperature per frozen BANKING77 hard model on independent calibration hits."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from laya import load
from laya.common import QTYPES, collate_items, temp_bucket
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from evaluate_banking77_retrieved import score
from prepare_banking77_multiseed import SEEDS
from retrieve_banking77_candidates import (SELECTION, SOURCE, SOURCE_MANIFEST,
                                           load_data, make_candidates, rank_intents)
from train_banking77_continuation import ROOT, sha256_file

CAL_DATA = ROOT / "data/processed/banking77_retrieved8_calibration.jsonl"
CAL_MANIFEST = ROOT / "reports/banking77_retrieved8_calibration_manifest.json"
OUT = ROOT / "reports/banking77_calibration"
ART = ROOT / "artifacts/banking77/calibration"
TEST_DATA = ROOT / "data/processed/banking77_retrieved8_test.jsonl"
TEST_MANIFEST = ROOT / "reports/banking77_retrieved8_test_manifest.json"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def prepare_calibration() -> tuple[list[dict], list[str]]:
    selection = read_json(SELECTION)
    if sha256_file(SOURCE) != selection["source_data_sha256"] or \
            sha256_file(SOURCE_MANIFEST) != selection["source_manifest_sha256"]:
        raise ValueError("Frozen retrieval source changed")
    train, _, _, categories, _ = load_data()
    calibration = [row for row in read_jsonl(SOURCE) if row["split"] == "calibration"]
    if len(calibration) != 1002:
        raise ValueError("Expected 1002 independent calibration questions")
    ranked, _ = rank_intents(train, calibration, categories, **selection["selected"])
    candidates = make_candidates(calibration, ranked, categories)
    # Compare bytes before replacing a previously frozen file.
    if CAL_DATA.exists() and read_jsonl(CAL_DATA) != candidates:
        raise ValueError("Frozen calibration candidates changed")
    write_jsonl(CAL_DATA, candidates)
    manifest = {"selection_sha256": sha256_file(SELECTION),
                "source_data_sha256": sha256_file(SOURCE),
                "calibration_data_sha256": sha256_file(CAL_DATA),
                "count": len(candidates),
                "retrieval_hits": sum(row["retrieval_hit"] for row in candidates),
                "test_labels_used": False,
                "fit_rule": "one positive relative temperature per model; NLL on calibration retrieval hits"}
    if CAL_MANIFEST.exists() and read_json(CAL_MANIFEST) != manifest:
        raise ValueError("Frozen calibration manifest changed")
    write_json(CAL_MANIFEST, manifest)
    return candidates, categories


def fit_temperature(rows: list[dict]) -> dict:
    if not rows or any(row["split"] != "calibration" for row in rows):
        raise ValueError("Temperature must be fitted only on calibration rows")
    hits = [row for row in rows if row["retrieval_hit"]]
    if len(hits) < 20:
        raise ValueError("Too few calibration hits")
    z = np.array([row["logits"] for row in hits], dtype=np.float64)
    labels = np.array([row["candidate_intents"].index(row["gold_intent"]) for row in hits])
    def nll(log_t: float) -> float:
        scaled = z / math.exp(log_t)
        return float(np.mean(logsumexp(scaled, axis=1) - scaled[np.arange(len(hits)), labels]))
    fit = minimize_scalar(nll, bounds=(math.log(0.05), math.log(20)), method="bounded",
                          options={"xatol": 1e-10})
    if not fit.success or not math.isfinite(fit.fun):
        raise RuntimeError("Temperature fitting failed")
    # Include the identity transform explicitly.
    log_t = float(fit.x) if fit.fun <= nll(0) else 0.0
    temperature = math.exp(log_t)
    return {"relative_temperature": temperature, "count": len(hits),
            "excluded_retrieval_misses": len(rows) - len(hits),
            "loss_before": nll(0), "loss_after": nll(log_t),
            "bounds": [0.05, 20],
            "at_search_boundary": temperature < 0.0501 or temperature > 19.999}


def predict_logits(agent, rows: list[dict], seed: int, split: str,
                   model_sha: str, data_sha: str, config_sha: str) -> list[dict]:
    path = ART / f"seed_{seed}_{split}_logits.jsonl"
    meta_path = ART / f"seed_{seed}_{split}_logits_meta.json"
    identity = {"model_sha256": model_sha, "data_sha256": data_sha,
                "config_sha256": config_sha,
                "active_temperature": agent.temperature_by_options.get(temp_bucket(QTYPES["choice"], 8),
                                                                        agent.temperature[QTYPES["choice"]]),
                "count": len(rows), "method": "laya single-state _forward; float64 softmax; logits divided by active runtime temperature"}
    if path.exists() and meta_path.exists():
        meta = read_json(meta_path)
        if any(meta[k] != v for k, v in identity.items()) or meta["logits_sha256"] != sha256_file(path):
            raise ValueError("Cached raw logits changed")
        cached = read_jsonl(path)
        if len(cached) != len(rows) or any(a["id"] != b["id"] for a, b in zip(cached, rows)):
            raise ValueError("Cached logits are not paired")
        return cached
    results = []
    agent.model.eval()
    with torch.inference_mode():
        for index, row in enumerate(rows, 1):
            question = {"type": "choice", "instructions": row["instructions"],
                        "criteria": row["criteria"]}
            agent._check_question("intent", question)
            internal = {"intent": agent._to_internal(question)}
            torch.cuda.synchronize()
            started = time.perf_counter()
            items = agent._encode_state(row["state"], ["intent"], internal)
            if len(items[0]["markers"]) != 8:
                raise ValueError("Expected eight untruncated option markers")
            raw, _ = agent._forward(collate_items([items], agent.tok.pad_token_id))
            if agent.device.type != "cuda":
                raise RuntimeError("Unexpected device fallback")
            torch.cuda.synchronize()
            elapsed = 1000 * (time.perf_counter() - started)
            t_active = agent.temperature_by_options.get(temp_bucket(QTYPES["choice"], 8),
                                                        agent.temperature[QTYPES["choice"]])
            z = raw[0, :8].astype(np.float64) / t_active
            if not np.isfinite(z).all():
                raise ValueError("Non-finite raw logits")
            results.append({"id": row["id"], "source_id": row["source_id"],
                            "split": split, "gold_intent": row["gold_intent"],
                            "candidate_intents": row["candidate_intents"],
                            "retrieval_hit": row["retrieval_hit"], "logits": z.tolist(),
                            "active_temperature": t_active, "latency_ms": elapsed})
            if index % 500 == 0 or index == len(rows):
                print(f"seed={seed} {split} raw logits {index}/{len(rows)}", flush=True)
    write_jsonl(path, results)
    write_json(meta_path, {**identity, "logits_sha256": sha256_file(path)})
    return results


def evaluate(rows: list[dict], temperature: float, categories: list[str]) -> tuple[dict, list[dict]]:
    predictions = []
    losses = []
    for row in rows:
        z = np.array(row["logits"], dtype=np.float64) / temperature
        logp = z - logsumexp(z)
        p = np.exp(logp)
        choice = int(np.argmax(z))
        if choice != int(np.argmax(row["logits"])):
            raise AssertionError("Positive temperature changed prediction")
        predictions.append({**{k: row[k] for k in ("id", "source_id", "gold_intent",
                                                   "candidate_intents", "retrieval_hit", "latency_ms")},
                            "probabilities": p.tolist(),
                            "prediction_intent": row["candidate_intents"][choice]})
        if row["retrieval_hit"]:
            losses.append(float(-logp[row["candidate_intents"].index(row["gold_intent"])]))
    metrics = score(predictions, categories, expected_count=len(rows))
    metrics["nll_on_retrieval_hits"] = statistics.mean(losses)
    if all(row["retrieval_hit"] for row in rows):
        metrics["nll_end_to_end"] = statistics.mean(losses)
    metrics["nll_computation"] = "float64 logsumexp of scaled logits, without probability floor"
    hits = [row for row in predictions if row["retrieval_hit"]]
    misses = [row for row in predictions if not row["retrieval_hit"]]
    metrics["mean_confidence_on_retrieval_misses"] = (
        statistics.mean(max(row["probabilities"]) for row in misses) if misses else None)
    metrics["mean_confidence_on_errors"] = statistics.mean(
        max(row["probabilities"]) for row in predictions
        if row["prediction_intent"] != row["gold_intent"])
    metrics["fixed_thresholds"] = {}
    for threshold in (0.8, 0.9, 0.95):
        accepted = [r for r in predictions if max(r["probabilities"]) >= threshold]
        metrics["fixed_thresholds"][str(threshold)] = {
            "accepted": len(accepted), "coverage": len(accepted) / len(predictions),
            "accepted_error_rate": (sum(r["prediction_intent"] != r["gold_intent"]
                                         for r in accepted) / len(accepted) if accepted else None),
            "accepted_retrieval_misses": sum(not r["retrieval_hit"] for r in accepted)}
    metrics["conditional_ece_on_hits"] = score(hits, categories, expected_count=len(hits))["ece_15_end_to_end"]
    return metrics, predictions


def run(seed: int, calibration: list[dict], categories: list[str]) -> dict:
    summary_path = ROOT / "reports/banking77_multiseed" / f"seed_{seed}_hard_training.json"
    summary = read_json(summary_path)
    checkpoint = ROOT / summary["checkpoint"]
    model_sha = sha256_file(checkpoint / "model.safetensors")
    if model_sha != summary["checkpoint_sha256"]:
        raise ValueError("Frozen hard checkpoint changed")
    train_path = ROOT / "data/processed/banking77_multiseed" / f"seed_{seed}_hard.jsonl"
    if sha256_file(train_path) != summary["training_data_sha256"]:
        raise ValueError("Actual training data changed")
    actual_train = read_jsonl(train_path)
    cal_ids = {row["source_id"] for row in calibration}
    if cal_ids & {row["source_id"] for row in actual_train}:
        raise ValueError("Calibration overlaps gradient training")
    test_manifest = read_json(TEST_MANIFEST)
    if sha256_file(TEST_DATA) != test_manifest["test_candidates_sha256"] or \
            sha256_file(SELECTION) != test_manifest["selection_sha256"]:
        raise ValueError("Frozen test candidates changed")
    test = read_jsonl(TEST_DATA)
    if cal_ids & {row["source_id"] for row in test}:
        raise ValueError("Calibration overlaps test")
    agent = load(str(checkpoint), device="cuda")
    config_sha = sha256_file(checkpoint / "rl_agent_config.json")
    cal_logits = predict_logits(agent, calibration, seed, "calibration", model_sha, sha256_file(CAL_DATA), config_sha)
    parameter = fit_temperature(cal_logits)
    # Freeze fitted parameters before obtaining this run's test logits.
    parameters_path = OUT / f"seed_{seed}_temperature.json"
    parameters = {"seed": seed, "model_sha256": model_sha,
                  "config_sha256": config_sha,
                  "calibration_logits_sha256": sha256_file(ART / f"seed_{seed}_calibration_logits.jsonl"),
                  "calibration_manifest_sha256": sha256_file(CAL_MANIFEST), **parameter}
    if parameters_path.exists() and read_json(parameters_path) != parameters:
        raise ValueError("Existing fitted temperature differs")
    write_json(parameters_path, parameters)
    test_logits = predict_logits(agent, test, seed, "test", model_sha, sha256_file(TEST_DATA), config_sha)
    del agent
    torch.cuda.empty_cache()
    result = {"seed": seed, "parameters": parameters, "splits": {},
              "timestamp_utc": datetime.now(timezone.utc).isoformat()}
    for name, rows in (("calibration", cal_logits), ("test", test_logits)):
        original_metrics, original = evaluate(rows, 1, categories)
        calibrated_metrics, calibrated = evaluate(rows, parameter["relative_temperature"], categories)
        if [r["prediction_intent"] for r in original] != [r["prediction_intent"] for r in calibrated]:
            raise AssertionError("Calibrating changed labels")
        output = ART / f"seed_{seed}_{name}_calibrated.jsonl"
        write_jsonl(output, calibrated)
        result["splits"][name] = {"raw": original_metrics, "calibrated": calibrated_metrics,
                                  "calibrated_predictions_path": str(output.relative_to(ROOT)).replace("\\", "/")}
        if name == "test":
            old = read_jsonl(ROOT / "artifacts/banking77/multiseed" / f"seed_{seed}/hard/test_predictions.jsonl")
            if len(old) != len(original) or any(a["id"] != b["id"] or
                                               a["candidate_intents"] != b["candidate_intents"]
                                               for a, b in zip(old, original)):
                raise ValueError("Raw logits are not paired with historical API predictions")
            result["historical_rounding_audit"] = {
                "raw_vs_stored_label_changes": sum(a["prediction_intent"] != b["prediction_intent"]
                                                   for a, b in zip(old, original)),
                "max_probability_absolute_difference": max(abs(x-y) for a, b in zip(old, original)
                                                            for x, y in zip(a["probabilities"], b["probabilities"]))}
    write_json(OUT / f"seed_{seed}_results.json", result)
    print(json.dumps({"seed": seed, "temperature": parameter["relative_temperature"],
                      "accuracy": result["splits"]["test"]["calibrated"]["end_to_end_accuracy"],
                      "ece_before": result["splits"]["test"]["raw"]["ece_15_end_to_end"],
                      "ece_after": result["splits"]["test"]["calibrated"]["ece_15_end_to_end"]}), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    calibration, categories = prepare_calibration()
    for seed in ((args.seed,) if args.seed else SEEDS):
        run(seed, calibration, categories)
    if not args.seed:
        results = [read_json(OUT / f"seed_{seed}_results.json") for seed in SEEDS]
        aggregate = {}
        for mode in ("raw", "calibrated"):
            aggregate[mode] = {}
            for metric in ("end_to_end_accuracy", "ece_15_end_to_end", "brier_77_end_to_end",
                           "nll_on_retrieval_hits", "conditional_ece_on_hits"):
                values = [r["splits"]["test"][mode][metric] for r in results]
                aggregate[mode][metric] = {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}
        write_json(OUT / "summary.json", {"seeds": list(SEEDS), "aggregate": aggregate,
                                           "relative_temperatures": [r["parameters"]["relative_temperature"] for r in results]})
        print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    main()
