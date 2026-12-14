"""Calibrate frozen CLINC150 hard weights and preselect validation-only OOS gates."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from laya import load
from laya.common import QTYPES, collate_items, temp_bucket
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score

from evaluate_clinc150 import frozen_data, model_identity, read_jsonl, score150
from prepare_clinc150 import CONFIG, MANIFEST, ROOT, eval_candidates, normalized
from retrieve_banking77_candidates import rank_intents, sha256_file

PROTOCOL = ROOT / "docs/clinc150_calibration_oos_protocol.md"
OUT = ROOT / "reports/clinc150_calibration_oos"
ART = ROOT / "artifacts/clinc150/calibration_oos"
FROZEN_DATA = OUT / "candidate_manifest.json"
TARGET_FPR = 0.05
EXPECTED_MODEL_SHA = "4bdb3c77a7f691b74c62bf06e644b567dc75f99be14e22863675f451058c699f"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def freeze_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and read_json(path) != value:
        raise ValueError(f"Frozen artifact differs: {path}")
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def freeze_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and read_jsonl(path) != rows:
        raise ValueError(f"Frozen candidate or logit file differs: {path}")
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def prepare() -> tuple[dict[str, list[dict]], list[str], dict]:
    if not PROTOCOL.exists():
        raise ValueError("Freeze calibration/OOS protocol first")
    manifest = read_json(MANIFEST)
    categories = json.loads((ROOT / manifest["categories_path"]).read_text(encoding="utf-8"))
    for name in ("cases", "oos", "train_hard8"):
        entry = manifest["files"][name]
        if sha256_file(ROOT / entry["path"]) != entry["sha256"]:
            raise ValueError(f"Frozen input changed: {name}")
    cases = read_jsonl(ROOT / manifest["files"]["cases"]["path"])
    oos = read_jsonl(ROOT / manifest["files"]["oos"]["path"])
    train = [row for row in cases if row["split"] == "train"]
    if len(train) != 13495:
        raise ValueError("Unexpected train-only retrieval pool")
    sets = {f"id_{split}": {normalized(row["state"]) for row in cases if row["split"] == split}
            for split in ("train", "validation", "calibration", "test")}
    sets.update({f"oos_{split}": {normalized(row["state"]) for row in oos if row["split"] == split}
                 for split in ("train", "validation", "test")})
    for first in sets:
        for second in sets:
            if first < second and sets[first] & sets[second]:
                raise ValueError(f"Text overlap requires a new protocol: {first}/{second}")
    rows_by_split = {}
    file_entries = {}
    for split in ("calibration", "validation", "test"):
        rows, checked_categories, _ = frozen_data(split)
        if checked_categories != categories:
            raise ValueError("Intent inventory changed")
        name = f"id_{split}"
        rows_by_split[name] = rows
        entry = manifest["files"][f"retrieved8_{split}"]
        file_entries[name] = {"path": entry["path"], "sha256": entry["sha256"], "count": len(rows)}
    if len(rows_by_split["id_calibration"]) != 1500 or \
            sum(row["retrieval_hit"] for row in rows_by_split["id_calibration"]) != 1489:
        raise ValueError("Expected 1489 retrieval hits among 1500 independent calibration rows")
    for split in ("validation", "test"):
        subset = [row for row in oos if row["split"] == split]
        expected = 100 if split == "validation" else 1000
        if len(subset) != expected:
            raise ValueError("Unexpected official OOS split size")
        ranked, _ = rank_intents(train, subset, categories, **CONFIG)
        rows = [eval_candidates(row, ranking, categories) for row, ranking in zip(subset, ranked)]
        if any(row["gold_intent"] != "oos" or row["retrieval_hit"] for row in rows):
            raise ValueError("OOS labels entered the supported candidate set")
        name = f"oos_{split}"
        path = ROOT / f"data/processed/clinc150_oos_retrieved8_{split}.jsonl"
        freeze_jsonl(path, rows)
        rows_by_split[name] = rows
        file_entries[name] = {"path": str(path.relative_to(ROOT)).replace("\\", "/"),
                              "sha256": sha256_file(path), "count": len(rows)}
    identity = {"protocol_sha256": sha256_file(PROTOCOL),
                "parent_manifest_sha256": sha256_file(MANIFEST),
                "model_sha256": EXPECTED_MODEL_SHA,
                "train_retrieval_count": len(train), "retriever": CONFIG,
                "candidate_generation_uses_gold": False,
                "normalized_text_overlap_count": 0,
                "threshold_objective": "maximize ID validation coverage at empirical OOS validation FPR <= 0.05",
                "files": file_entries}
    freeze_json(FROZEN_DATA, identity)
    return rows_by_split, categories, identity


def fit_temperature(rows: list[dict]) -> dict:
    if not rows or any(row["split"] != "calibration" or row["gold_intent"] == "oos" for row in rows):
        raise ValueError("Temperature fit requires only in-scope calibration rows")
    hits = [row for row in rows if row["retrieval_hit"]]
    if len(hits) < 20:
        raise ValueError("Too few calibration hits")
    z = np.asarray([row["logits"] for row in hits], dtype=np.float64)
    labels = np.asarray([row["candidate_intents"].index(row["gold_intent"]) for row in hits])
    def loss(log_t: float) -> float:
        scaled = z / math.exp(log_t)
        return float(np.mean(logsumexp(scaled, axis=1) - scaled[np.arange(len(hits)), labels]))
    fitted = minimize_scalar(loss, bounds=(math.log(0.05), math.log(20)), method="bounded",
                             options={"xatol": 1e-10})
    if not fitted.success or not math.isfinite(fitted.fun):
        raise RuntimeError("Temperature fit failed")
    log_t = float(fitted.x) if fitted.fun <= loss(0.0) else 0.0
    return {"relative_temperature": math.exp(log_t), "calibration_hits": len(hits),
            "excluded_calibration_misses": len(rows) - len(hits),
            "hit_nll_before": loss(0), "hit_nll_after": loss(log_t),
            "bounds": [0.05, 20],
            "at_search_boundary": math.exp(log_t) < 0.0501 or math.exp(log_t) > 19.999}


def logits(agent, rows: list[dict], name: str, identity: dict, *, artifact_dir: Path = ART,
           data_sha256: str | None = None) -> list[dict]:
    path = artifact_dir / f"{name}_logits.jsonl"
    meta_path = artifact_dir / f"{name}_logits.meta.json"
    active_t = agent.temperature_by_options.get(temp_bucket(QTYPES["choice"], 8),
                                                 agent.temperature[QTYPES["choice"]])
    cache_identity = {**identity, "data_sha256": data_sha256 or read_json(FROZEN_DATA)["files"][name]["sha256"],
                      "count": len(rows), "active_eight_option_temperature": active_t,
                      "method": "single-state Laya _forward, active-temperature-scaled logits"}
    if path.exists() and meta_path.exists():
        meta = read_json(meta_path)
        if any(meta.get(key) != value for key, value in cache_identity.items()) or \
                meta["logits_sha256"] != sha256_file(path):
            raise ValueError(f"Cached logits changed: {name}")
        cached = read_jsonl(path)
        if len(cached) != len(rows) or any(a["id"] != b["id"] or a["gold_intent"] != b["gold_intent"] or
                                           a["candidate_intents"] != b["candidate_intents"]
                                           for a, b in zip(cached, rows)):
            raise ValueError("Cached logits not paired with candidates")
        return cached
    predictions = []
    agent.model.eval()
    with torch.inference_mode():
        for index, row in enumerate(rows, 1):
            question = {"type": "choice", "instructions": row["instructions"], "criteria": row["criteria"]}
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
            z = raw[0, :8].astype(np.float64) / active_t
            if not np.isfinite(z).all():
                raise ValueError("Nonfinite option logits")
            predictions.append({key: row[key] for key in ("id", "source_id", "split", "gold_intent",
                                                          "candidate_intents", "retrieval_hit")})
            predictions[-1].update(logits=z.tolist(), latency_ms=1000 * (time.perf_counter() - started))
            if index % 500 == 0 or index == len(rows):
                print(f"CLINC150 {name} logits {index}/{len(rows)}", flush=True)
    freeze_jsonl(path, predictions)
    freeze_json(meta_path, {**cache_identity, "logits_sha256": sha256_file(path)})
    return predictions


def probabilities(rows: list[dict], temperature: float) -> list[dict]:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")
    output = []
    for row in rows:
        original = np.asarray(row["logits"], dtype=np.float64)
        z = original / temperature
        logp = z - logsumexp(z)
        choice = int(np.argmax(z))
        if choice != int(np.argmax(original)):
            raise AssertionError("Temperature altered argmax")
        output.append({**{key: row[key] for key in ("id", "source_id", "split", "gold_intent",
                                                   "candidate_intents", "retrieval_hit", "latency_ms")},
                       "probabilities": np.exp(logp).tolist(), "log_probabilities": logp.tolist(),
                       "prediction_intent": row["candidate_intents"][choice]})
    return output


def choose_threshold(id_rows: list[dict], oos_rows: list[dict], target: float = TARGET_FPR) -> dict:
    if not id_rows or not oos_rows or any(row["split"] != "validation" for row in id_rows + oos_rows):
        raise ValueError("Threshold selection requires ID and OOS validation only")
    if any(row["gold_intent"] == "oos" for row in id_rows) or any(row["gold_intent"] != "oos" for row in oos_rows):
        raise ValueError("Scope labels are inconsistent")
    if not 0 <= target <= 1:
        raise ValueError("Invalid false acceptance target")
    id_scores = np.asarray([max(row["probabilities"]) for row in id_rows], dtype=np.float64)
    oos_scores = np.asarray([max(row["probabilities"]) for row in oos_rows], dtype=np.float64)
    candidates = np.unique(np.concatenate(([0.0, np.nextafter(1.0, np.inf)], id_scores, oos_scores)))
    feasible = []
    for threshold in candidates:
        id_count = int(np.count_nonzero(id_scores >= threshold))
        oos_count = int(np.count_nonzero(oos_scores >= threshold))
        if oos_count / len(oos_scores) <= target:
            feasible.append((id_count, -oos_count, float(threshold)))
    accepted_id, negative_oos, threshold = max(feasible)
    return {"threshold": threshold, "accept_rule": "max probability >= threshold",
            "id_validation_count": len(id_rows), "oos_validation_count": len(oos_rows),
            "id_validation_accepted": accepted_id, "id_validation_coverage": accepted_id / len(id_rows),
            "oos_validation_accepted": -negative_oos, "oos_validation_fpr": -negative_oos / len(oos_rows),
            "target_oos_fpr": target,
            "tie_break": "highest ID acceptance, then lowest OOS acceptance, then highest threshold"}


def selective_metrics(id_rows: list[dict], oos_rows: list[dict], threshold: float) -> dict:
    accepted_id = [row for row in id_rows if max(row["probabilities"]) >= threshold]
    accepted_oos = [row for row in oos_rows if max(row["probabilities"]) >= threshold]
    errors = sum(row["prediction_intent"] != row["gold_intent"] for row in accepted_id)
    fpr = len(accepted_oos) / len(oos_rows)
    y = [1] * len(id_rows) + [0] * len(oos_rows)
    confidence = [max(row["probabilities"]) for row in id_rows + oos_rows]
    return {
        "id_count": len(id_rows), "oos_count": len(oos_rows),
        "id_accepted": len(accepted_id), "id_coverage": len(accepted_id) / len(id_rows),
        "id_accepted_errors": errors,
        "id_accepted_error_rate": errors / len(accepted_id) if accepted_id else None,
        "id_accepted_retrieval_misses": sum(not row["retrieval_hit"] for row in accepted_id),
        "oos_accepted": len(accepted_oos), "oos_false_acceptance_rate": fpr,
        "target_oos_fpr": TARGET_FPR, "target_met_on_this_split": fpr <= TARGET_FPR,
        "auroc_id_positive_max_probability": float(roc_auc_score(y, confidence)),
        "auroc_label_definition": "ID=1, OOS=0; score=max probability of eight supported intents",
        "mean_oos_max_probability": statistics.mean(max(row["probabilities"]) for row in oos_rows),
        "oos_fraction_max_probability_above_0_9": sum(max(row["probabilities"]) >= 0.9 for row in oos_rows) / len(oos_rows),
    }


def intent_metrics(rows: list[dict], categories: list[str]) -> dict:
    metrics = score150(rows, categories)
    losses = [-row["log_probabilities"][row["candidate_intents"].index(row["gold_intent"])]
              for row in rows if row["retrieval_hit"]]
    metrics["nll_on_retrieval_hits"] = statistics.mean(losses)
    if not metrics["retrieval_misses"]:
        metrics["nll_end_to_end"] = statistics.mean(losses)
    metrics["nll_computation"] = "raw logits float64 logsumexp without probability floor; misses excluded only from hit NLL"
    return metrics


def rounding_audit(rows: list[dict], name: str) -> dict:
    old = read_jsonl(ROOT / f"artifacts/clinc150/hard/{name}_predictions.jsonl")
    if len(old) != len(rows) or any(a["id"] != b["id"] or a["candidate_intents"] != b["candidate_intents"]
                                    for a, b in zip(old, rows)):
        raise ValueError("Historical predictions are unpaired")
    return {"raw_vs_prior_label_changes": sum(a["prediction_intent"] != b["prediction_intent"]
                                               for a, b in zip(old, rows)),
            "max_probability_absolute_difference": max(abs(x-y) for a, b in zip(old, rows)
                                                       for x, y in zip(a["probabilities"], b["probabilities"]))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    splits, categories, data_identity = prepare()
    if args.prepare_only:
        print(json.dumps(data_identity, indent=2), flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    checkpoint, model_id = model_identity("hard")
    if model_id["model_sha256"] != EXPECTED_MODEL_SHA:
        raise ValueError("Protocol-selected hard checkpoint changed")
    training = read_json(ROOT / "reports/clinc150_hard_training.json")
    parent_manifest = read_json(MANIFEST)
    if training["data_manifest_sha256"] != sha256_file(MANIFEST) or \
            training["training_data_sha256"] != parent_manifest["files"]["train_hard8"]["sha256"]:
        raise ValueError("Selected hard model was trained on different source data")
    identity = {"model_sha256": model_id["model_sha256"],
                "config_sha256": sha256_file(Path(checkpoint) / "rl_agent_config.json"),
                "candidate_manifest_sha256": sha256_file(FROZEN_DATA)}
    agent = load(checkpoint, device="cuda")
    if agent.device.type != "cuda":
        raise RuntimeError("Selected model did not load on CUDA")
    cal_logits = logits(agent, splits["id_calibration"], "id_calibration", identity)
    temperature = fit_temperature(cal_logits)
    frozen_temperature = {**identity, **temperature,
                          "calibration_logits_sha256": sha256_file(ART / "id_calibration_logits.jsonl")}
    freeze_json(OUT / "temperature.json", frozen_temperature)
    validation_logits = logits(agent, splits["id_validation"], "id_validation", identity)
    oos_validation_logits = logits(agent, splits["oos_validation"], "oos_validation", identity)
    modes = {"raw": 1.0, "calibrated": temperature["relative_temperature"]}
    policies = {}
    for mode, t in modes.items():
        policies[mode] = choose_threshold(probabilities(validation_logits, t),
                                          probabilities(oos_validation_logits, t))
    policy_identity = {**identity, "temperature_sha256": sha256_file(OUT / "temperature.json"),
                       "validation_logits_sha256": sha256_file(ART / "id_validation_logits.jsonl"),
                       "oos_validation_logits_sha256": sha256_file(ART / "oos_validation_logits.jsonl"),
                       "policies": policies}
    # Both the temperature and the gates are frozen before this stage's test inference.
    freeze_json(OUT / "thresholds.json", policy_identity)
    test_logits = logits(agent, splits["id_test"], "id_test", identity)
    oos_test_logits = logits(agent, splits["oos_test"], "oos_test", identity)
    del agent
    torch.cuda.empty_cache()
    results = {"data_identity": data_identity, "model_identity": model_id,
               "temperature": frozen_temperature, "thresholds": policies, "modes": {},
               "no_support_detection_head_trained": True,
               "test_class_ratio_id_to_oos": "4500:1000",
               "limitation": "Single temperature calibrates in-scope candidate probabilities; empirical validation OOS FPR does not guarantee test or deployment risk."}
    for mode, t in modes.items():
        id_cal = probabilities(cal_logits, t)
        id_val = probabilities(validation_logits, t)
        oos_val = probabilities(oos_validation_logits, t)
        id_test = probabilities(test_logits, t)
        oos_test = probabilities(oos_test_logits, t)
        results["modes"][mode] = {
            "id_calibration": intent_metrics(id_cal, categories),
            "id_validation": intent_metrics(id_val, categories),
            "id_test": intent_metrics(id_test, categories),
            "validation_scope_policy": selective_metrics(id_val, oos_val, policies[mode]["threshold"]),
            "test_scope_policy": selective_metrics(id_test, oos_test, policies[mode]["threshold"]),
        }
        freeze_jsonl(ART / f"{mode}_id_test_probabilities.jsonl", id_test)
        freeze_jsonl(ART / f"{mode}_oos_test_probabilities.jsonl", oos_test)
        if mode == "raw":
            results["historical_rounding_audit"] = {"validation": rounding_audit(id_val, "validation"),
                                                     "test": rounding_audit(id_test, "test")}
        else:
            raw_labels = [row["prediction_intent"] for row in probabilities(test_logits, 1.0)]
            if raw_labels != [row["prediction_intent"] for row in id_test]:
                raise AssertionError("Calibration changed test predictions")
    freeze_json(OUT / "results.json", results)
    print(json.dumps({"temperature": temperature, "modes": {
        mode: {"id_test_ece": result["id_test"]["ece_15_end_to_end"],
               "id_test_accuracy": result["id_test"]["end_to_end_accuracy"],
               "scope": result["test_scope_policy"]}
        for mode, result in results["modes"].items()}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
