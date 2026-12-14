"""Audit and compare native ordinal helpfulness scores with prompt-group bootstrap."""

from __future__ import annotations

import json
import math
from collections import defaultdict

import numpy as np

from evaluate_helpsteer2 import (MANIFEST, ROOT, constant_baselines, model_identity,
                                 read_frozen, read_jsonl, score_rows, sha256_file)

OUTPUT = ROOT / "reports/helpsteer2_comparison.json"
BOOTSTRAP_REPLICATES = 5000
BOOTSTRAP_SEED = 20261116
METRICS = ("count", "mae", "rmse", "spearman", "pearson", "within_one", "mode_accuracy",
           "one_hot_brier", "nll", "ece_15", "ordinal_rps", "mean_prediction", "mean_target", "per_rating")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_rows(predictions, frozen_rows):
    if len(predictions) != len(frozen_rows):
        raise ValueError("Prediction row count differs from frozen split")
    for prediction, source in zip(predictions, frozen_rows):
        for key in ("id", "source_id", "prompt_group_id", "target_score", "split"):
            if prediction[key] != source[key]:
                raise ValueError(f"Unpaired {key}: {source['id']}")


def paired_group_bootstrap(first, second, seed):
    """Second-minus-first MAE, retaining every response of a sampled prompt group."""
    if not first or len(first) != len(second):
        raise ValueError("Expected nonempty paired predictions")
    grouped = defaultdict(list)
    for old, new in zip(first, second):
        for key in ("id", "prompt_group_id", "target_score"):
            if old[key] != new[key]:
                raise ValueError(f"Unpaired bootstrap input: {key}")
        difference = abs(new["expected_score"] - new["target_score"]) - abs(old["expected_score"] - old["target_score"])
        grouped[old["prompt_group_id"]].append(difference)
    groups = sorted(grouped)
    sums = np.asarray([sum(grouped[group]) for group in groups], dtype=np.float64)
    counts = np.asarray([len(grouped[group]) for group in groups], dtype=np.int64)
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, BOOTSTRAP_REPLICATES, 250):
        count = min(250, BOOTSTRAP_REPLICATES - start)
        selected = rng.integers(0, len(groups), size=(count, len(groups)))
        draws.extend((sums[selected].sum(axis=1) / counts[selected].sum(axis=1)).tolist())
    return {"mae_difference_second_minus_first": float(sums.sum() / counts.sum()),
            "bootstrap_95_percent": np.quantile(draws, [.025, .975]).tolist(),
            "bootstrap_replicates": BOOTSTRAP_REPLICATES, "seed": seed,
            "resampling_unit": "prompt group; all retained responses kept together; row-weighted MAE",
            "prompt_groups": len(groups), "rows": int(counts.sum()),
            "negative_means_second_model_has_lower_error": True}


def check_report(mode, split, model_id, rows, manifest):
    path = ROOT / f"reports/helpsteer2_{mode}_{split}.json"
    report = read_json(path)
    if report["model_identity"] != model_id or report["data_manifest_sha256"] != sha256_file(MANIFEST) or report["data_sha256"] != manifest["data_sha256"]:
        raise ValueError(f"Stored model/data identity changed: {mode}/{split}")
    prediction_path = ROOT / report["predictions_path"]
    meta = read_json(prediction_path.with_suffix(".meta.json"))
    if meta["model"] != model_id or meta["manifest_sha256"] != sha256_file(MANIFEST) or meta["data_sha256"] != manifest["data_sha256"] or meta["split"] != split:
        raise ValueError("Prediction cache identity does not match report")
    predictions = read_jsonl(prediction_path)
    check_rows(predictions, rows)
    recomputed = score_rows(predictions)
    for key in ("mae", "rmse", "within_one", "mode_accuracy", "one_hot_brier", "nll", "ece_15", "ordinal_rps"):
        if not math.isclose(recomputed[key], report["metrics"][key], abs_tol=1e-12):
            raise ValueError(f"Stored metric is not reproducible: {key}")
    return predictions, {key: recomputed[key] for key in METRICS}, {
        "report_path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "report_sha256": sha256_file(path),
        "predictions_path": report["predictions_path"],
        "predictions_sha256": sha256_file(prediction_path)}


def main():
    train, manifest = read_frozen("train")
    identities = {mode: model_identity(mode)[1] for mode in ("base", "sft")}
    training = read_json(ROOT / "reports/helpsteer2_sft_training.json")
    if training["source_model"] != identities["base"] or training["manifest_sha256"] != sha256_file(MANIFEST):
        raise ValueError("SFT did not start from the frozen original Laya/data")
    selected = min(training["history"], key=lambda row: row["validation_mae"])
    if selected["epoch"] != training["selected_epoch"] or training["serialization_dtype"] != "float32":
        raise ValueError("Checkpoint selection/serialization differs from protocol")
    result = {"dataset": "NVIDIA HelpSteer2 main helpfulness complete-context subset",
              "source_revision": manifest["source_revision"],
              "data_sha256": manifest["data_sha256"], "manifest_sha256": sha256_file(MANIFEST),
              "models": identities, "selected_epoch": training["selected_epoch"],
              "primary_endpoint": "test expected-score MAE; SFT minus original Laya",
              "splits": {}, "single_seed": training["seed"]}
    median = float(np.median([row["target_score"] for row in train]))
    for split, seed_offset in (("validation", 0), ("test", 10)):
        rows, checked_manifest = read_frozen(split)
        if checked_manifest != manifest:
            raise ValueError("Frozen data changed during comparison")
        modes = {}
        metrics = {}
        paths = {}
        for mode in ("base", "sft"):
            modes[mode], metrics[mode], paths[mode] = check_report(mode, split, identities[mode], rows, manifest)
        median_predictions = [{**row, "expected_score": median} for row in modes["sft"]]
        original_mae = metrics["base"]["mae"]
        improved_mae = metrics["sft"]["mae"]
        result["splits"][split] = {
            "count": len(rows), "prompt_groups": len({row["prompt_group_id"] for row in rows}),
            "models": metrics, "artifacts": paths, "constant_baselines": constant_baselines(train, rows),
            "sft_minus_base": paired_group_bootstrap(modes["base"], modes["sft"], BOOTSTRAP_SEED + seed_offset),
            "sft_minus_training_median": paired_group_bootstrap(median_predictions, modes["sft"], BOOTSTRAP_SEED + seed_offset + 1),
            "relative_mae_reduction_from_base": (original_mae - improved_mae) / original_mae if original_mae else None,
        }
        if split == "validation":
            selected_path = ROOT / f"artifacts/helpsteer2/sft/epoch_{training['selected_epoch']}_validation_predictions.jsonl"
            if sha256_file(selected_path) != selected["validation_predictions_sha256"]:
                raise ValueError("Selection-time validation predictions changed")
            live = read_jsonl(selected_path)
            check_rows(live, rows)
            live_metrics = score_rows(live)
            if not math.isclose(live_metrics["mae"], selected["validation_mae"], abs_tol=1e-12):
                raise ValueError("Recorded validation model-selection MAE is not reproducible")
            result["selection_live_vs_reloaded_validation"] = {
                "live_mae": live_metrics["mae"], "reloaded_mae": improved_mae,
                "max_expected_score_difference": max(abs(a["expected_score"] - b["expected_score"])
                                                      for a, b in zip(live, modes["sft"])),
                "mode_label_changes": int(sum(np.argmax(a["probabilities"]) != np.argmax(b["probabilities"])
                                               for a, b in zip(live, modes["sft"]))),
                "serialization_dtype": training["serialization_dtype"],
            }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"test": result["splits"]["test"],
                      "selection_live_vs_reloaded_validation": result["selection_live_vs_reloaded_validation"]},
                     ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
