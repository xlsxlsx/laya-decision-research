"""Compare frozen RPS and CE helpfulness models on a new confirmation split."""

from __future__ import annotations

import json
import math

import numpy as np

from compare_helpsteer2 import METRICS, check_rows, paired_group_bootstrap
from evaluate_helpsteer2 import (ROOT, constant_baselines, read_frozen, read_jsonl,
                                 score_rows, sha256_file)
from evaluate_helpsteer2_ordinal import (MODEL_PLAN, MODES, OUT, RPS_SUMMARY,
                                         SPLITS, STUDY_MANIFEST, read_json,
                                         require_completed_models, write_json)
from prepare_helpsteer2_ordinal import read_study_split

OUTPUT = ROOT / "reports/helpsteer2_ordinal_comparison.json"
BOOTSTRAP_SEED = 20261117


def read_checked_report(mode, split, rows, study, plan):
    path = ROOT / f"reports/helpsteer2_ordinal_{mode}_{split}.json"
    report = read_json(path)
    expected = {"model": mode, "study_split": split,
                "model_identity": plan["models"][mode],
                "study_manifest_sha256": sha256_file(STUDY_MANIFEST),
                "model_plan_sha256": sha256_file(MODEL_PLAN),
                "data_sha256": study["files"][split]["sha256"]}
    if any(report.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Report differs from frozen study: {mode}/{split}")
    pred_path = ROOT / report["predictions_path"]
    if sha256_file(pred_path) != report["predictions_sha256"]:
        raise ValueError("Stored ordinal predictions changed")
    meta = read_json(pred_path.with_suffix(".meta.json"))
    for key in ("study_split", "study_manifest_sha256", "model_plan_sha256", "data_sha256"):
        if meta[key] != expected[key]:
            raise ValueError(f"Prediction identity differs: {key}")
    if meta["model"] != plan["models"][mode]:
        raise ValueError("Prediction model differs from locked model")
    predictions = read_jsonl(pred_path)
    check_rows(predictions, rows)
    metrics = score_rows(predictions)
    for key in ("mae", "rmse", "within_one", "mode_accuracy", "one_hot_brier", "nll", "ece_15", "ordinal_rps"):
        if not math.isclose(metrics[key], report["metrics"][key], abs_tol=1e-12):
            raise ValueError(f"Report metric is not reproducible: {key}")
    return predictions, {key: metrics[key] for key in METRICS}, {
        "report_path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "report_sha256": sha256_file(path), "predictions_path": report["predictions_path"],
        "predictions_sha256": report["predictions_sha256"]}


def primary_rule(comparison):
    """Predeclared improvement rule applies only to RPS-minus-CE confirmation MAE."""
    difference = comparison["mae_difference_second_minus_first"]
    low, high = comparison["bootstrap_95_percent"]
    return {"point_estimate_lower": difference < 0,
            "interval_entirely_below_zero": high < 0,
            "criterion_met": difference < 0 and high < 0,
            "rule": "confirmation RPS MAE below CE and its paired 95% interval entirely below zero"}


def main():
    plan = require_completed_models()
    train, _ = read_frozen("train")
    median = float(np.median([row["target_score"] for row in train]))
    result = {"study": "HelpSteer2 ordinal RPS versus CE same-budget pilot",
              "study_manifest_sha256": sha256_file(STUDY_MANIFEST),
              "model_plan_sha256": sha256_file(MODEL_PLAN), "models": plan["models"],
              "primary_endpoint": "fresh confirmation RPS-minus-CE expected-score MAE",
              "confirmation_limitation": "new unpredicted groups from the official train source; not an external-source test",
              "challenge_limitation": "498 official-validation-source rows already viewed in the earlier pilot; secondary only",
              "single_seed": 20261116, "splits": {}}
    for index, split in enumerate(SPLITS):
        rows, study = read_study_split(split)
        predictions, metrics, artifacts = {}, {}, {}
        for mode in MODES:
            predictions[mode], metrics[mode], artifacts[mode] = read_checked_report(
                mode, split, rows, study, plan)
        median_rows = [{**row, "expected_score": median} for row in predictions["rps"]]
        comparisons = {
            "rps_minus_ce": paired_group_bootstrap(predictions["ce"], predictions["rps"], BOOTSTRAP_SEED + index * 10),
            "rps_minus_base": paired_group_bootstrap(predictions["base"], predictions["rps"], BOOTSTRAP_SEED + index * 10 + 1),
            "rps_minus_training_median": paired_group_bootstrap(median_rows, predictions["rps"], BOOTSTRAP_SEED + index * 10 + 2),
        }
        result["splits"][split] = {
            "count": len(rows), "prompt_groups": len({row["prompt_group_id"] for row in rows}),
            "models": metrics, "constant_baselines": constant_baselines(train, rows),
            "comparisons": comparisons, "artifacts": artifacts,
        }
        if split == "confirmation":
            result["primary_confirmation_result"] = {
                **comparisons["rps_minus_ce"], **primary_rule(comparisons["rps_minus_ce"])}
        if split == "validation":
            training = read_json(RPS_SUMMARY)
            epoch = training["selected_epoch"]
            path = ROOT / f"artifacts/helpsteer2/ordinal_rps/epoch_{epoch}_validation_predictions.jsonl"
            recorded = next(entry for entry in training["history"] if entry["epoch"] == epoch)
            if sha256_file(path) != recorded["validation_predictions_sha256"]:
                raise ValueError("RPS selection-time validation predictions changed")
            live = read_jsonl(path)
            check_rows(live, rows)
            live_metrics = score_rows(live)
            if not math.isclose(live_metrics["mae"], recorded["validation_mae"], abs_tol=1e-12):
                raise ValueError("RPS live selection MAE is not reproducible")
            result["selection_live_vs_reloaded_validation"] = {
                "live_mae": live_metrics["mae"], "reloaded_mae": metrics["rps"]["mae"],
                "max_expected_score_difference": max(abs(a["expected_score"]-b["expected_score"])
                                                      for a, b in zip(live, predictions["rps"])),
                "mode_label_changes": sum(int(np.argmax(a["probabilities"]) != np.argmax(b["probabilities"]))
                                          for a, b in zip(live, predictions["rps"])),
                "serialization_dtype": training["serialization_dtype"]}
    write_json(OUTPUT, result)
    print(json.dumps({"primary_confirmation_result": result["primary_confirmation_result"],
                      "summary": {split: {mode: result["splits"][split]["models"][mode]["mae"]
                                          for mode in MODES} for split in SPLITS},
                      "selection_live_vs_reloaded_validation": result["selection_live_vs_reloaded_validation"]},
                     indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
