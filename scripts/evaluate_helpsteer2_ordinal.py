"""Evaluate a frozen ordinal-loss study with a new prompt-group confirmation set."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from laya import load

from compare_helpsteer2 import check_report as check_historical_report
from evaluate_helpsteer2 import (MANIFEST as ORIGINAL_MANIFEST, ROOT,
                                 constant_baselines, model_identity, predict_rows,
                                 read_frozen, read_jsonl, score_rows, sha256_file)
from prepare_helpsteer2_ordinal import MANIFEST as STUDY_MANIFEST
from prepare_helpsteer2_ordinal import read_study_split

RPS_SUMMARY = ROOT / "reports/helpsteer2_ordinal_training.json"
CE_SUMMARY = ROOT / "reports/helpsteer2_sft_training.json"
MODEL_PLAN = ROOT / "reports/helpsteer2_ordinal_model_plan.json"
OUT = ROOT / "artifacts/helpsteer2/ordinal_evaluation"
MODES = ("base", "ce", "rps")
SPLITS = ("validation", "confirmation", "challenge")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def study_model_identity(mode: str) -> tuple[str, dict]:
    if mode in ("base", "ce"):
        return model_identity("base" if mode == "base" else "sft")
    if mode != "rps":
        raise ValueError("Unknown study model")
    summary = read_json(RPS_SUMMARY)
    path = ROOT / summary["checkpoint"]
    model_sha = sha256_file(path / "model.safetensors")
    if model_sha != summary["selected_model_sha256"]:
        raise ValueError("Ordinal RPS checkpoint changed")
    return str(path), {"model": summary["checkpoint"], "model_sha256": model_sha,
                       "config_sha256": sha256_file(path / "rl_agent_config.json"),
                       "selected_epoch": summary["selected_epoch"]}


def require_completed_models() -> dict:
    """Freeze both model selections before opening new confirmation predictions."""
    _, study = read_study_split("validation")
    if not RPS_SUMMARY.exists():
        raise FileNotFoundError("Complete RPS training and validation selection before evaluation")
    ce, rps = read_json(CE_SUMMARY), read_json(RPS_SUMMARY)
    identities = {mode: study_model_identity(mode)[1] for mode in MODES}
    for mode, prefix in (("base", "base"), ("ce", "ce")):
        if identities[mode]["model_sha256"] != study["anchors"][f"{prefix}_model_sha256"] or \
                identities[mode]["config_sha256"] != study["anchors"][f"{prefix}_config_sha256"]:
            raise ValueError(f"Frozen pre-study model/config changed: {mode}")
    if ce["source_model"] != identities["base"] or rps["source_model"] != identities["base"]:
        raise ValueError("Both training runs must start from the same original Laya")
    if ce["manifest_sha256"] != sha256_file(ORIGINAL_MANIFEST) or \
            rps["manifest_sha256"] != sha256_file(ORIGINAL_MANIFEST) or \
            rps["study_manifest_sha256"] != sha256_file(STUDY_MANIFEST):
        raise ValueError("Training data or ordinal protocol changed")
    if rps["loss"] != "ordinal_rps_cdf_mse_4_cutpoints":
        raise ValueError("Unexpected ordinal loss")
    base_path, _ = study_model_identity("base")
    rps_path, _ = study_model_identity("rps")
    base_cfg = read_json(Path(base_path) / "rl_agent_config.json")
    rps_cfg = read_json(Path(rps_path) / "rl_agent_config.json")
    for key in ("temperature", "temperature_by_options", "max_len", "head_max_len", "amp_dtype"):
        if base_cfg.get(key) != rps_cfg.get(key):
            raise ValueError(f"RPS changed an inference setting outside the loss study: {key}")
    for key in ("seed", "epochs", "micro_batch", "gradient_accumulation",
                "optimizer_updates_per_epoch", "lr_encoder", "lr_head", "optimizer",
                "weight_decay", "scheduler", "training_cases", "validation_cases"):
        if ce[key] != rps[key]:
            raise ValueError(f"Unmatched CE/RPS training budget: {key}")
    for mode, summary in (("ce", ce), ("rps", rps)):
        selected = min(summary["history"], key=lambda row: row["validation_mae"])
        if selected["epoch"] != summary["selected_epoch"] or summary["serialization_dtype"] != "float32":
            raise ValueError(f"Unexpected validation selection or serialization: {mode}")
    plan = {"study_manifest_sha256": sha256_file(STUDY_MANIFEST),
            "original_manifest_sha256": sha256_file(ORIGINAL_MANIFEST),
            "models": identities,
            "ce_summary_sha256": sha256_file(CE_SUMMARY),
            "rps_summary_sha256": sha256_file(RPS_SUMMARY),
            "selection_rule": "each training run's minimum validation expected-score MAE",
            "primary_comparison": "confirmation RPS minus CE expected-score MAE",
            "confirmation_source": "previously unevaluated original calibration groups, from official train source"}
    if MODEL_PLAN.exists() and read_json(MODEL_PLAN) != plan:
        raise ValueError("Frozen study model plan changed")
    write_json(MODEL_PLAN, plan)
    return plan


def historical_predictions(mode: str, split: str, rows, original_manifest, model_id):
    if mode not in ("base", "ce") or split not in ("validation", "challenge"):
        return None
    old_mode = "base" if mode == "base" else "sft"
    old_split = "validation" if split == "validation" else "test"
    predictions, _, source = check_historical_report(old_mode, old_split, model_id, rows,
                                                    original_manifest)
    return predictions, source


def save_historical_copy(path: Path, predictions: list[dict], identity: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = path.with_suffix(".meta.json")
    if path.exists() or meta_path.exists():
        if not (path.exists() and meta_path.exists()) or read_json(meta_path) != identity or \
                read_jsonl(path) != predictions:
            raise ValueError("Historical prediction copy changed")
        return
    write_json(meta_path, identity)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in predictions:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def evaluate(mode: str, split: str, plan: dict, agent=None) -> tuple[dict, object]:
    rows, study = read_study_split(split)
    train, original_manifest = read_frozen("train")
    path, model_id = study_model_identity(mode)
    if model_id != plan["models"][mode]:
        raise ValueError("Model differs from frozen pre-confirmation plan")
    identity = {"model": model_id, "study_split": split,
                "study_manifest_sha256": sha256_file(STUDY_MANIFEST),
                "model_plan_sha256": sha256_file(MODEL_PLAN),
                "data_sha256": study["files"][split]["sha256"],
                "original_data_sha256": original_manifest["data_sha256"]}
    output = OUT / mode / f"{split}_predictions.jsonl"
    historical = historical_predictions(mode, split, rows, original_manifest, model_id)
    origin = None
    if historical is not None:
        predictions, origin = historical
        identity["historical_predictions_sha256"] = origin["predictions_sha256"]
        save_historical_copy(output, predictions, identity)
    else:
        if agent is None:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA required for new ordinal study predictions")
            agent = load(path, device="cuda")
            if agent.device.type != "cuda":
                raise RuntimeError("Study model did not load on CUDA")
        predictions = predict_rows(agent, rows, output, identity)
    report = {"study": "HelpSteer2 ordinal RPS versus CE", "model": mode,
              "study_split": split, "source_split": rows[0]["split"],
              "model_identity": model_id,
              "study_manifest_sha256": identity["study_manifest_sha256"],
              "model_plan_sha256": identity["model_plan_sha256"],
              "data_sha256": identity["data_sha256"],
              "metrics": score_rows(predictions), "constant_baselines": constant_baselines(train, rows),
              "predictions_path": str(output.relative_to(ROOT)).replace("\\", "/"),
              "predictions_sha256": sha256_file(output), "historical_prediction_origin": origin,
              "interpretation": ("fresh within-source confirmation; not external-source generalization"
                                 if split == "confirmation" else
                                 "previously viewed official-validation-source challenge; secondary"
                                 if split == "challenge" else "model-selection validation"),
              "timestamp_utc": datetime.now(timezone.utc).isoformat()}
    report_path = ROOT / f"reports/helpsteer2_ordinal_{mode}_{split}.json"
    write_json(report_path, report)
    print(json.dumps({"model": mode, "split": split, "mae": report["metrics"]["mae"],
                      "rmse": report["metrics"]["rmse"], "report": str(report_path)}), flush=True)
    return report, agent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODES, required=True)
    parser.add_argument("--split", choices=(*SPLITS, "both", "all"), default="all")
    args = parser.parse_args()
    plan = require_completed_models()
    splits = SPLITS if args.split == "all" else ("confirmation", "challenge") if args.split == "both" else (args.split,)
    agent = None
    try:
        for split in splits:
            _, agent = evaluate(args.model, split, plan, agent)
    finally:
        del agent
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
