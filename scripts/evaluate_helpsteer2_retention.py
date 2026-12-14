"""Secondary teacher-benchmark retention after native helpfulness SCORE training."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from datasets import Dataset, config as datasets_config
from laya import load

from evaluate_helpsteer2_ordinal import (MODEL_PLAN, require_completed_models,
                                         study_model_identity)
from evaluate_typed_decisions import (DATASET_ID, DATASET_REVISION, MODEL_ID,
                                      MODEL_REVISION, ROOT, score)
from retrieve_banking77_candidates import sha256_file

PROTOCOL = ROOT / "docs/helpsteer2_retention_protocol.md"
BASE_REPORT = ROOT / "reports/base_laya_typed_decisions.json"
BASE_PREDICTIONS = ROOT / "artifacts/base_laya_typed_decisions_predictions.jsonl"
ARTIFACTS = ROOT / "artifacts/helpsteer2/retention"
OUTPUT = ROOT / "reports/helpsteer2_retention.json"
EXPECTED_DATA_SHA = "12f5aa20c4966473a579ef143619272c6cd86bbefaf334c072921dbc34e2151d"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def freeze_json(path: Path, value) -> None:
    if path.exists() and read_json(path) != value:
        raise ValueError(f"Frozen retention identity changed: {path}")
    write_json(path, value)


def assert_metrics_equal(actual, expected, path="metrics") -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError(f"Metric fields differ: {path}")
        for key, value in expected.items():
            assert_metrics_equal(actual[key], value, f"{path}.{key}")
    elif isinstance(expected, (int, float)):
        if not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"Historical baseline metric does not reproduce: {path}")
    elif actual != expected:
        raise ValueError(f"Historical baseline metric differs: {path}")


def default_source_arrow() -> Path:
    # Read the exact pinned Arrow file directly. load_dataset would attempt a
    # writable cache lock even in offline mode in the current Windows sandbox.
    return (Path(datasets_config.HF_DATASETS_CACHE) / "LocalLLaMA___typed-decisions" /
            "all" / "0.0.0" / DATASET_REVISION / "typed-decisions-test.arrow")


def parsed_source_case(row: dict) -> dict:
    return {"id": row["id"], "workflow": row["workflow"],
            "state": json.loads(row["state"]),
            "questions": json.loads(row["questions"]),
            "gold": json.loads(row["gold"])}


def load_verified_source(source_arrow: Path) -> tuple[list[dict], list[dict], dict]:
    if not source_arrow.is_file():
        raise FileNotFoundError(f"Pinned source Arrow is unavailable; provide --source-arrow: {source_arrow}")
    source_rows = [dict(row) for row in Dataset.from_file(str(source_arrow))]
    source_bytes = "\n".join(json.dumps(row, sort_keys=True, ensure_ascii=False)
                             for row in source_rows).encode("utf-8")
    source_sha = hashlib.sha256(source_bytes).hexdigest()
    if len(source_rows) != 400 or len({row["id"] for row in source_rows}) != 400 or \
            source_sha != EXPECTED_DATA_SHA:
        raise ValueError("Source cache is not the exact frozen 400-case benchmark")
    baseline_report = read_json(BASE_REPORT)
    required = {"benchmark": DATASET_ID, "dataset_revision": DATASET_REVISION,
                "dataset_config": "all", "dataset_split": "test",
                "dataset_sha256": EXPECTED_DATA_SHA, "model": MODEL_ID,
                "model_revision": MODEL_REVISION, "cases": 400}
    for key, value in required.items():
        if baseline_report.get(key) != value:
            raise ValueError(f"Historical baseline provenance changed: {key}")
    if baseline_report["predictions_path"] != str(BASE_PREDICTIONS.relative_to(ROOT)).replace("\\", "/"):
        raise ValueError("Historical baseline points to another prediction artifact")
    cases = [parsed_source_case(row) for row in source_rows]
    baseline = read_jsonl(BASE_PREDICTIONS)
    if len(baseline) != 400:
        raise ValueError("Historical baseline prediction count changed")
    for case, old in zip(cases, baseline):
        for key in ("id", "workflow", "state", "questions", "gold"):
            if case[key] != old[key]:
                raise ValueError(f"Historical baseline and pinned source differ: {key}/{case['id']}")
        if set(old["pred"]) != set(case["questions"]):
            raise ValueError("Historical baseline has incomplete decision answers")
    metrics = score(baseline)
    assert_metrics_equal(metrics, baseline_report["metrics"])
    counts = {kind: sum(q["type"] == kind for case in cases for q in case["questions"].values())
              for kind in ("choice", "score", "noul")}
    if counts != {"choice": 600, "score": 800, "noul": 600}:
        raise ValueError("Unexpected native task inventory")
    source_identity = {
        "dataset": DATASET_ID, "dataset_revision": DATASET_REVISION,
        "dataset_config": "all", "dataset_split": "test", "cases": 400,
        "decisions": 2000, "by_type_counts": counts,
        "dataset_sha256": source_sha, "source_arrow_sha256": sha256_file(source_arrow),
        "source_arrow_path": str(source_arrow),
        "historical_base_report_sha256": sha256_file(BASE_REPORT),
        "historical_base_predictions_sha256": sha256_file(BASE_PREDICTIONS),
        "historical_base_model": {"model": MODEL_ID, "model_revision": MODEL_REVISION},
        "source_and_baseline_case_pairing_verified": True,
        "historical_base_metrics_recomputed": True,
    }
    return cases, baseline, source_identity


def checked_prediction_prefix(path: Path, cases: list[dict], identity: dict) -> list[dict]:
    meta_path = path.with_suffix(".meta.json")
    if meta_path.exists():
        if read_json(meta_path) != identity:
            raise ValueError("Retention prediction cache identity changed")
    elif path.exists():
        raise ValueError("Retention predictions lack identity metadata")
    else:
        write_json(meta_path, identity)
    rows = read_jsonl(path) if path.exists() else []
    if len(rows) > len(cases):
        raise ValueError("Too many cached retention predictions")
    for saved, source in zip(rows, cases):
        for key in ("id", "workflow", "state", "questions", "gold"):
            if saved[key] != source[key]:
                raise ValueError(f"Retention prefix does not match pinned source: {key}")
        if saved["model_sha256"] != identity["model"]["model_sha256"] or \
                saved["dataset_sha256"] != identity["dataset_sha256"] or \
                set(saved["pred"]) != set(source["questions"]):
            raise ValueError("Retention prefix model/data/answer identity changed")
    return rows


def predict(mode: str, cases: list[dict], source_identity: dict, plan: dict) -> tuple[list[dict], dict]:
    model_path, model_id = study_model_identity(mode)
    if model_id != plan["models"][mode]:
        raise ValueError("Retention checkpoint differs from the completed main study plan")
    identity = {"model": model_id, "dataset_sha256": source_identity["dataset_sha256"],
                "source_arrow_sha256": source_identity["source_arrow_sha256"],
                "historical_base_predictions_sha256": source_identity["historical_base_predictions_sha256"],
                "retention_protocol_sha256": sha256_file(PROTOCOL),
                "ordinal_model_plan_sha256": sha256_file(MODEL_PLAN),
                "role": "secondary previously viewed synthetic teacher-benchmark retention"}
    path = ARTIFACTS / f"{mode}.jsonl"
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    rows = checked_prediction_prefix(path, cases, identity)
    if len(rows) < len(cases):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for unfinished retention predictions")
        agent = load(model_path, device="cuda")
        if agent.device.type != "cuda":
            raise RuntimeError("Retention checkpoint did not load on CUDA")
        agent.model.eval()
        with torch.inference_mode(), path.open("a", encoding="utf-8", newline="\n") as stream:
            for index in range(len(rows), len(cases)):
                case = cases[index]
                torch.cuda.synchronize()
                started = time.perf_counter()
                answers = agent.predict(case["state"], case["questions"])["answers"]
                torch.cuda.synchronize()
                elapsed = 1000 * (time.perf_counter() - started)
                if agent.device.type != "cuda" or set(answers) != set(case["questions"]):
                    raise RuntimeError("Unexpected device fallback or missing native decision")
                result = {**case, "pred": answers, "latency_ms": elapsed,
                          "model_sha256": model_id["model_sha256"],
                          "dataset_sha256": source_identity["dataset_sha256"]}
                rows.append(result)
                stream.write(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
                if (index + 1) % 50 == 0 or index + 1 == len(cases):
                    stream.flush()
                    print(f"Retention {mode}: {index + 1}/{len(cases)} cases", flush=True)
        del agent
        torch.cuda.empty_cache()
    artifact = {"path": str(path.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(path), "model_identity": model_id,
                "metadata_sha256": sha256_file(path.with_suffix(".meta.json"))}
    return rows, artifact


def native_task_metrics(cases: list[dict], legacy: dict) -> dict:
    result = {kind: dict(values) for kind, values in legacy["by_type"].items()}
    absolute_errors = [abs(case["pred"][qid]["score"] - case["gold"][qid]["score"])
                       for case in cases for qid, q in case["questions"].items()
                       if q["type"] == "score"]
    result["score"]["expected_score_mae_vs_teacher_expectation"] = statistics.mean(absolute_errors)
    result["score"]["expected_score_within_one_vs_teacher_expectation"] = (
        sum(error <= 1 for error in absolute_errors) / len(absolute_errors))
    return result


def comparison(first: dict, second: dict) -> dict:
    return {
        "overall_teacher_agreement_delta": second["metrics"]["accuracy"] - first["metrics"]["accuracy"],
        "score_expected_mae_delta": second["metrics"]["score_mae"] - first["metrics"]["score_mae"],
        "teacher_agreement_delta_by_type": {
            kind: second["native_tasks"][kind]["accuracy"] - first["native_tasks"][kind]["accuracy"]
            for kind in ("choice", "score", "noul")},
        "interpretation": "descriptive on an already viewed synthetic teacher benchmark; positive agreement delta and negative score-MAE delta are favorable",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true",
                        help="Read-only source/cache verification; no completed RPS model or GPU needed")
    parser.add_argument("--source-arrow", type=Path, default=None)
    args = parser.parse_args()
    cases, baseline, source_identity = load_verified_source(args.source_arrow or default_source_arrow())
    if args.audit_only:
        baseline_metrics = score(baseline)
        print(json.dumps({"source": source_identity,
                          "baseline_overall_teacher_agreement": baseline_metrics["accuracy"],
                          "baseline_score_expected_mae": baseline_metrics["score_mae"],
                          "baseline_by_type": baseline_metrics["by_type"]},
                         ensure_ascii=False, indent=2, allow_nan=False), flush=True)
        return
    plan = require_completed_models()
    base_id = plan["models"]["base"]
    if base_id["model"] != MODEL_ID or base_id["model_revision"] != MODEL_REVISION:
        raise ValueError("Main study's base model differs from the historical baseline revision")
    fixed_identity = {"source": source_identity, "models": plan["models"],
                      "retention_protocol_sha256": sha256_file(PROTOCOL),
                      "ordinal_model_plan_sha256": sha256_file(MODEL_PLAN)}
    freeze_json(ARTIFACTS / "study_identity.json", fixed_identity)
    base_metrics = score(baseline)
    models = {"base": {"model_identity": base_id, "metrics": base_metrics,
                        "native_tasks": native_task_metrics(baseline, base_metrics),
                        "prediction_origin": "verified historical original-Laya cache",
                        "predictions_path": str(BASE_PREDICTIONS.relative_to(ROOT)).replace("\\", "/"),
                        "predictions_sha256": sha256_file(BASE_PREDICTIONS)}}
    for mode in ("ce", "rps"):
        predictions, artifact = predict(mode, cases, source_identity, plan)
        metrics = score(predictions)
        models[mode] = {"model_identity": plan["models"][mode], "metrics": metrics,
                        "native_tasks": native_task_metrics(predictions, metrics),
                        "prediction_origin": "new fixed-checkpoint inference, original benchmark API flow",
                        "predictions_path": artifact["path"], "predictions_sha256": artifact["sha256"],
                        "metadata_sha256": artifact["metadata_sha256"]}
    report = {
        "diagnostic": "native task retention after human helpfulness scoring training",
        "role": "secondary descriptive diagnostic; not the ordinal main endpoint",
        "source": source_identity, "protocol_sha256": fixed_identity["retention_protocol_sha256"],
        "ordinal_model_plan_sha256": fixed_identity["ordinal_model_plan_sha256"],
        "models": models,
        "comparisons": {"ce_minus_base": comparison(models["base"], models["ce"]),
                        "rps_minus_base": comparison(models["base"], models["rps"]),
                        "rps_minus_ce": comparison(models["ce"], models["rps"])},
        "interpretation": "Labels measure synthetic teacher agreement, not independently adjudicated real-world correctness. The benchmark was previously viewed and is not a new independent test. Do not merge its score MAE with human HelpSteer2 MAE.",
        "model_selection_or_training_uses_this_diagnostic": False,
        "latency_interpretation": "Historical and new-case latencies are not a controlled efficiency comparison",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(OUTPUT, report)
    print(json.dumps({"models": {mode: {"overall_teacher_agreement": result["metrics"]["accuracy"],
                                         "score_mae": result["metrics"]["score_mae"],
                                         "agreement_by_type": {kind: result["native_tasks"][kind]["accuracy"]
                                                               for kind in ("choice", "score", "noul")}}
                                  for mode, result in models.items()},
                      "comparisons": report["comparisons"], "report": str(OUTPUT)},
                     ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
