"""Evaluate the unmodified English Laya checkpoint on typed-decisions test."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import datasets
import laya
import torch
from huggingface_hub import snapshot_download

DATASET_ID = "LocalLLaMA/typed-decisions"
DATASET_REVISION = "c76749ec58bd8c3d2ea706b31c333a9059c38f90"
MODEL_ID = "convaiinnovations/laya"
MODEL_REVISION = "55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851"
ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "artifacts" / "base_laya_typed_decisions_predictions.jsonl"
REPORT = ROOT / "reports" / "base_laya_typed_decisions.json"


def mean(values):
    return statistics.mean(values) if values else None


def percentile(values, fraction):
    sorted_values = sorted(values)
    position = (len(sorted_values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (position - lower)


def norm(values):
    total = sum(values)
    if total <= 0 or any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError(f"Invalid probability vector: {values}")
    return [v / total for v in values]


def score(predictions):
    rows = []
    for case in predictions:
        for qid, question in case["questions"].items():
            kind = question["type"]
            answer = case["pred"][qid]
            gold = case["gold"][qid]
            if kind == "noul":
                keys = ["false", "true"]
                p = [1 - answer["noul"], answer["noul"]]
                g = [gold["probabilities"][key] for key in keys]
                predicted = "true" if answer["noul"] >= 0.5 else "false"
            else:
                keys = list(question["criteria"]) if kind == "choice" else [
                    str(i) for i in range(len(question["criteria"]))
                ]
                p = [answer["probabilities"][key] for key in keys]
                g = [gold["probabilities"][key] for key in keys]
                predicted = keys[max(range(len(keys)), key=lambda i: p[i])]
            p, g = norm(p), norm(g)
            truth = str(gold["label"]).lower() if kind == "noul" else str(gold["label"])
            if truth not in keys:
                raise ValueError(f"Gold label {truth!r} absent from {case['id']}/{qid}")
            correct = int(predicted == truth)
            row = {
                "workflow": case["workflow"], "qid": qid, "type": kind,
                "correct": correct, "confidence": max(p),
                "soft_accuracy": sum(x * y for x, y in zip(p, g)),
                "soft_brier": sum((x - y) ** 2 for x, y in zip(p, g)),
                "total_variation": 0.5 * sum(abs(x - y) for x, y in zip(p, g)),
                "hard_brier": sum((x - int(key == truth)) ** 2 for key, x in zip(keys, p)),
                "nll": -math.log(max(p[keys.index(truth)], 1e-12)),
            }
            if kind == "score":
                row["score_absolute_error"] = abs(answer["score"] - gold["score"])
                row["score_within_one"] = int(row["score_absolute_error"] <= 1)
            rows.append(row)

    def summarize(group):
        return {"count": len(group), "accuracy": mean([r["correct"] for r in group]),
                "soft_accuracy": mean([r["soft_accuracy"] for r in group]),
                "soft_brier": mean([r["soft_brier"] for r in group]),
                "hard_brier": mean([r["hard_brier"] for r in group]),
                "nll": mean([r["nll"] for r in group]),
                "total_variation": mean([r["total_variation"] for r in group])}

    by_workflow = defaultdict(list)
    by_type = defaultdict(list)
    by_question = defaultdict(list)
    for row in rows:
        by_workflow[row["workflow"]].append(row)
        by_type[row["type"]].append(row)
        by_question[f"{row['workflow']}/{row['qid']}"].append(row)

    bins = [[] for _ in range(15)]
    for row in rows:
        bins[min(int(row["confidence"] * 15), 14)].append(row)
    ece = sum(len(bucket) / len(rows) * abs(
        mean([r["confidence"] for r in bucket]) - mean([r["correct"] for r in bucket])
    ) for bucket in bins if bucket)
    choice_noul = [r for r in rows if r["type"] in ("choice", "noul")]
    result = summarize(rows)
    result["ece_15"] = ece
    result["score_mae"] = mean([r["score_absolute_error"] for r in rows if r["type"] == "score"])
    result["score_within_one"] = mean([r["score_within_one"] for r in rows if r["type"] == "score"])
    result["choice_noul_only"] = summarize(choice_noul)
    result["by_workflow"] = {key: summarize(value) for key, value in sorted(by_workflow.items())}
    result["by_type"] = {key: summarize(value) for key, value in sorted(by_type.items())}
    result["by_question"] = {key: summarize(value) for key, value in sorted(by_question.items())}
    result["correct"] = sum(r["correct"] for r in rows)
    return result


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")
    dataset = datasets.load_dataset(
        DATASET_ID, "all", split="test", revision=DATASET_REVISION
    )
    if len(dataset) != 400:
        raise RuntimeError(f"Unexpected test size: {len(dataset)}")
    source_rows = [dict(row) for row in dataset]
    source_bytes = "\n".join(json.dumps(row, sort_keys=True, ensure_ascii=False)
                             for row in source_rows).encode("utf-8")
    checksum = hashlib.sha256(source_bytes).hexdigest()
    model_dir = snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=[
        "rl_agent_config.json", "model.safetensors", "tokenizer/*", "encoder/*",
    ])
    agent = laya.load(model_dir, device="cuda")
    if agent.device.type != "cuda":
        raise RuntimeError(f"Laya selected {agent.device} instead of CUDA")
    torch.cuda.reset_peak_memory_stats()
    predictions = []
    PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    with PREDICTIONS.open("w", encoding="utf-8", newline="\n") as output:
        for index, row in enumerate(source_rows, 1):
            state = json.loads(row["state"])
            questions = json.loads(row["questions"])
            gold = json.loads(row["gold"])
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = agent.predict(state, questions)
            torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - start) * 1000
            if set(result["answers"]) != set(questions):
                raise RuntimeError(f"Missing answer for {row['id']}")
            case = {"id": row["id"], "workflow": row["workflow"], "state": state,
                    "questions": questions, "gold": gold, "pred": result["answers"],
                    "latency_ms": latency_ms}
            predictions.append(case)
            output.write(json.dumps(case, ensure_ascii=False, sort_keys=True) + "\n")
            if index % 50 == 0:
                output.flush()
                print(f"Processed {index}/{len(source_rows)} cases", flush=True)

    summary = score(predictions)
    latencies = [case["latency_ms"] for case in predictions]
    output = {
        "benchmark": DATASET_ID, "dataset_revision": DATASET_REVISION,
        "dataset_config": "all", "dataset_split": "test", "dataset_sha256": checksum,
        "model": MODEL_ID, "model_revision": MODEL_REVISION,
        "model_variant": "base English repository root; no fine-tuning",
        "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda, "laya": version("laya"),
        "datasets": datasets.__version__, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "cases": len(predictions), "workflow_counts": dict(Counter(
            case["workflow"] for case in predictions)),
        "metrics": summary,
        "latency_ms_per_case": {"mean": mean(latencies), "p50": percentile(latencies, 0.5),
                                "p95": percentile(latencies, 0.95)},
        "sequential_decisions_per_second": 1000 * summary["count"] / sum(latencies),
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "predictions_path": str(PREDICTIONS.relative_to(ROOT)).replace("\\", "/"),
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"accuracy": summary["accuracy"], "correct": summary["correct"],
                      "count": summary["count"], "report": str(REPORT)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
