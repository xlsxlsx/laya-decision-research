"""Evaluate the unmodified English Laya on frozen BANKING77 candidate routing."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import laya
import torch
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from laya_research.core import read_jsonl  # noqa: E402

DATA = ROOT / "data" / "processed" / "banking77_candidate8.jsonl"
MANIFEST = ROOT / "reports" / "banking77_candidate8_manifest.json"
PREDICTIONS = ROOT / "artifacts" / "banking77" / "base_test_predictions.jsonl"
REPORT = ROOT / "reports" / "banking77_base_candidate8.json"
MODEL_ID = "convaiinnovations/laya"
MODEL_REVISION = "55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851"


def percentile(values: list[float], p: float) -> float:
    values = sorted(values)
    index = (len(values) - 1) * p
    lo = int(index)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def score(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("No predictions")
    correct = [int(row["prediction_intent"] == row["gold_intent"]) for row in rows]
    labels = sorted({row["gold_intent"] for row in rows})
    if len(labels) != 77:
        raise ValueError("Expected all 77 gold intents")
    f1 = {}
    recall = {}
    for label in labels:
        tp = sum(row["gold_intent"] == label and row["prediction_intent"] == label for row in rows)
        fp = sum(row["gold_intent"] != label and row["prediction_intent"] == label for row in rows)
        fn = sum(row["gold_intent"] == label and row["prediction_intent"] != label for row in rows)
        f1[label] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        recall[label] = tp / (tp + fn) if (tp + fn) else 0.0
    nll = []
    brier = []
    confidence = []
    for row in rows:
        p = row["probabilities"]
        if len(p) != 8 or not math.isclose(sum(p), 1.0, abs_tol=1e-5):
            raise ValueError(f"Invalid probabilities: {row['id']}")
        truth = row["candidate_intents"].index(row["gold_intent"])
        nll.append(-math.log(max(p[truth], 1e-12)))
        brier.append(sum((v - int(i == truth)) ** 2 for i, v in enumerate(p)))
        confidence.append(max(p))
    bins = [[] for _ in range(15)]
    for c, hit in zip(confidence, correct):
        bins[min(int(c * 15), 14)].append((c, hit))
    ece = sum(len(bucket) / len(rows) * abs(statistics.mean(x for x, _ in bucket) -
                                            statistics.mean(y for _, y in bucket))
              for bucket in bins if bucket)
    latency = [row["latency_ms"] for row in rows]
    per_label = Counter(row["gold_intent"] for row in rows)
    confusions = Counter((row["gold_intent"], row["prediction_intent"])
                         for row in rows if row["gold_intent"] != row["prediction_intent"])
    unique_text = {}
    for row in rows:
        key = " ".join(row["state"].casefold().split())
        unique_text.setdefault(key, row)
    return {
        "count": len(rows), "unique_text_count": len(unique_text),
        "correct": sum(correct), "accuracy": statistics.mean(correct),
        "macro_f1_77": statistics.mean(f1.values()),
        "ece_15": ece, "nll": statistics.mean(nll),
        "brier_8way": statistics.mean(brier),
        "mean_confidence": statistics.mean(confidence),
        "latency_ms": {"mean": statistics.mean(latency), "p50": percentile(latency, 0.5),
                       "p95": percentile(latency, 0.95)},
        "unique_text_accuracy": statistics.mean(
            row["prediction_intent"] == row["gold_intent"] for row in unique_text.values()),
        "gold_label_counts": dict(sorted(per_label.items())),
        "per_intent_recall": recall,
        "per_intent_f1": f1,
        "top_confusions": [{"gold": a, "predicted": b, "count": count}
                           for (a, b), count in confusions.most_common(20)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rotate", type=int, choices=(0, 4), default=0,
                        help="cyclically move each eight-option list by four positions")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this baseline")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest["model_revision_for_baseline"] != MODEL_REVISION:
        raise ValueError("Frozen manifest model revision changed")
    data_sha = hashlib.sha256(DATA.read_bytes()).hexdigest()
    rows = [row for row in read_jsonl(DATA) if row["split"] == "test"]
    if len(rows) != 3080:
        raise ValueError("Expected 3080 official test rows")
    if any(list(row["criteria"]).index(row["gold"]) !=
           row["candidate_intents"].index(row["gold_intent"]) for row in rows):
        raise ValueError("Candidate order does not match criteria order")
    model_dir = snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True,
                                  allow_patterns=["rl_agent_config.json", "model.safetensors",
                                                  "tokenizer/*", "encoder/*"])
    agent = laya.load(model_dir, device="cuda")
    if agent.device.type != "cuda":
        raise RuntimeError("Laya did not select CUDA")
    torch.cuda.reset_peak_memory_stats()
    predictions = []
    predictions_path = (PREDICTIONS if args.rotate == 0 else
                        PREDICTIONS.with_name("base_test_predictions_rotate4.jsonl"))
    report_path = (REPORT if args.rotate == 0 else
                   REPORT.with_name("banking77_base_candidate8_rotate4.json"))
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    with predictions_path.open("w", encoding="utf-8", newline="\n") as stream:
        for index, row in enumerate(rows, 1):
            if args.rotate:
                original = list(row["criteria"].items())
                rotated = original[-args.rotate:] + original[:-args.rotate]
                row = dict(row)
                row["criteria"] = dict(rotated)
                row["candidate_intents"] = (row["candidate_intents"][-args.rotate:] +
                                            row["candidate_intents"][:-args.rotate])
            question = {"intent": {"type": "choice", "instructions": row["instructions"],
                                   "criteria": row["criteria"]}}
            torch.cuda.synchronize()
            start = time.perf_counter()
            answer = agent.predict(row["state"], question)["answers"]["intent"]
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            keys = list(row["criteria"])
            probs = [float(answer["probabilities"][key]) for key in keys]
            total = sum(probs)
            probs = [p / total for p in probs]
            choice = keys[max(range(len(keys)), key=probs.__getitem__)]
            predicted_intent = row["candidate_intents"][keys.index(choice)]
            result = {
                "id": row["id"], "source_id": row["source_id"],
                "state": row["state"], "gold_intent": row["gold_intent"],
                "candidate_intents": row["candidate_intents"],
                "prediction_intent": predicted_intent, "probabilities": probs,
                "latency_ms": elapsed,
            }
            predictions.append(result)
            stream.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
            if index % 100 == 0 or index == len(rows):
                stream.flush()
                print(f"predicted {index}/{len(rows)}", flush=True)
    metrics = score(predictions)
    report = {
        "benchmark": "BANKING77 eight-candidate oracle routing",
        "source_commit": manifest["source_commit"],
        "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "derived_data_sha256": data_sha,
        "model": MODEL_ID, "model_revision": MODEL_REVISION,
        "model_variant": "original English checkpoint; no domain fine-tuning",
        "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda, "laya": version("laya"),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "test_split": "official test, 3080 rows; one internal duplicate retained",
        "option_rotation": args.rotate,
        "chance_accuracy": 1 / 8,
        "limitation": "Gold intent is guaranteed among eight candidates; this is not full 77-way accuracy.",
        "metrics": metrics,
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "predictions_path": str(predictions_path.relative_to(ROOT)).replace("\\", "/"),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"accuracy": metrics["accuracy"], "macro_f1_77": metrics["macro_f1_77"],
                      "ece_15": metrics["ece_15"], "report": str(report_path)}, indent=2))


if __name__ == "__main__":
    main()
