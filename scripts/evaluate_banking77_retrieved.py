"""Evaluate BANKING77 end-to-end routing with frozen, non-oracle Top-8 candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from laya import load

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_banking77_base import MODEL_ID, MODEL_REVISION, ROOT, percentile  # noqa: E402
from train_banking77 import CHECKPOINT, SUMMARY  # noqa: E402

DATA = ROOT / "data" / "processed" / "banking77_retrieved8_test.jsonl"
MANIFEST = ROOT / "reports" / "banking77_retrieved8_test_manifest.json"
SELECTION = ROOT / "reports" / "banking77_retriever_selection.json"
CATEGORIES = ROOT / "data" / "source" / "banking77-upstream" / "banking_data" / "categories.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def score(rows: list[dict], categories: list[str], expected_count: int = 3080) -> dict:
    if len(rows) != expected_count:
        raise ValueError(f"Expected {expected_count} cases")
    hits = [row["retrieval_hit"] for row in rows]
    correct = [row["prediction_intent"] == row["gold_intent"] for row in rows]
    if any(is_correct and not hit for is_correct, hit in zip(correct, hits)):
        raise ValueError("A retrieval miss cannot yield a correct prediction")
    hit_count = sum(hits)
    ece_bins = [[] for _ in range(15)]
    brier = []
    nll_on_hits = []
    confidence = []
    for row, is_correct in zip(rows, correct):
        p = row["probabilities"]
        if len(p) != 8 or any(not math.isfinite(value) or value < 0 for value in p) or \
                not math.isclose(sum(p), 1.0, abs_tol=1e-5):
            raise ValueError(f"Invalid probability vector for {row['id']}")
        top = max(p)
        confidence.append(top)
        ece_bins[min(int(top * 15), 14)].append((top, is_correct))
        p_by_intent = dict(zip(row["candidate_intents"], p))
        brier.append(sum((p_by_intent.get(label, 0.0) - int(label == row["gold_intent"])) ** 2
                         for label in categories))
        if row["retrieval_hit"]:
            nll_on_hits.append(-math.log(max(p_by_intent[row["gold_intent"]], 1e-12)))
    macro_f1 = []
    per_intent_recall = {}
    for label in categories:
        tp = sum(row["gold_intent"] == label and row["prediction_intent"] == label
                 for row in rows)
        fp = sum(row["gold_intent"] != label and row["prediction_intent"] == label
                 for row in rows)
        fn = sum(row["gold_intent"] == label and row["prediction_intent"] != label
                 for row in rows)
        macro_f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
        per_intent_recall[label] = tp / (tp + fn) if tp + fn else 0.0
    ece = sum(len(bucket) / len(rows) * abs(
        statistics.mean(value for value, _ in bucket) -
        statistics.mean(hit for _, hit in bucket)) for bucket in ece_bins if bucket)
    latency = [row["latency_ms"] for row in rows]
    confusions = Counter((row["gold_intent"], row["prediction_intent"])
                         for row in rows if row["gold_intent"] != row["prediction_intent"])
    return {
        "count": len(rows), "retrieval_hits": hit_count,
        "retrieval_recall_at_8": hit_count / len(rows),
        "retrieval_misses": len(rows) - hit_count,
        "correct": sum(correct), "end_to_end_accuracy": sum(correct) / len(rows),
        "conditional_correct_on_hits": sum(correct),
        "conditional_accuracy_on_hits": sum(correct) / hit_count,
        "macro_f1_77_end_to_end": statistics.mean(macro_f1),
        "ece_15_end_to_end": ece,
        "brier_77_end_to_end": statistics.mean(brier),
        "nll_on_retrieval_hits": statistics.mean(nll_on_hits),
        "nll_end_to_end": ("infinite because " + str(len(rows) - hit_count) +
                           " test gold labels are absent from the candidate set"),
        "mean_confidence": statistics.mean(confidence),
        "per_intent_recall": per_intent_recall,
        "top_confusions": [{"gold": a, "predicted": b, "count": count}
                           for (a, b), count in confusions.most_common(20)],
        "laya_latency_ms": {"mean": statistics.mean(latency),
                            "p50": percentile(latency, 0.5),
                            "p95": percentile(latency, 0.95)},
        "latency_scope": "Laya inference only; excludes CPU retriever fit and query time",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("base", "sft"), required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if sha256_file(DATA) != manifest["test_candidates_sha256"]:
        raise ValueError("Frozen retrieved candidates changed")
    if sha256_file(SELECTION) != manifest["selection_sha256"]:
        raise ValueError("Retriever selection changed")
    categories = json.loads(CATEGORIES.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line]
    if len(rows) != 3080 or any(len(row["criteria"]) != 8 or
                                list(row["criteria"]) != [f"i{categories.index(label):02d}"
                                                           for label in row["candidate_intents"]] or
                                row["retrieval_hit"] != (row["gold_intent"] in row["candidate_intents"])
                                for row in rows):
        raise ValueError("Invalid frozen candidate rows")
    if args.model == "base":
        model_dir = snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True,
                                      allow_patterns=["rl_agent_config.json", "model.safetensors",
                                                      "tokenizer/*", "encoder/*"])
        model_identity = {"model": MODEL_ID, "model_revision": MODEL_REVISION}
    else:
        summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
        model_sha = sha256_file(CHECKPOINT / "model.safetensors")
        if model_sha != summary["selected_model_sha256"]:
            raise ValueError("SFT checkpoint SHA-256 mismatch")
        model_dir = str(CHECKPOINT)
        model_identity = {"model": str(CHECKPOINT.relative_to(ROOT)).replace("\\", "/"),
                          "model_sha256": model_sha, "selected_epoch": summary["selected_epoch"]}
    agent = load(model_dir, device="cuda")
    if agent.device.type != "cuda":
        raise RuntimeError("Laya did not load on CUDA")
    torch.cuda.reset_peak_memory_stats()
    output = ROOT / "artifacts" / "banking77" / "retrieved8" / f"{args.model}_predictions.jsonl"
    report_path = ROOT / "reports" / f"banking77_retrieved8_{args.model}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    predictions = []
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        for index, row in enumerate(rows, 1):
            question = {"intent": {"type": "choice", "instructions": row["instructions"],
                                   "criteria": row["criteria"]}}
            torch.cuda.synchronize()
            started = time.perf_counter()
            answer = agent.predict(row["state"], question)["answers"]["intent"]
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - started) * 1000
            keys = list(row["criteria"])
            probs = [float(answer["probabilities"][key]) for key in keys]
            total = sum(probs)
            probs = [value / total for value in probs]
            choice = keys[max(range(len(keys)), key=probs.__getitem__)]
            result = {
                "id": row["id"], "source_id": row["source_id"],
                "state": row["state"], "gold_intent": row["gold_intent"],
                "retrieval_hit": row["retrieval_hit"],
                "candidate_intents": row["candidate_intents"],
                "prediction_intent": row["candidate_intents"][keys.index(choice)],
                "probabilities": probs, "latency_ms": elapsed,
            }
            predictions.append(result)
            stream.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
            if index % 100 == 0 or index == len(rows):
                stream.flush()
                print(f"{args.model}: predicted {index}/{len(rows)}", flush=True)
    metrics = score(predictions, categories)
    report = {
        "benchmark": "BANKING77 non-oracle train-only-retrieved Top-8 intent routing",
        "source_commit": manifest["source_commit"],
        "retriever_selection_sha256": manifest["selection_sha256"],
        "candidate_manifest_sha256": sha256_file(MANIFEST),
        "candidate_data_sha256": manifest["test_candidates_sha256"],
        "retriever": manifest["selected"], "model_identity": model_identity,
        "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "predictions_path": str(output.relative_to(ROOT)).replace("\\", "/"),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"model": args.model, "retrieval_recall_at_8": metrics["retrieval_recall_at_8"],
                      "conditional_accuracy_on_hits": metrics["conditional_accuracy_on_hits"],
                      "end_to_end_accuracy": metrics["end_to_end_accuracy"],
                      "report": str(report_path)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
