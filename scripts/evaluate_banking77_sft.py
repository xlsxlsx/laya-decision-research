"""Evaluate selected BANKING77 SFT checkpoint on the frozen official test."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from laya import load

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_banking77_base import DATA, MANIFEST, ROOT, score  # noqa: E402
from train_banking77 import CHECKPOINT, SUMMARY  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rotate", type=int, choices=(0, 4), default=0)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    checkpoint_meta = json.loads((CHECKPOINT / "checkpoint_meta.json").read_text(encoding="utf-8"))
    model_sha = sha256_file(CHECKPOINT / "model.safetensors")
    if model_sha != summary["selected_model_sha256"] or model_sha != checkpoint_meta["model_sha256"]:
        raise ValueError("Selected checkpoint SHA-256 mismatch")
    if sha256_file(DATA) != summary["data_sha256"]:
        raise ValueError("Frozen data SHA-256 mismatch")
    if sha256_file(MANIFEST) != summary["manifest_sha256"]:
        raise ValueError("Frozen manifest SHA-256 mismatch")
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line]
    rows = [row for row in rows if row["split"] == "test"]
    if len(rows) != 3080:
        raise ValueError("Expected 3080 official test decisions")
    agent = load(str(CHECKPOINT), device="cuda")
    if agent.device.type != "cuda":
        raise RuntimeError("SFT checkpoint did not load on CUDA")
    torch.cuda.reset_peak_memory_stats()
    suffix = "" if args.rotate == 0 else "_rotate4"
    predictions_path = ROOT / "artifacts" / "banking77" / "sft" / f"test_predictions{suffix}.jsonl"
    report_path = ROOT / "reports" / f"banking77_sft_candidate8_test{suffix}.json"
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions = []
    with predictions_path.open("w", encoding="utf-8", newline="\n") as stream:
        for index, row in enumerate(rows, 1):
            if args.rotate:
                items = list(row["criteria"].items())
                row = dict(row)
                row["criteria"] = dict(items[-4:] + items[:-4])
                row["candidate_intents"] = row["candidate_intents"][-4:] + row["candidate_intents"][:-4]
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
                "candidate_intents": row["candidate_intents"],
                "prediction_intent": row["candidate_intents"][keys.index(choice)],
                "probabilities": probs, "latency_ms": elapsed,
            }
            predictions.append(result)
            stream.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
            if index % 100 == 0 or index == len(rows):
                stream.flush()
                print(f"predicted {index}/{len(rows)}", flush=True)
    metrics = score(predictions)
    report = {
        "benchmark": "BANKING77 eight-candidate oracle routing",
        "source_commit": summary["source_commit"],
        "manifest_sha256": summary["manifest_sha256"],
        "derived_data_sha256": summary["data_sha256"],
        "model": str(CHECKPOINT.relative_to(ROOT)).replace("\\", "/"),
        "model_sha256": model_sha,
        "selected_epoch": summary["selected_epoch"],
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "option_rotation": args.rotate,
        "test_split": "official test, 3080 rows; one internal duplicate retained",
        "limitation": "Gold intent guaranteed among eight candidates; not full 77-way accuracy.",
        "metrics": metrics,
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "predictions_path": str(predictions_path.relative_to(ROOT)).replace("\\", "/"),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"accuracy": metrics["accuracy"], "macro_f1_77": metrics["macro_f1_77"],
                      "ece_15": metrics["ece_15"], "report": str(report_path)}, indent=2))


if __name__ == "__main__":
    main()
