"""Evaluate matched continuations on frozen retrieved validation and test options."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from laya import load

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_banking77_retrieved import CATEGORIES, MANIFEST, ROOT, score  # noqa: E402
from train_banking77_continuation import sha256_file  # noqa: E402

VALIDATION = ROOT / "data" / "processed" / "banking77_retrieved8_validation.jsonl"
TEST = ROOT / "data" / "processed" / "banking77_retrieved8_test.jsonl"
ORACLE_DATA = ROOT / "data" / "processed" / "banking77_candidate8.jsonl"
SELECTION = ROOT / "reports" / "banking77_retriever_selection.json"


def evaluate_split(agent, arm: str, split: str, path: Path, categories: list[str],
                   model_sha: str, expected_sha: str | None,
                   seed: int | None = None) -> dict:
    data_sha = sha256_file(path)
    if expected_sha is not None and data_sha != expected_sha:
        raise ValueError(f"Frozen {split} candidate file changed")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if split == "oracle_test":
        rows = [dict(row, retrieval_hit=True) for row in rows if row["split"] == "test"]
    n_expected = 1997 if split == "validation" else 3080
    expected_split = "test" if split == "oracle_test" else split
    if len(rows) != n_expected or any(row["split"] != expected_split or len(row["criteria"]) != 8 or
                                       row["retrieval_hit"] != (row["gold_intent"] in row["candidate_intents"])
                                       for row in rows):
        raise ValueError(f"Invalid {split} candidates")
    if seed is None:
        output = ROOT / "artifacts" / "banking77" / "continuation" / arm / f"{split}_predictions.jsonl"
        report_path = ROOT / "reports" / f"banking77_continuation_{arm}_{split}.json"
    else:
        output = (ROOT / "artifacts" / "banking77" / "multiseed" / f"seed_{seed}" /
                  arm / f"{split}_predictions.jsonl")
        report_path = (ROOT / "reports" / "banking77_multiseed" /
                       f"seed_{seed}_{arm}_{split}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    agent.model.eval()
    predictions = []
    with torch.inference_mode(), output.open("w", encoding="utf-8", newline="\n") as stream:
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
                "gold_intent": row["gold_intent"],
                "retrieval_hit": row["retrieval_hit"],
                "candidate_intents": row["candidate_intents"],
                "prediction_intent": row["candidate_intents"][keys.index(choice)],
                "probabilities": probs, "latency_ms": elapsed,
            }
            predictions.append(result)
            stream.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
            if index % 500 == 0 or index == len(rows):
                stream.flush()
                print(f"{arm} {split}: {index}/{len(rows)}", flush=True)
    metrics = score(predictions, categories, expected_count=n_expected)
    report = {
        "dataset": "BANKING77", "arm": arm, "seed": seed, "split": split,
        "candidate_data_sha256": data_sha,
        "retriever_selection_sha256": sha256_file(SELECTION),
        "model_sha256": model_sha, "metrics": metrics,
        "predictions_path": str(output.relative_to(ROOT)).replace("\\", "/"),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps({"arm": arm, "split": split,
                      "accuracy": metrics["end_to_end_accuracy"],
                      "ece": metrics["ece_15_end_to_end"],
                      "report": str(report_path)}), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("control", "hard"), required=True)
    parser.add_argument("--split", choices=("both", "oracle_test"), default="both")
    parser.add_argument("--seed", type=int, default=None,
                        help="Load the position-aligned multiseed replication checkpoint")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.seed is None:
        summary_path = ROOT / "reports" / f"banking77_continuation_{args.arm}_training.json"
    else:
        summary_path = (ROOT / "reports" / "banking77_multiseed" /
                        f"seed_{args.seed}_{args.arm}_training.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if args.seed is not None and (summary["seed"] != args.seed or
                                  not summary["multiseed_position_aligned"]):
        raise ValueError("Replication summary does not match requested seed")
    checkpoint = ROOT / summary["checkpoint"]
    model_sha = sha256_file(checkpoint / "model.safetensors")
    if model_sha != summary["checkpoint_sha256"]:
        raise ValueError("Continuation checkpoint changed")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if sha256_file(SELECTION) != manifest["selection_sha256"]:
        raise ValueError("Retriever selection changed")
    categories = json.loads(CATEGORIES.read_text(encoding="utf-8"))
    agent = load(str(checkpoint), device="cuda")
    if agent.device.type != "cuda":
        raise RuntimeError("Checkpoint did not load on CUDA")
    if args.split == "both":
        evaluate_split(agent, args.arm, "validation", VALIDATION, categories,
                       model_sha, None, args.seed)
        evaluate_split(agent, args.arm, "test", TEST, categories, model_sha,
                       manifest["test_candidates_sha256"], args.seed)
    else:
        base = json.loads((ROOT / "reports" / "banking77_base_candidate8.json").read_text(
            encoding="utf-8"))
        evaluate_split(agent, args.arm, "oracle_test", ORACLE_DATA, categories, model_sha,
                       base["derived_data_sha256"], args.seed)


if __name__ == "__main__":
    main()
