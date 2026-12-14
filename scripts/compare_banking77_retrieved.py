"""Paired comparison of base and SFT on the same non-oracle BANKING77 Top-8 test."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_REPORT = ROOT / "reports" / "banking77_retrieved8_base.json"
SFT_REPORT = ROOT / "reports" / "banking77_retrieved8_sft.json"
BASE_PRED = ROOT / "artifacts" / "banking77" / "retrieved8" / "base_predictions.jsonl"
SFT_PRED = ROOT / "artifacts" / "banking77" / "retrieved8" / "sft_predictions.jsonl"
OUTPUT = ROOT / "reports" / "banking77_retrieved8_comparison.json"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> None:
    a_report = json.loads(BASE_REPORT.read_text(encoding="utf-8"))
    b_report = json.loads(SFT_REPORT.read_text(encoding="utf-8"))
    for key in ("source_commit", "retriever_selection_sha256", "candidate_manifest_sha256",
                "candidate_data_sha256", "retriever"):
        if a_report[key] != b_report[key]:
            raise ValueError(f"Incompatible comparison input: {key}")
    a_rows, b_rows = read_jsonl(BASE_PRED), read_jsonl(SFT_PRED)
    if len(a_rows) != 3080 or len(b_rows) != 3080:
        raise ValueError("Expected paired 3080-row predictions")
    paired = []
    for a, b in zip(a_rows, b_rows):
        for key in ("id", "gold_intent", "candidate_intents", "retrieval_hit"):
            if a[key] != b[key]:
                raise ValueError(f"Mismatched {key} for case {a['id']}")
        paired.append((a["prediction_intent"] == a["gold_intent"],
                       b["prediction_intent"] == b["gold_intent"],
                       a["retrieval_hit"]))
    counts = Counter((a, b) for a, b, _ in paired)
    deltas = [int(b) - int(a) for a, b, _ in paired]
    rng = random.Random(20261010)
    n = len(deltas)
    bootstrap = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n
                       for _ in range(2000))
    keys = ("retrieval_recall_at_8", "conditional_accuracy_on_hits",
            "end_to_end_accuracy", "macro_f1_77_end_to_end", "ece_15_end_to_end",
            "brier_77_end_to_end", "nll_on_retrieval_hits")
    am, bm = a_report["metrics"], b_report["metrics"]
    result = {
        "benchmark": "BANKING77 non-oracle train-only-retrieved Top-8 routing",
        "count": n,
        "candidate_data_sha256": a_report["candidate_data_sha256"],
        "retriever_selection_sha256": a_report["retriever_selection_sha256"],
        "base": {key: am[key] for key in keys},
        "sft": {key: bm[key] for key in keys},
        "sft_minus_base": {key: bm[key] - am[key] for key in keys},
        "paired_outcomes": {
            "both_correct": counts[(True, True)],
            "base_only_correct": counts[(True, False)],
            "sft_only_correct": counts[(False, True)],
            "both_wrong": counts[(False, False)],
            "shared_retrieval_misses": sum(not hit for _, _, hit in paired),
        },
        "accuracy_gain_bootstrap_95_percent": [bootstrap[49], bootstrap[1949]],
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"sft_minus_base": result["sft_minus_base"],
                      "paired_outcomes": result["paired_outcomes"],
                      "accuracy_gain_bootstrap_95_percent": result["accuracy_gain_bootstrap_95_percent"]},
                     indent=2))


if __name__ == "__main__":
    main()
