"""Paired comparison of matched continuation arms on retrieval candidates."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports" / "banking77_continuation_comparison.json"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def compare(split: str) -> dict:
    reports = {arm: json.loads((ROOT / "reports" /
                                f"banking77_continuation_{arm}_{split}.json").read_text(encoding="utf-8"))
               for arm in ("control", "hard")}
    a, b = (reports[arm] for arm in ("control", "hard"))
    if a["candidate_data_sha256"] != b["candidate_data_sha256"] or \
            a["retriever_selection_sha256"] != b["retriever_selection_sha256"]:
        raise ValueError(f"Unpaired {split} candidate reports")
    rows = {arm: read_jsonl(ROOT / reports[arm]["predictions_path"])
            for arm in ("control", "hard")}
    a_rows, b_rows = rows["control"], rows["hard"]
    if len(a_rows) != len(b_rows):
        raise ValueError("Unpaired row count")
    paired = []
    for a_row, b_row in zip(a_rows, b_rows):
        for key in ("id", "gold_intent", "candidate_intents", "retrieval_hit"):
            if a_row[key] != b_row[key]:
                raise ValueError(f"Unpaired {key}")
        paired.append((a_row["prediction_intent"] == a_row["gold_intent"],
                       b_row["prediction_intent"] == b_row["gold_intent"]))
    deltas = [int(b_ok) - int(a_ok) for a_ok, b_ok in paired]
    rng = random.Random(20261010 if split == "validation" else 20261011)
    n = len(deltas)
    bootstrap = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n
                       for _ in range(2000))
    counts = Counter(paired)
    keys = ("end_to_end_accuracy", "conditional_accuracy_on_hits", "macro_f1_77_end_to_end",
            "ece_15_end_to_end", "brier_77_end_to_end", "nll_on_retrieval_hits")
    am, bm = a["metrics"], b["metrics"]
    return {
        "count": n, "candidate_data_sha256": a["candidate_data_sha256"],
        "control": {key: am[key] for key in keys},
        "hard": {key: bm[key] for key in keys},
        "hard_minus_control": {key: bm[key] - am[key] for key in keys},
        "paired_outcomes": {
            "both_correct": counts[(True, True)],
            "control_only_correct": counts[(True, False)],
            "hard_only_correct": counts[(False, True)],
            "both_wrong": counts[(False, False)],
        },
        "accuracy_gain_bootstrap_95_percent": [bootstrap[49], bootstrap[1949]],
    }


def main() -> None:
    result = {split: compare(split) for split in ("validation", "test", "oracle_test")}
    original = json.loads((ROOT / "reports" / "banking77_retrieved8_sft.json").read_text(
        encoding="utf-8"))
    if original["candidate_data_sha256"] != result["test"]["candidate_data_sha256"]:
        raise ValueError("Original SFT used different test candidates")
    result["original_sft_test"] = {
        key: original["metrics"][key] for key in
        ("end_to_end_accuracy", "macro_f1_77_end_to_end", "ece_15_end_to_end",
         "brier_77_end_to_end")
    }
    parent_rows = read_jsonl(ROOT / original["predictions_path"])
    hard_rows = read_jsonl(ROOT / "artifacts" / "banking77" / "continuation" /
                           "hard" / "test_predictions.jsonl")
    if len(parent_rows) != len(hard_rows):
        raise ValueError("Parent and hard test row counts differ")
    parent_paired = []
    for old, new in zip(parent_rows, hard_rows):
        for key in ("id", "gold_intent", "candidate_intents", "retrieval_hit"):
            if old[key] != new[key]:
                raise ValueError(f"Parent and hard test {key} differs")
        parent_paired.append((old["prediction_intent"] == old["gold_intent"],
                              new["prediction_intent"] == new["gold_intent"]))
    parent_deltas = [int(new) - int(old) for old, new in parent_paired]
    rng = random.Random(20261012)
    n = len(parent_deltas)
    bootstrap = sorted(sum(parent_deltas[rng.randrange(n)] for _ in range(n)) / n
                       for _ in range(2000))
    counts = Counter(parent_paired)
    result["hard_vs_original_sft_test"] = {
        "accuracy_gain": sum(parent_deltas) / n,
        "accuracy_gain_bootstrap_95_percent": [bootstrap[49], bootstrap[1949]],
        "paired_outcomes": {
            "both_correct": counts[(True, True)],
            "original_only_correct": counts[(True, False)],
            "hard_only_correct": counts[(False, True)],
            "both_wrong": counts[(False, False)],
        },
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps({split: {
        "control_accuracy": result[split]["control"]["end_to_end_accuracy"],
        "hard_accuracy": result[split]["hard"]["end_to_end_accuracy"],
        "gain": result[split]["hard_minus_control"]["end_to_end_accuracy"],
        "gain_ci": result[split]["accuracy_gain_bootstrap_95_percent"],
    } for split in ("validation", "test", "oracle_test")}, indent=2))


if __name__ == "__main__":
    main()
