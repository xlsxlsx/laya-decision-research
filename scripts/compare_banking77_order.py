"""Compare original and rotate-four BANKING77 base predictions by source case."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "reports" / "banking77_base_candidate8.json"
ROTATED = ROOT / "reports" / "banking77_base_candidate8_rotate4.json"
BASE_ROWS = ROOT / "artifacts" / "banking77" / "base_test_predictions.jsonl"
ROTATED_ROWS = ROOT / "artifacts" / "banking77" / "base_test_predictions_rotate4.jsonl"
OUTPUT = ROOT / "reports" / "banking77_order_perturbation.json"


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("base", "sft"), default="base")
    args = parser.parse_args()
    if args.model == "base":
        base_path, rotated_path = BASE, ROTATED
        base_rows_path, rotated_rows_path = BASE_ROWS, ROTATED_ROWS
        output_path = OUTPUT
        model_key = "model_revision"
    else:
        base_path = ROOT / "reports" / "banking77_sft_candidate8_test.json"
        rotated_path = ROOT / "reports" / "banking77_sft_candidate8_test_rotate4.json"
        base_rows_path = ROOT / "artifacts" / "banking77" / "sft" / "test_predictions.jsonl"
        rotated_rows_path = ROOT / "artifacts" / "banking77" / "sft" / "test_predictions_rotate4.jsonl"
        output_path = ROOT / "reports" / "banking77_sft_order_perturbation.json"
        model_key = "model_sha256"
    base_report = json.loads(base_path.read_text(encoding="utf-8"))
    rotated_report = json.loads(rotated_path.read_text(encoding="utf-8"))
    if base_report.get("option_rotation", 0) != 0 or rotated_report["option_rotation"] != 4:
        raise ValueError("Expected original and rotate-four reports")
    for field in ("source_commit", "manifest_sha256", "derived_data_sha256", model_key):
        if base_report[field] != rotated_report[field]:
            raise ValueError(f"Mismatched experiment input: {field}")
    left = read_rows(base_rows_path)
    right = read_rows(rotated_rows_path)
    if len(left) != len(right) or len(left) != 3080:
        raise ValueError("Expected paired 3080-row test predictions")
    paired = []
    for a, b in zip(left, right):
        if a["id"] != b["id"] or a["gold_intent"] != b["gold_intent"]:
            raise ValueError(f"Unpaired case: {a['id']} / {b['id']}")
        if b["candidate_intents"] != a["candidate_intents"][-4:] + a["candidate_intents"][:-4]:
            raise ValueError(f"Incorrect rotation: {a['id']}")
        paired.append((a["prediction_intent"] == a["gold_intent"],
                       b["prediction_intent"] == b["gold_intent"],
                       a["prediction_intent"] != b["prediction_intent"]))
    counts = Counter((a, b) for a, b, _ in paired)
    changed_predictions = sum(changed for _, _, changed in paired)
    deltas = [int(b) - int(a) for a, b, _ in paired]
    rng = random.Random(20260924)
    n = len(deltas)
    bootstrap = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n
                       for _ in range(2000))
    bm = base_report["metrics"]
    rm = rotated_report["metrics"]
    differences = {name: rm[name] - bm[name] for name in
                   ("accuracy", "macro_f1_77", "ece_15", "nll", "brier_8way")}
    gate = {
        "accuracy_abs_difference_max": 0.02,
        "macro_f1_abs_difference_max": 0.02,
        "ece_abs_difference_max": 0.03,
    }
    passes = (abs(differences["accuracy"]) <= gate["accuracy_abs_difference_max"] and
              abs(differences["macro_f1_77"]) <= gate["macro_f1_abs_difference_max"] and
              abs(differences["ece_15"]) <= gate["ece_abs_difference_max"])
    result = {
        "task": "BANKING77 oracle eight-candidate routing, unchanged model",
        "model": args.model,
        "count": n,
        "perturbation": "cyclically rotate eight options by four positions",
        "base": {name: bm[name] for name in differences},
        "rotated": {name: rm[name] for name in differences},
        "rotated_minus_base": differences,
        "paired_outcomes": {
            "both_correct": counts[(True, True)],
            "base_only_correct": counts[(True, False)],
            "rotated_only_correct": counts[(False, True)],
            "both_wrong": counts[(False, False)],
            "prediction_changed": changed_predictions,
            "prediction_changed_rate": changed_predictions / n,
        },
        "accuracy_difference_bootstrap_95_percent": [bootstrap[49], bootstrap[1949]],
        "gate_thresholds": gate,
        "similar_overall_metrics": passes,
        "note": "Passing overall metric gates does not imply stable case-level predictions.",
    }
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"similar_overall_metrics": passes,
                      "rotated_minus_base": differences,
                      "paired_outcomes": result["paired_outcomes"],
                      "bootstrap_95_percent": result["accuracy_difference_bootstrap_95_percent"]},
                     indent=2))


if __name__ == "__main__":
    main()
