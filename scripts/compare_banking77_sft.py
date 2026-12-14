"""Paired comparison of frozen BANKING77 original and SFT test predictions."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_REPORT = ROOT / "reports" / "banking77_base_candidate8.json"
SFT_REPORT = ROOT / "reports" / "banking77_sft_candidate8_test.json"
BASE_ROWS = ROOT / "artifacts" / "banking77" / "base_test_predictions.jsonl"
SFT_ROWS = ROOT / "artifacts" / "banking77" / "sft" / "test_predictions.jsonl"
OUTPUT = ROOT / "reports" / "banking77_base_vs_sft.json"


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> None:
    a_report = json.loads(BASE_REPORT.read_text(encoding="utf-8"))
    b_report = json.loads(SFT_REPORT.read_text(encoding="utf-8"))
    for name in ("source_commit", "manifest_sha256", "derived_data_sha256"):
        if a_report[name] != b_report[name]:
            raise ValueError(f"Input mismatch: {name}")
    a_rows, b_rows = rows(BASE_ROWS), rows(SFT_ROWS)
    if len(a_rows) != len(b_rows) or len(a_rows) != 3080:
        raise ValueError("Expected paired 3080-row test sets")
    paired = []
    for a, b in zip(a_rows, b_rows):
        for name in ("id", "gold_intent", "candidate_intents"):
            if a[name] != b[name]:
                raise ValueError(f"Mismatched {name} at {a['id']}")
        paired.append((a["prediction_intent"] == a["gold_intent"],
                       b["prediction_intent"] == b["gold_intent"]))
    counts = Counter(paired)
    deltas = [int(b) - int(a) for a, b in paired]
    rng = random.Random(20260925)
    n = len(deltas)
    bootstrap = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n
                       for _ in range(2000))
    keys = ("accuracy", "macro_f1_77", "ece_15", "nll", "brier_8way")
    bm, sm = a_report["metrics"], b_report["metrics"]
    result = {
        "benchmark": "BANKING77 eight-candidate oracle routing",
        "count": n,
        "base_model_revision": a_report["model_revision"],
        "sft_model_sha256": b_report["model_sha256"],
        "selected_epoch": b_report["selected_epoch"],
        "base": {key: bm[key] for key in keys},
        "sft": {key: sm[key] for key in keys},
        "sft_minus_base": {key: sm[key] - bm[key] for key in keys},
        "paired_outcomes": {"both_correct": counts[(True, True)],
                            "base_only_correct": counts[(True, False)],
                            "sft_only_correct": counts[(False, True)],
                            "both_wrong": counts[(False, False)]},
        "accuracy_gain_bootstrap_95_percent": [bootstrap[49], bootstrap[1949]],
        "limitation": "Oracle shortlist; not full 77-way classification.",
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"sft_minus_base": result["sft_minus_base"],
                      "paired_outcomes": result["paired_outcomes"],
                      "accuracy_gain_bootstrap_95_percent": result["accuracy_gain_bootstrap_95_percent"]},
                     indent=2))


if __name__ == "__main__":
    main()
