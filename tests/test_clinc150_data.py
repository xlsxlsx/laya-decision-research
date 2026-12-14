"""Audit independent CLINC150 splits and non-oracle candidate invariants."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_clinc150 import read_jsonl, score150  # noqa: E402
from prepare_clinc150 import eval_candidates, normalized  # noqa: E402
from retrieve_banking77_candidates import sha256_file  # noqa: E402


class Clinc150DataTests(unittest.TestCase):
    @unittest.skipUnless(
        (ROOT / "reports" / "clinc150_manifest.json").is_file(),
        "Run scripts/prepare_clinc150.py to create the frozen CLINC150 splits",
    )
    def test_frozen_data_counts_disjoint_cases_and_aligned_training_slots(self):
        manifest = json.loads((ROOT / "reports" / "clinc150_manifest.json").read_text(encoding="utf-8"))
        for entry in manifest["files"].values():
            self.assertEqual(sha256_file(ROOT / entry["path"]), entry["sha256"])
        cases = read_jsonl(ROOT / manifest["files"]["cases"]["path"])
        groups = {split: {normalized(row["state"]) for row in cases if row["split"] == split}
                  for split in ("train", "validation", "calibration", "test")}
        for first in groups:
            for second in groups:
                if first < second:
                    self.assertFalse(groups[first] & groups[second])
        control = read_jsonl(ROOT / manifest["files"]["train_random8"]["path"])
        hard = read_jsonl(ROOT / manifest["files"]["train_hard8"]["path"])
        self.assertEqual(len(control), 13495)
        self.assertEqual(len(control), len(hard))
        for a, b in zip(control, hard):
            self.assertEqual(a["source_id"], b["source_id"])
            self.assertEqual(a["gold_intent"], b["gold_intent"])
            self.assertEqual(a["candidate_intents"].index(a["gold_intent"]),
                             b["candidate_intents"].index(b["gold_intent"]))

    def test_changing_evaluation_gold_cannot_change_candidate_list(self):
        labels = [f"intent_{i}" for i in range(10)]
        row = {"id": "x", "source_id": "x", "source_index": 0, "split": "test",
               "state": "A question", "gold_intent": labels[0]}
        a = eval_candidates(row, labels[:8], labels)
        b = eval_candidates(dict(row, gold_intent=labels[9]), labels[:8], labels)
        self.assertEqual(a["criteria"], b["criteria"])
        self.assertEqual(a["candidate_intents"], b["candidate_intents"])
        self.assertTrue(a["retrieval_hit"])
        self.assertFalse(b["retrieval_hit"])

    def test_score150_keeps_miss_as_error_and_full_intent_inventory(self):
        labels = [f"intent_{i}" for i in range(150)]
        hit = {"id": "hit", "gold_intent": labels[0], "retrieval_hit": True,
               "candidate_intents": labels[:8], "prediction_intent": labels[0],
               "probabilities": [0.8, *([0.2 / 7] * 7)], "latency_ms": 1.0}
        miss = dict(hit, id="miss", gold_intent=labels[149], retrieval_hit=False)
        score = score150([hit, miss], labels)
        self.assertEqual(score["end_to_end_accuracy"], 0.5)
        self.assertEqual(score["conditional_accuracy_on_hits"], 1.0)
        self.assertAlmostEqual(score["macro_f1_150_end_to_end"], (2 / 3) / 150)
        self.assertNotIn("macro_f1_77_end_to_end", score)
        self.assertNotIn("brier_77_end_to_end", score)


if __name__ == "__main__":
    unittest.main()
