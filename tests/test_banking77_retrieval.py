"""Guard against gold-label injection into retrieved candidate generation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from retrieve_banking77_candidates import make_candidates  # noqa: E402


class CandidateGenerationTests(unittest.TestCase):
    def test_gold_label_does_not_change_candidates_or_order(self):
        labels = [f"intent_{index}" for index in range(9)]
        ranked = [labels[:8]]
        case = {"id": "x", "source_id": "banking77:test:00001", "source_index": 1,
                "split": "test", "state": "A banking question", "instructions": "Route intent",
                "gold_intent": labels[0]}
        hit = make_candidates([case], ranked, labels)[0]
        changed_gold = dict(case, gold_intent=labels[8])
        miss = make_candidates([changed_gold], ranked, labels)[0]
        self.assertEqual(hit["candidate_intents"], miss["candidate_intents"])
        self.assertEqual(hit["criteria"], miss["criteria"])
        self.assertTrue(hit["retrieval_hit"])
        self.assertFalse(miss["retrieval_hit"])
        self.assertNotIn(labels[8], miss["candidate_intents"])


if __name__ == "__main__":
    unittest.main()
