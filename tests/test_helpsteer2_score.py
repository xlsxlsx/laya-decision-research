"""Guard human-rating metrics and complete-context score inference boundaries."""

import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_helpsteer2 import assert_full_context, constant_baselines, score_rows  # noqa: E402
from compare_helpsteer2 import paired_group_bootstrap  # noqa: E402


def prediction(label, probabilities):
    return {"target_score": label, "probabilities": probabilities,
            "expected_score": sum(i * p for i, p in enumerate(probabilities)),
            "latency_ms": 1.0}


class FakeTokenizer:
    mask_token = "[MASK]"
    mask_token_id = 1
    cls_token_id = 2
    sep_token_id = 3

    def __call__(self, text, add_special_tokens=False, truncation=False, max_length=None):
        ids = list(range(10, 10 + len(text.split())))
        if truncation:
            ids = ids[:max_length]
        return {"input_ids": ids}


class HelpSteer2ScoreTests(unittest.TestCase):
    def test_expected_score_errors_and_integer_label_probabilities(self):
        rows = [prediction(0, [.8, 0, .2, 0, 0]),
                prediction(1, [0, .9, .1, 0, 0]),
                prediction(4, [0, 0, .1, .1, .8])]
        result = score_rows(rows)
        self.assertAlmostEqual(result["mae"], (.4 + .1 + .3) / 3)
        self.assertAlmostEqual(result["rmse"], math.sqrt((.16 + .01 + .09) / 3))
        self.assertEqual(result["mode_accuracy"], 1)
        self.assertEqual(result["within_one"], 1)
        self.assertAlmostEqual(result["spearman"], 1)
        self.assertAlmostEqual(result["nll"], -(math.log(.8) + math.log(.9) + math.log(.8)) / 3)
        self.assertAlmostEqual(result["ece_15"], 1 - (.8 + .9 + .8) / 3)

    def test_mismatched_expected_score_is_rejected(self):
        row = prediction(3, [0, 0, 0, 1, 0])
        row["expected_score"] = 1
        with self.assertRaisesRegex(ValueError, "differs"):
            score_rows([row])

    def test_fractional_consensus_cannot_be_silently_cast_to_class(self):
        row = prediction(2.5, [0, 0, .5, .5, 0])
        with self.assertRaisesRegex(ValueError, "integer"):
            score_rows([row])

    def test_constant_correlations_are_explicitly_undefined(self):
        rows = [prediction(label, [0, 0, 1, 0, 0]) for label in (0, 2, 4)]
        result = score_rows(rows)
        self.assertIsNone(result["pearson"])
        self.assertIsNone(result["spearman"])

    def test_constant_baselines_use_training_labels_only(self):
        train = [{"target_score": label} for label in (0, 4, 4)]
        test = [{"target_score": label} for label in (0, 4)]
        baseline = constant_baselines(train, test)
        self.assertAlmostEqual(baseline["train_mean"]["constant"], 8 / 3)
        self.assertEqual(baseline["train_median"]["constant"], 4)
        self.assertEqual(baseline["train_majority"]["constant"], 4)
        self.assertAlmostEqual(baseline["train_median"]["mae"], 2)

    def test_full_context_boundary_rejects_state_truncation(self):
        question = {"type": "score", "instructions": "rate", "criteria": ["no"] * 5}
        agent = SimpleNamespace(tok=FakeTokenizer(), cfg={"max_len": 32, "head_max_len": 192},
                                _to_internal=lambda q: {"t": q["type"], "ins": q["instructions"], "crit": q["criteria"]})
        assert_full_context(agent, {"id": "fit", "question": question, "state": "one two three four five"})
        with self.assertRaisesRegex(ValueError, "no longer fits"):
            assert_full_context(agent, {"id": "over", "question": question, "state": "one two three four five six"})

    def test_group_bootstrap_preserves_all_responses_and_row_weighting(self):
        before = [{"id": str(index), "prompt_group_id": group, "target_score": 0,
                   "expected_score": 0} for index, group in enumerate(("a", "a", "b"))]
        after = [dict(row, expected_score=1 if row["prompt_group_id"] == "a" else 0)
                 for row in before]
        result = paired_group_bootstrap(before, after, 42)
        self.assertEqual(result["prompt_groups"], 2)
        self.assertEqual(result["rows"], 3)
        self.assertAlmostEqual(result["mae_difference_second_minus_first"], 2 / 3)
        self.assertEqual(result["bootstrap_95_percent"], [0.0, 1.0])
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            paired_group_bootstrap(before, [dict(after[0], prompt_group_id="other"), *after[1:]], 42)


if __name__ == "__main__":
    unittest.main()
