"""Guard ordinal-study selection, paired uncertainty, and loss interpretation."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from compare_helpsteer2 import paired_group_bootstrap  # noqa: E402
from compare_helpsteer2_ordinal import primary_rule  # noqa: E402
from evaluate_helpsteer2 import score_rows  # noqa: E402
import evaluate_helpsteer2_ordinal as evaluation  # noqa: E402
from train_helpsteer2_ordinal import ordinal_rps_loss  # noqa: E402


def one_hot_prediction(label, prediction):
    p = [float(index == prediction) for index in range(5)]
    return {"target_score": label, "probabilities": p,
            "expected_score": float(prediction), "latency_ms": 1.0}


class OrdinalStudyMetricTests(unittest.TestCase):
    def test_primary_claim_requires_lower_point_and_strictly_negative_interval(self):
        good = {"mae_difference_second_minus_first": -.1,
                "bootstrap_95_percent": [-.2, -.01]}
        self.assertTrue(primary_rule(good)["criterion_met"])
        self.assertFalse(primary_rule(dict(good, bootstrap_95_percent=[-.2, 0]))["criterion_met"])
        self.assertFalse(primary_rule(dict(good, bootstrap_95_percent=[-.2, .01]))["criterion_met"])
        self.assertFalse(primary_rule(dict(good, mae_difference_second_minus_first=.1))["criterion_met"])

    def test_rps_recognizes_ordinal_distance_at_fixed_classification_error(self):
        near = score_rows([one_hot_prediction(0, 1)])
        far = score_rows([one_hot_prediction(0, 4)])
        self.assertEqual(near["mode_accuracy"], far["mode_accuracy"])
        self.assertEqual(near["ordinal_rps"], .25)
        self.assertEqual(far["ordinal_rps"], 1)
        self.assertEqual(near["mae"], 1)
        self.assertEqual(far["mae"], 4)

    def test_group_bootstrap_keeps_two_responses_together_and_correct_sign(self):
        first = [{"id": str(i), "prompt_group_id": group, "target_score": 0,
                  "expected_score": 1.0} for i, group in enumerate(("a", "a", "b"))]
        second = [dict(row, expected_score=0 if row["prompt_group_id"] == "a" else 1)
                  for row in first]
        result = paired_group_bootstrap(first, second, 20261117)
        self.assertEqual(result["prompt_groups"], 2)
        self.assertAlmostEqual(result["mae_difference_second_minus_first"], -2/3)
        self.assertEqual(result["bootstrap_95_percent"], [-1, 0])

    def test_unpaired_prompt_or_label_cannot_enter_primary_comparison(self):
        row = {"id": "one", "prompt_group_id": "a", "target_score": 0, "expected_score": 1}
        for changed in (dict(row, prompt_group_id="b"), dict(row, target_score=4), dict(row, id="two")):
            with self.assertRaisesRegex(ValueError, "Unpaired"):
                paired_group_bootstrap([row], [changed], 1)

    def test_confirmation_requires_completed_rps_training_before_model_plan(self):
        missing = ROOT / "reports" / "ordinal_test_missing_training_summary.json"
        self.assertFalse(missing.exists())
        with patch.object(evaluation, "RPS_SUMMARY", missing), \
                patch.object(evaluation, "read_study_split", return_value=([], {})):
            with self.assertRaisesRegex(FileNotFoundError, "Complete RPS training"):
                evaluation.require_completed_models()

    def test_training_rps_uniform_analytic_values_and_finite_gradient(self):
        logits = torch.zeros((2, 5), requires_grad=True)
        target = torch.eye(5)[torch.tensor([2, 0])]
        mask = torch.ones((2, 5), dtype=torch.bool)
        self.assertAlmostEqual(ordinal_rps_loss(logits[:1], target[:1], mask[:1]).item(), .1, places=6)
        self.assertAlmostEqual(ordinal_rps_loss(logits[1:], target[1:], mask[1:]).item(), .3, places=6)
        loss = ordinal_rps_loss(logits, target, mask)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(float(logits.grad.abs().sum()), 0)

    def test_training_rps_rejects_missing_or_wrong_number_of_levels(self):
        with self.assertRaisesRegex(ValueError, "five valid ordered"):
            ordinal_rps_loss(torch.zeros((1, 4)), torch.ones((1, 4))/4,
                             torch.ones((1, 4), dtype=torch.bool))
        mask = torch.ones((1, 5), dtype=torch.bool)
        mask[0, 2] = False
        with self.assertRaisesRegex(ValueError, "five valid ordered"):
            ordinal_rps_loss(torch.zeros((1, 5)), torch.eye(5)[:1], mask)

    def test_training_rps_distance_depends_on_level_order(self):
        near = torch.tensor([[-30., 30., -30., -30., -30.]])
        far = torch.tensor([[-30., -30., -30., -30., 30.]])
        target = torch.eye(5)[:1]
        mask = torch.ones((1, 5), dtype=torch.bool)
        self.assertAlmostEqual(ordinal_rps_loss(near, target, mask).item(), .25, places=6)
        self.assertAlmostEqual(ordinal_rps_loss(far, target, mask).item(), 1, places=6)


if __name__ == "__main__":
    unittest.main()
