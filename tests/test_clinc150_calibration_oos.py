"""CPU checks for calibration and validation-only OOS threshold selection."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from calibrate_clinc150_oos import (choose_threshold, fit_temperature,
                                   probabilities, selective_metrics)  # noqa: E402


def prediction(case_id: str, confidence: float, scope: str, split: str = "validation") -> dict:
    return {"id": case_id, "split": split, "gold_intent": "intent_0" if scope == "id" else "oos",
            "prediction_intent": "intent_0", "retrieval_hit": scope == "id",
            "probabilities": [confidence] + [(1 - confidence) / 7] * 7}


def calibration_rows() -> list[dict]:
    return [{"id": f"cal-{i}", "source_id": f"cal-{i}", "split": "calibration",
             "gold_intent": "intent_0" if i < 15 else "intent_1",
             "candidate_intents": [f"intent_{j}" for j in range(8)],
             "retrieval_hit": True, "latency_ms": 0.0,
             "logits": [7.0, 0.0, -1.0, -2.0, -3.0, -4.0, -5.0, -6.0]}
            for i in range(20)]


class ClincCalibrationOosTests(unittest.TestCase):
    def test_fit_rejects_wrong_split_and_oos_labels(self):
        for changes in ({"split": "test"}, {"gold_intent": "oos"}):
            rows = calibration_rows()
            rows[0] = dict(rows[0], **changes)
            with self.assertRaisesRegex(ValueError, "in-scope calibration"):
                fit_temperature(rows)

    def test_fit_excludes_missing_gold_and_reduces_overconfidence(self):
        rows = calibration_rows()
        baseline = fit_temperature(rows)
        miss = dict(rows[0], id="miss", gold_intent="absent", retrieval_hit=False,
                    logits=[1000.0] + [-1000.0] * 7)
        augmented = fit_temperature(rows + [miss])
        self.assertAlmostEqual(baseline["relative_temperature"], augmented["relative_temperature"], places=12)
        self.assertEqual(augmented["excluded_calibration_misses"], 1)
        self.assertGreater(baseline["relative_temperature"], 1.0)
        self.assertLess(baseline["hit_nll_after"], baseline["hit_nll_before"])

    def test_positive_temperature_preserves_argmax(self):
        rows = calibration_rows()
        original = probabilities(rows, 1.0)
        for temperature in (0.05, 0.5, 2.0, 20.0):
            after = probabilities(rows, temperature)
            self.assertEqual([r["prediction_intent"] for r in original],
                             [r["prediction_intent"] for r in after])
            self.assertTrue(all(math.isclose(sum(r["probabilities"]), 1.0, abs_tol=1e-12)
                                for r in after))
        with self.assertRaisesRegex(ValueError, "positive"):
            probabilities(rows, 0.0)

    def test_threshold_maximizes_id_coverage_under_oos_constraint(self):
        ids = [prediction(str(i), score, "id") for i, score in enumerate((0.9, 0.8, 0.7))]
        oos = [prediction(f"oos{i}", score, "oos") for i, score in enumerate((0.95, 0.6))]
        policy = choose_threshold(ids, oos, target=0.5)
        self.assertEqual(policy["threshold"], 0.7)
        self.assertEqual(policy["id_validation_accepted"], 3)
        self.assertEqual(policy["oos_validation_accepted"], 1)
        self.assertEqual(policy, choose_threshold(ids, oos, target=0.5))

    def test_tied_coverage_prefers_fewer_oos_acceptances(self):
        ids = [prediction("id", 0.9, "id")]
        oos = [prediction("oos0", 0.8, "oos"), prediction("oos1", 0.7, "oos")]
        policy = choose_threshold(ids, oos, target=1.0)
        self.assertEqual(policy["threshold"], 0.9)
        self.assertEqual(policy["oos_validation_accepted"], 0)

    def test_reject_all_is_available_and_test_rows_cannot_select_threshold(self):
        ids = [prediction("id", 0.9, "id")]
        oos = [prediction("oos", 1.0, "oos")]
        policy = choose_threshold(ids, oos, target=0)
        self.assertGreater(policy["threshold"], 1.0)
        self.assertEqual(policy["id_validation_accepted"], 0)
        with self.assertRaisesRegex(ValueError, "validation only"):
            choose_threshold(ids, [dict(oos[0], split="test")])

    def test_scope_metrics_use_id_positive_auc_and_report_target_violation(self):
        ids = [prediction("id0", 0.9, "id", "test"), prediction("id1", 0.8, "id", "test")]
        oos = [prediction("oos0", 0.7, "oos", "test"), prediction("oos1", 0.6, "oos", "test")]
        result = selective_metrics(ids, oos, 0.85)
        self.assertEqual(result["auroc_id_positive_max_probability"], 1.0)
        self.assertEqual(result["id_coverage"], 0.5)
        self.assertEqual(result["oos_false_acceptance_rate"], 0.0)
        changed = [dict(oos[0], probabilities=[0.99] + [0.01 / 7] * 7), oos[1]]
        violated = selective_metrics(ids, changed, 0.85)
        self.assertEqual(violated["oos_false_acceptance_rate"], 0.5)
        self.assertFalse(violated["target_met_on_this_split"])


if __name__ == "__main__":
    unittest.main()
