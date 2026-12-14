"""Check calibration boundaries, label invariance and missing-gold scoring."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from calibrate_banking77_multiseed import evaluate, fit_temperature  # noqa: E402


CATEGORIES = [f"intent_{index}" for index in range(77)]
CANDIDATES = CATEGORIES[:8]


def row(case_id: str, gold_index: int, logits: list[float], *,
        split: str = "calibration") -> dict:
    gold = CATEGORIES[gold_index]
    return {
        "id": case_id, "source_id": case_id, "split": split,
        "gold_intent": gold, "candidate_intents": CANDIDATES[:],
        "retrieval_hit": gold in CANDIDATES, "logits": logits[:],
        "latency_ms": 0.0,
    }


def overconfident_rows() -> list[dict]:
    # Predict intent_0 with near certainty, while it is right only 75% of the time.
    return [row(f"cal-{index}", 0 if index < 30 else 1,
                [7.0, 0.0, -1.0, -2.0, -3.0, -4.0, -5.0, -6.0])
            for index in range(40)]


class Banking77CalibrationTests(unittest.TestCase):
    def test_fitting_rejects_a_non_calibration_row(self):
        rows = overconfident_rows()
        rows[0] = dict(rows[0], split="test")
        with self.assertRaisesRegex(ValueError, "only on calibration"):
            fit_temperature(rows)

    def test_missing_gold_is_excluded_from_temperature_fit(self):
        hits = overconfident_rows()
        misses = [row("missing", 8, [1000.0, -1000.0, 900.0, 800.0,
                                     700.0, 600.0, 500.0, 400.0])]
        baseline = fit_temperature(hits)
        augmented = fit_temperature(hits + misses)
        self.assertEqual(augmented["count"], len(hits))
        self.assertEqual(augmented["excluded_retrieval_misses"], 1)
        self.assertAlmostEqual(baseline["relative_temperature"],
                               augmented["relative_temperature"], places=12)
        self.assertAlmostEqual(baseline["loss_after"], augmented["loss_after"], places=12)

    def test_overconfident_errors_are_softened_and_hit_nll_falls(self):
        rows = overconfident_rows()
        fitted = fit_temperature(rows)
        self.assertGreater(fitted["relative_temperature"], 1.0)
        self.assertLess(fitted["loss_after"], fitted["loss_before"])
        before, _ = evaluate(rows, 1.0, CATEGORIES)
        after, _ = evaluate(rows, fitted["relative_temperature"], CATEGORIES)
        self.assertLess(after["nll_on_retrieval_hits"], before["nll_on_retrieval_hits"])
        self.assertAlmostEqual(after["nll_on_retrieval_hits"], fitted["loss_after"], places=12)

    def test_positive_temperatures_preserve_predicted_intents(self):
        rows = overconfident_rows()
        rows.append(row("other-maximum", 1, [0.0, 2.0, 5.0, -1.0,
                                            -2.0, -3.0, -4.0, -5.0]))
        before, raw = evaluate(rows, 1.0, CATEGORIES)
        labels = [prediction["prediction_intent"] for prediction in raw]
        for temperature in (0.05, 0.5, 2.0, 20.0):
            with self.subTest(temperature=temperature):
                after, predictions = evaluate(rows, temperature, CATEGORIES)
                self.assertEqual(labels, [prediction["prediction_intent"]
                                          for prediction in predictions])
                self.assertEqual(before["end_to_end_accuracy"], after["end_to_end_accuracy"])
                self.assertTrue(all(math.isclose(sum(prediction["probabilities"]), 1.0,
                                                  abs_tol=1e-12)
                                    for prediction in predictions))

    def test_full_class_brier_counts_gold_outside_candidates(self):
        # Uniform p gives Brier 7/8 on the hit and 9/8 on the miss, mean 1.
        rows = [row("hit", 0, [0.0] * 8), row("miss", 8, [0.0] * 8)]
        metrics, _ = evaluate(rows, 1.0, CATEGORIES)
        self.assertEqual(metrics["retrieval_misses"], 1)
        self.assertAlmostEqual(metrics["brier_77_end_to_end"], 1.0)
        self.assertAlmostEqual(metrics["nll_on_retrieval_hits"], math.log(8))
        self.assertIn("infinite", metrics["nll_end_to_end"])

    def test_zero_retrieval_misses_have_finite_end_to_end_nll(self):
        # Wrong candidate choice remains a finite-NLL error when gold was retrieved.
        metrics, _ = evaluate([row("hit-wrong", 1, [0.0] * 8)], 1.0, CATEGORIES)
        self.assertEqual(metrics["retrieval_misses"], 0)
        self.assertTrue(math.isfinite(metrics["nll_end_to_end"]))
        self.assertAlmostEqual(metrics["nll_end_to_end"], math.log(8))


if __name__ == "__main__":
    unittest.main()
