"""Checks for the numeric fit and the public answer contract."""

import math
import unittest

from scripts.calibrate_typed_decisions_sft import calibrate_cases, fit_temperature


class TemperatureCalibrationTests(unittest.TestCase):
    def test_fit_sharpens_an_underconfident_binary_forecast(self):
        records = []
        for index in range(30):
            records.append({"target": [0.8, 0.2], "gold_index": 0 if index < 24 else 1,
                            "log_probabilities": [math.log(0.6), math.log(0.4)]})
        fit = fit_temperature(records, "hard_nll")
        self.assertLess(fit["temperature"], 1.0)
        self.assertLess(fit["loss_after"], fit["loss_before"])

    def test_application_preserves_hard_answers_and_updates_expected_score(self):
        case = {"id": "one", "questions": {
            "choice": {"type": "choice", "criteria": {"a": "A", "b": "B"}},
            "score": {"type": "score", "criteria": ["low", "middle", "high"]},
            "noul": {"type": "noul", "criteria": {"false": "No", "true": "Yes"}},
        }, "pred": {
            "choice": {"type": "choice", "choice": "a", "probabilities": {"a": 0.6, "b": 0.4}},
            "score": {"type": "score", "score": 0.9,
                      "probabilities": {"0": 0.5, "1": 0.1, "2": 0.4}},
            "noul": {"type": "noul", "noul": 0.6},
        }}
        result = calibrate_cases([case], {"choice": 0.5, "score": 0.5, "noul": 0.5})[0]["pred"]
        self.assertEqual(result["choice"]["choice"], "a")
        self.assertEqual(max(result["score"]["probabilities"],
                             key=result["score"]["probabilities"].get), "0")
        self.assertGreater(result["noul"]["noul"], 0.6)
        self.assertNotEqual(result["score"]["score"], 0.9)
        self.assertAlmostEqual(sum(result["choice"]["probabilities"].values()), 1.0)


if __name__ == "__main__":
    unittest.main()
