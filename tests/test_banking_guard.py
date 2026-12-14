"""Banking context: genuine business actions, incidental cues and paired denominators."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_banking_guard as run


def prediction(label, confidence=.9998, verifier=None):
    return {"decision": label, "confidence": confidence, "svm_label": verifier or label,
            "svm_score": .1, "balance_cue": False}


def decide(text, first, second=None):
    return run.rule.decide(run.rule.parse(text), first, second, run.read(run.gate.POLICY))


class ContextGuardTests(unittest.TestCase):
    def test_inbound_call_is_not_outbound(self):
        r = decide("I'm calling because I want to change my street address.", prediction("make_call"))
        self.assertTrue(r["base"])
        self.assertFalse(r["final"])
        self.assertTrue(decide("Please call my bank.", prediction("make_call"))["final"])

    def test_pin_declaration_and_action(self):
        parsed = run.rule.parse("Hello, my PIN is 1234. Please change my email.")
        self.assertTrue(parsed["identity"])
        self.assertNotIn("1234", parsed["body"])
        self.assertFalse(parsed["pin_action"])
        self.assertFalse(decide("My PIN is 1234. Please change my email.", prediction("pin_change"))["final"])
        self.assertTrue(decide("Please change my PIN to 1234.", prediction("pin_change"))["final"])
        self.assertTrue(decide("For verification, my PIN is 1234. I need to reset my PIN.",
                               prediction("pin_change"))["final"])

    def test_rescue_needs_actual_top_label_and_support(self):
        q = "Good morning, I'm calling because I lost my bank card."
        recovered = decide(q, prediction("make_call"), prediction("report_lost_card", .89))
        self.assertEqual((recovered["used"], recovered["route"]), ("body", "report_lost_card"))
        for other in [prediction("balance"), prediction("report_lost_card", .75),
                      prediction("report_lost_card", .89, "pay_bill")]:
            self.assertFalse(decide(q, prediction("make_call"), other)["final"])

    def test_balance_and_explanation(self):
        ordinary = "My PIN is 1234. Can you check my balance?"
        self.assertTrue(decide(ordinary, prediction("balance"))["final"])
        self.assertFalse(decide("Why is my balance in the red?", prediction("balance"))["final"])

    def test_junk_and_incidental_confirmation(self):
        self.assertFalse(decide("My PIN is 4826.", prediction("pin_change"))["final"])
        self.assertFalse(decide("Please update my email address, thanks.", prediction("thank_you"))["final"])

    def test_probes_use_same_seed_and_unmodified_state_is_first(self):
        items = [{"id": "x", "state": "Show my balance"}, {"id": "y", "state": "Second request"}]
        flat, views = run.views(items, {"x"})
        self.assertEqual(flat[0], items[0])
        self.assertEqual({v for k, v in views if k == "y"}, {"natural"})
        for variant in run.PROBES:
            i, j, parsed = views["x", variant]
            self.assertEqual((flat[i]["id"], j), ("x", 0))
            self.assertTrue(parsed[variant])

    def test_both_gains_and_losses_count(self):
        result = run.changes([{"base": True, "final": False}, {"base": False, "final": True}])
        self.assertEqual((result["gained"], result["lost"], result["delta"]), (1, 1, 0))
        self.assertEqual(result["paired_ci95"], [-1., 1.])


if __name__ == "__main__":
    unittest.main()
