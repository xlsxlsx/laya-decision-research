"""Checks for OOS-only panels, matched business mix and cross-panel decontamination."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_banking_transfer as run


def row(intent, branch, gold="oos", decision="make_call"):
    return {"id": intent, "source_intent": intent, "gold": gold, "decision": decision,
            "options": [decision], "accepted": {k: i >= branch for i, k in enumerate(run.gate.METHODS)}}


class BankingTransferTests(unittest.TestCase):
    def test_zero_events_requires_enough_oos(self):
        for n, passes in [(58, False), (59, True)]:
            result = run.statistics([row("OpenAccount", 3)] * n)
            self.assertEqual(result["risk"]["below_5pct_confirmed"], passes)
            self.assertNotIn("id_coverage", result["metrics"]["combined"])
            self.assertAlmostEqual(result["risk"]["upper95_one_sided"], 1 - .05 ** (1 / n))

    def test_route_attribution_excludes_in_scope_errors(self):
        rows = [row("OpenAccount", i) for i in range(4)] + [row("CheckAccountBalance", 1, "balance")]
        result = run.statistics(rows)
        self.assertEqual(result["risk"]["by_branch"], {"original": 1, "svm_added": 1, "balance_added": 1})
        self.assertEqual(result["risk"]["oos_total"], 4)
        self.assertEqual(result["metrics"]["combined"]["id_coverage"], 1)
        self.assertEqual(result["metrics"]["combined"]["correct_coverage"], 0)

    def test_boundary_never_counts_as_correct_or_false_accept(self):
        r = row("negative_balance", 2, "boundary", "balance")
        report = run.statistics([r])
        self.assertNotIn("risk", report)
        self.assertEqual(report["accepted_as"]["combined"], {"balance": 1})
        with self.assertRaises(ValueError):
            run.statistics([r, row("OpenAccount", 0)])

    def test_six_intents_have_equal_weight(self):
        rows = [row("OpenAccount", 0)] * 12
        rows += [row(sorted(intents)[0], 3) for key, intents in run.COMMON.items() if key != "open"]
        stats = run.common_mix(rows)
        self.assertAlmostEqual(stats["equal_weight_far"], 1 / 6)
        self.assertEqual(stats["open_or_address"]["oos_total"], 13)

    def test_conflict_and_near_duplicate_across_panels(self):
        def case(i, q, gold="oos"):
            return {"id": i, "state": q, "gold": gold}

        q = "please change the street address for all of my checking accounts"
        pools = {"a": [case("a1", q), case("a2", "Open"), case("a3", "old")],
                 "b": [case("b1", q + " now"), case("b2", "OPEN!", "balance")]}
        kept, ledger = run.bank.screen(pools, {"old"})
        self.assertEqual(kept, {"a": [pools["a"][0]], "b": []})
        self.assertEqual({r["id"]: r["status"] for r in ledger},
                         {"a1": "included", "a2": "empty_or_conflict", "a3": "history_exact",
                          "b1": "duplicate", "b2": "empty_or_conflict"})


if __name__ == "__main__":
    unittest.main()
