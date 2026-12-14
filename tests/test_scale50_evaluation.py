"""Small regression cases for order alignment, strict gates and vote calibration."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_scale50_order as order
import evaluate_scale50_scope as scope
import evaluate_scale50_votes as votes


class Scale50Tests(unittest.TestCase):
    def test_permutations_preserve_labels_and_original_rows(self):
        tags = list("abcdefgh")
        rows = [{"id": "x", "options": tags}]
        seq = order.patterns("x")
        self.assertEqual(seq, order.patterns("x"))
        self.assertEqual(len(set(seq)), 8)
        self.assertEqual(seq[0], tuple(range(8)))
        self.assertEqual(seq[1], tuple(reversed(range(8))))
        for permutation in seq:
            self.assertEqual(sorted(order.reorder(rows, [permutation])[0]["options"]), tags)
        self.assertEqual(rows[0]["options"], list("abcdefgh"))

    def test_semantic_probability_alignment_and_ties(self):
        ix = np.array([[2, 0, 1], [1, 2, 0]])
        logits = np.log([[.6, .3, .1], [.4, .4, .2]])
        matrix, winners = order.aligned([{"log_probabilities": z} for z in logits], ix, 1.)
        np.testing.assert_allclose(matrix, [[.3, .1, .6], [.2, .4, .4]])
        np.testing.assert_array_equal(winners, [2, 1])

    def test_retrieval_miss_and_gate_changes_are_counted_separately(self):
        batches = [np.array([[.9, .1], [.25, .75]]) for _ in order.ORDERS]
        batches[-1] = np.array([[.1, .9], [.24, .76]])
        labels = [x.argmax(axis=1) for x in batches]
        s, flips = order.score(batches, labels, np.array([0, -1]), .75)
        self.assertEqual(s["by_order"]["original"]["accuracy"], .5)
        self.assertEqual(s["correct_all_rate"], 0.)
        self.assertEqual(s["gate"]["original_accepted"], 1)
        self.assertEqual(s["gate"]["any_change"], 1)
        self.assertEqual(flips.tolist(), [True, False])

    def test_strict_scope_threshold_and_distinct_denominators(self):
        rows = [{"gold": y} for y in ("a", "b", "oos", "oos", "oos")]
        pred = [{"confidence": c, "decision": "a", "options": ["a", "b"]}
                for c in (.8, .9, .8, .9, .7)]
        s = scope.summarize(rows, pred, .8)
        self.assertEqual(s["id_coverage"], .5)
        self.assertEqual(s["accepted_error_rate"], 1.)
        self.assertEqual(s["false_accept_rate"], 1 / 3)

    def test_vote_denominator_and_unknown_majority(self):
        row = {"id": "1", "group_id": "one", "gold": True,
               "human_votes": {"true": 2, "false": 1, "unclear": 1}}
        pred = dict(row, prediction=True, log_probabilities=[-2., -1.])
        z, h, groups = votes.arrays([row], [pred])
        self.assertEqual(h[0], 2 / 3)
        self.assertEqual(z[0], 1.)
        self.assertEqual(groups[0], "one")
        with self.assertRaises(ValueError):
            votes.arrays([row], [dict(pred, group_id="two")])

    def test_selection_tie_gets_fractional_weight(self):
        z = np.array([1., 1., 1., 0., 0., 0., 0., 0.])
        h = np.array([.2, .6, 1., .2, .2, .2, .2, .2])
        mapping = {f"{target}_{kind}": [1., 0.] for target in ("majority", "vote")
                   for kind in ("temperature", "platt")}
        s = votes.summaries(z, h, np.arange(len(z)), mapping)
        self.assertEqual(s["top_count"], 2)
        self.assertAlmostEqual(s["top_share"], .6)
        self.assertEqual(s["vote_minus_majority_temperature"]["vote_ce"], [0., 0., 0.])
