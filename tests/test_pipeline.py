import copy
import contextlib
import io
import math
import tempfile
import unittest
from pathlib import Path

from laya_research.core import (
    fit_temperatures,
    read_jsonl,
    score_rows,
    temperature_scale,
    validate_rows,
)
from laya_research.cli import main
from laya_research.core import write_jsonl
from scripts.create_sample import sample_rows


class PipelineTests(unittest.TestCase):
    def test_sample_data_and_group_leakage(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.jsonl"
            write_jsonl(path, sample_rows())
            rows = read_jsonl(path)
        summary = validate_rows(rows)
        self.assertEqual(summary["records"], 12)
        self.assertEqual(summary["sources"], 4)
        leaked = copy.deepcopy(rows)
        leaked[1]["split"] = "test"
        with self.assertRaisesRegex(ValueError, "leaks across splits"):
            validate_rows(leaked)

    def test_scoring_arithmetic_and_full_class_set(self):
        rows = [
            {"id": "a", "task": "binary", "type": "noul", "category": "normal", "split": "test",
             "gold_index": 0, "probabilities": [0.8, 0.2]},
            {"id": "b", "task": "binary", "type": "noul", "category": "normal", "split": "test",
             "gold_index": 1, "probabilities": [0.6, 0.4]},
        ]
        result = score_rows(rows)
        self.assertAlmostEqual(result["accuracy"], 0.5)
        self.assertAlmostEqual(result["macro_f1"], 1 / 3)
        self.assertAlmostEqual(result["ece_15"], 0.4)
        self.assertAlmostEqual(result["brier_multiclass"], 0.4)
        self.assertAlmostEqual(result["nll"], (-math.log(0.8) - math.log(0.4)) / 2)
        rows[1]["gold_index"] = 0
        self.assertAlmostEqual(score_rows(rows)["macro_f1"], 0.5)

    def test_calibration_split_and_label_invariance(self):
        rows = [{"id": "a", "type": "noul", "split": "test", "gold_index": 0,
                 "probabilities": [0.8, 0.2]}]
        with self.assertRaisesRegex(ValueError, "calibration-split"):
            fit_temperatures(rows)
        before = [0.1, 0.7, 0.2]
        after = temperature_scale(before, 2.0)
        self.assertEqual(max(range(3), key=before.__getitem__),
                         max(range(3), key=after.__getitem__))
        self.assertAlmostEqual(sum(after), 1.0)
        self.assertLess(after[1], before[1])

    def test_compare_refuses_unpaired_results(self):
        row = {"id": "a", "source_id": "one", "task": "binary", "type": "noul",
               "category": "normal", "split": "test", "gold_index": 0,
               "options": ["false", "true"], "probabilities": [0.8, 0.2], "model": "base"}
        changed = dict(row, model="candidate", gold_index=1)
        with tempfile.TemporaryDirectory() as temporary:
            base_path = Path(temporary) / "base.jsonl"
            candidate_path = Path(temporary) / "candidate.jsonl"
            write_jsonl(base_path, [row])
            write_jsonl(candidate_path, [changed])
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(["compare", "--baseline", str(base_path), "--candidate",
                                       str(candidate_path), "--output", str(Path(temporary) / "result.json")]), 2)


if __name__ == "__main__":
    unittest.main()
