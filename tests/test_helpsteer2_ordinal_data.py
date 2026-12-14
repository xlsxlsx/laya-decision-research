"""Guard the new confirmation role and preserve the original scoring data."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_helpsteer2 import read_frozen, sha256_file  # noqa: E402
from prepare_helpsteer2_ordinal import (MANIFEST, ORIGINAL_MANIFEST, PROTOCOL,
                                       assign_roles, prior_prediction_audit,
                                       read_study_split)  # noqa: E402


@unittest.skipUnless(
    MANIFEST.is_file(),
    "Requires the HelpSteer2 ordinal manifest, processed splits and prior predictions",
)
class OrdinalConfirmationDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.calibration, cls.original = read_frozen("calibration")
        cls.manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

    def test_partition_preserves_all_calibration_cases_and_whole_groups(self):
        confirmation, _ = read_study_split("confirmation")
        retained, _ = read_study_split("retained_calibration")
        self.assertEqual(len(confirmation), 528)
        self.assertEqual(len(retained), 523)
        self.assertEqual({row["id"] for row in confirmation + retained},
                         {row["id"] for row in self.calibration})
        self.assertFalse({row["id"] for row in confirmation} & {row["id"] for row in retained})
        first_groups = {row["prompt_group_id"] for row in confirmation}
        second_groups = {row["prompt_group_id"] for row in retained}
        self.assertEqual(len(first_groups), 323)
        self.assertEqual(len(second_groups), 323)
        self.assertFalse(first_groups & second_groups)
        source = {row["id"]: row for row in self.calibration}
        for row in confirmation + retained:
            self.assertEqual(row["split"], "calibration")
            self.assertEqual({key: value for key, value in row.items() if key != "study_split"},
                             source[row["id"]])

    def test_new_roles_are_disjoint_from_train_validation_and_old_challenge(self):
        groups = {}
        for name in ("train", "validation", "confirmation", "challenge", "retained_calibration"):
            rows, manifest = read_study_split(name)
            self.assertEqual(manifest, self.manifest)
            groups[name] = {row["prompt_group_id"] for row in rows}
        names = list(groups)
        for i, first in enumerate(names):
            for second in names[i + 1:]:
                self.assertFalse(groups[first] & groups[second])

    def test_role_assignment_ignores_labels_and_original_documents_unchanged(self):
        changed = [{**row, "target_score": 4 - row["target_score"],
                    "target_probabilities": [float(i == 4 - row["target_score"]) for i in range(5)]}
                   for row in self.calibration]
        first, second = assign_roles(self.calibration), assign_roles(changed)
        for name in first:
            self.assertEqual([row["id"] for row in first[name]],
                             [row["id"] for row in second[name]])
        self.assertEqual(sha256_file(ORIGINAL_MANIFEST), self.manifest["original_manifest_sha256"])
        self.assertEqual(self.original["data_sha256"], self.manifest["original_data_sha256"])
        self.assertEqual(self.original["protocol_sha256"], self.manifest["original_protocol_sha256"])
        self.assertEqual(sha256_file(PROTOCOL), self.manifest["protocol_sha256"])

    def test_recorded_legacy_predictions_never_used_calibration_cases(self):
        audit = prior_prediction_audit({row["id"] for row in self.calibration},
                                       self.manifest["prior_prediction_audit"]["files"])
        self.assertEqual(audit, self.manifest["prior_prediction_audit"])
        self.assertEqual(audit["calibration_prediction_overlap_count"], 0)


if __name__ == "__main__":
    unittest.main()
