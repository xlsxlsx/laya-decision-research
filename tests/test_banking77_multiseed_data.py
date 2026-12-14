"""Audit paired candidate construction before expensive replication training."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_banking77_multiseed import SEEDS  # noqa: E402
from train_banking77_continuation import sha256_file  # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


@unittest.skipUnless(
    (ROOT / "reports" / "banking77_multiseed").is_dir(),
    "Requires the four BANKING77 multiseed manifests and their processed data",
)
class MultiseedDataTests(unittest.TestCase):
    def test_all_seed_pairs_preserve_cases_gold_slots_and_rival_sets(self):
        original = [row for row in read_jsonl(ROOT / "data" / "processed" /
                                              "banking77_candidate8.jsonl")
                    if row["split"] == "train"]
        mined = read_jsonl(ROOT / "data" / "processed" / "banking77_hard7_train.jsonl")
        self.assertEqual(len(original), 6993)
        for seed in SEEDS:
            manifest = json.loads((ROOT / "reports" / "banking77_multiseed" /
                                   f"seed_{seed}_data.json").read_text(encoding="utf-8"))
            data = {}
            for arm in ("control", "hard"):
                path = ROOT / manifest[arm]["path"]
                self.assertEqual(sha256_file(path), manifest[arm]["sha256"])
                data[arm] = read_jsonl(path)
                self.assertEqual(len(data[arm]), len(original))
            for base, ranked, control, hard in zip(original, mined,
                                                   data["control"], data["hard"]):
                self.assertEqual(base["source_id"], control["source_id"])
                self.assertEqual(base["source_id"], hard["source_id"])
                self.assertEqual(base["gold_intent"], control["gold_intent"])
                self.assertEqual(base["gold_intent"], hard["gold_intent"])
                gold = base["gold_intent"]
                position = base["candidate_intents"].index(gold)
                self.assertEqual(control["candidate_intents"].index(gold), position)
                self.assertEqual(hard["candidate_intents"].index(gold), position)
                self.assertEqual(set(control["candidate_intents"]), set(base["candidate_intents"]))
                rivals = [label for label in ranked["retrieval_ranked_intents"]
                          if label != gold][:7]
                self.assertEqual(set(hard["candidate_intents"]), {gold, *rivals})


if __name__ == "__main__":
    unittest.main()
