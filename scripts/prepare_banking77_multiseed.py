"""Freeze four paired BANKING77 training datasets with aligned gold positions."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from prepare_banking77_hard_train import MANIFEST as HARD_MANIFEST
from prepare_banking77_hard_train import OUTPUT as HARD_DATA
from train_banking77 import read_frozen
from train_banking77_continuation import ROOT, sha256_file

SEEDS = (20261011, 20261012, 20261013, 20261014)
OUT_DIR = ROOT / "data" / "processed" / "banking77_multiseed"
REPORT_DIR = ROOT / "reports" / "banking77_multiseed"
CATEGORIES = ROOT / "data" / "source" / "banking77-upstream" / "banking_data" / "categories.json"


def reorder(row: dict, rivals: list[str], categories: list[str], seed: int,
            arm: str) -> dict:
    gold = row["gold_intent"]
    position = row["candidate_intents"].index(gold)
    if len(rivals) != 7 or gold in rivals or len(set(rivals)) != 7:
        raise ValueError(f"Invalid rivals for {row['id']}")
    rivals = rivals[:]
    random.Random(f"banking77-paired-v1:{seed}:{row['source_id']}:{arm}").shuffle(rivals)
    intents = rivals[:]
    intents.insert(position, gold)
    criteria = {f"i{categories.index(label):02d}":
                label.casefold().replace("_", " ").replace("?", "")
                for label in intents}
    result = dict(row)
    result.update({"task": f"banking77_multiseed_{arm}", "criteria": criteria,
                   "candidate_intents": intents, "gold": f"i{categories.index(gold):02d}"})
    if intents.index(gold) != position or list(criteria)[position] != result["gold"]:
        raise AssertionError("Gold position changed")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    args = parser.parse_args()
    original, _, _, source_sha = read_frozen()
    hard_manifest = json.loads(HARD_MANIFEST.read_text(encoding="utf-8"))
    if sha256_file(HARD_DATA) != hard_manifest["train_data_sha256"]:
        raise ValueError("Frozen train-only hard ranking changed")
    hard = [json.loads(line) for line in HARD_DATA.read_text(encoding="utf-8").splitlines() if line]
    categories = json.loads(CATEGORIES.read_text(encoding="utf-8"))
    if len(original) != len(hard) or any(a["source_id"] != b["source_id"] or
                                         a["gold_intent"] != b["gold_intent"]
                                         for a, b in zip(original, hard)):
        raise ValueError("Original and hard pools are not paired")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    paths = {}
    for arm in ("control", "hard"):
        rows = []
        for base, mined in zip(original, hard):
            if arm == "control":
                rivals = [label for label in base["candidate_intents"]
                          if label != base["gold_intent"]]
            else:
                rivals = [label for label in mined["retrieval_ranked_intents"]
                          if label != base["gold_intent"]][:7]
            rows.append(reorder(base, rivals, categories, args.seed, arm))
        path = OUT_DIR / f"seed_{args.seed}_{arm}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        paths[arm] = {"path": str(path.relative_to(ROOT)).replace("\\", "/"),
                      "sha256": sha256_file(path)}
    manifest = {
        "seed": args.seed, "train_cases": len(original),
        "source_data_sha256": source_sha,
        "hard_rankings_sha256": hard_manifest["train_data_sha256"],
        "retriever_selection_sha256": hard_manifest["retriever_selection_sha256"],
        "candidate_rule": "same gold slot; seven original random or seven nearest other intents",
        "per_seed_rival_order": "banking77-paired-v1",
        "control": paths["control"], "hard": paths["hard"],
        "test_or_calibration_used": False,
    }
    manifest_path = REPORT_DIR / f"seed_{args.seed}_data.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Existing multiseed data manifest differs")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    print(json.dumps({"seed": args.seed, "count": len(original),
                      "control_sha256": paths["control"]["sha256"],
                      "hard_sha256": paths["hard"]["sha256"]}), flush=True)


if __name__ == "__main__":
    main()
