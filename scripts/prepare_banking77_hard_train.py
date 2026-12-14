"""Freeze train-only hard alternatives for a controlled BANKING77 continuation."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from retrieve_banking77_candidates import (SELECTION, SOURCE, load_data,
                                           rank_intents, sha256_file)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "processed" / "banking77_hard7_train.jsonl"
MANIFEST = ROOT / "reports" / "banking77_hard7_train_manifest.json"
SEED = "banking77-hard7-v1"


def make_hard_rows(train: list[dict], ranked: list[list[str]], categories: list[str]) -> list[dict]:
    if len(train) != len(ranked):
        raise ValueError("Training/ranking length mismatch")
    output = []
    for row, top8 in zip(train, ranked):
        gold = row["gold_intent"]
        rivals = [label for label in top8 if label != gold][:7]
        if len(rivals) != 7 or gold in rivals:
            raise ValueError(f"Invalid hard rivals: {row['id']}")
        intents = [gold, *rivals]
        random.Random(f"{SEED}:{row['source_id']}").shuffle(intents)
        criteria = {f"i{categories.index(label):02d}":
                    label.casefold().replace("_", " ").replace("?", "")
                    for label in intents}
        hard = dict(row)
        hard.update({"task": "banking77_hard7", "criteria": criteria,
                     "candidate_intents": intents,
                     "gold": f"i{categories.index(gold):02d}",
                     "retrieval_ranked_intents": top8})
        if list(criteria).count(hard["gold"]) != 1:
            raise AssertionError("Gold intent not uniquely present")
        output.append(hard)
    return output


def main() -> None:
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    if sha256_file(SOURCE) != selection["source_data_sha256"]:
        raise ValueError("Frozen BANKING77 data changed")
    train, _, _, categories, _ = load_data()
    ranked, index_info = rank_intents(train, train, categories, **selection["selected"])
    rows = make_hard_rows(train, ranked, categories)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "dataset": "BANKING77", "training_cases": len(rows),
        "source_data_sha256": sha256_file(SOURCE),
        "retriever_selection_sha256": sha256_file(SELECTION),
        "selected_retriever": selection["selected"],
        "candidate_rule": "gold intent plus seven highest-ranked other intents",
        "candidate_order_seed": SEED,
        "test_or_calibration_used": False,
        "train_data_sha256": sha256_file(OUTPUT),
        "index_info": index_info,
    }
    if MANIFEST.exists() and json.loads(MANIFEST.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Frozen hard training manifest differs")
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    print(json.dumps({"count": len(rows), "sha256": manifest["train_data_sha256"],
                      "path": str(OUTPUT)}, indent=2))


if __name__ == "__main__":
    main()
