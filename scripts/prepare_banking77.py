"""Audit BANKING77 and freeze a reproducible eight-candidate routing task."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "source" / "banking77-upstream" / "banking_data"
OUTPUT = ROOT / "data" / "processed" / "banking77_candidate8.jsonl"
MANIFEST = ROOT / "reports" / "banking77_candidate8_manifest.json"
SEED = 20260924
N_OPTIONS = 8
DATA_COMMIT = "57ec275d8078af65b7731c2a98be812d844a6d6b"
MODEL_REVISION = "55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized_text(text: str) -> str:
    return " ".join(text.casefold().split())


def read_source(split: str) -> list[dict]:
    with (SOURCE / f"{split}.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if any(set(row) != {"text", "category"} or not row["text"].strip() for row in rows):
        raise ValueError(f"Invalid {split} CSV schema or empty text")
    return rows


def make_decision(source_split: str, source_index: int, row: dict, split: str,
                  categories: list[str]) -> dict:
    source_id = f"banking77:{source_split}:{source_index:05d}"
    gold = row["category"]
    if gold not in categories:
        raise ValueError(f"Unknown intent: {gold}")
    rng = random.Random(f"{SEED}:{source_id}")
    distractors = rng.sample([name for name in categories if name != gold], N_OPTIONS - 1)
    candidates = [gold, *distractors]
    rng.shuffle(candidates)
    criteria = {f"i{categories.index(name):02d}": name.casefold().replace("_", " ").replace("?", "")
                for name in candidates}
    gold_key = f"i{categories.index(gold):02d}"
    return {
        "id": source_id + ":candidate8",
        "source_id": source_id,
        "source_split": source_split,
        "source_index": source_index,
        "split": split,
        "task": "banking77_candidate8",
        "type": "choice",
        "state": row["text"],
        "instructions": "Select the banking support intent that best matches the customer's message.",
        "criteria": criteria,
        "gold": gold_key,
        "gold_intent": gold,
        "candidate_intents": candidates,
        "category": "normal",
    }


def main() -> None:
    categories = json.loads((SOURCE / "categories.json").read_text(encoding="utf-8"))
    if len(categories) != 77 or len(set(categories)) != 77:
        raise ValueError("Expected 77 unique intent labels")
    train = read_source("train")
    test = read_source("test")
    if len(train) != 10003 or len(test) != 3080:
        raise ValueError("Unexpected official split sizes")
    if set(row["category"] for row in train) != set(categories):
        raise ValueError("Train labels differ from categories.json")
    if set(row["category"] for row in test) != set(categories):
        raise ValueError("Test labels differ from categories.json")

    test_texts = {normalized_text(row["text"]) for row in test}
    seen_train = set()
    cross_test = []
    duplicate_train = []
    usable = defaultdict(list)
    for index, row in enumerate(train):
        key = normalized_text(row["text"])
        if key in test_texts:
            cross_test.append(index)
        elif key in seen_train:
            duplicate_train.append(index)
        else:
            seen_train.add(key)
            usable[row["category"]].append(index)
    duplicate_test = len(test) - len(test_texts)
    if len(cross_test) != 7 or len(duplicate_train) != 4 or duplicate_test != 1:
        raise ValueError("Source duplicate audit changed; inspect before freezing a split")

    split_indices = {"train": [], "validation": [], "calibration": []}
    for label in categories:
        indices = usable[label][:]
        random.Random(f"{SEED}:split:{label}").shuffle(indices)
        n_train = round(len(indices) * 0.7)
        n_validation = round(len(indices) * 0.2)
        split_indices["train"].extend(indices[:n_train])
        split_indices["validation"].extend(indices[n_train:n_train + n_validation])
        split_indices["calibration"].extend(indices[n_train + n_validation:])
    for indices in split_indices.values():
        indices.sort()

    decisions = []
    for split in ("train", "validation", "calibration"):
        decisions.extend(make_decision("train", i, train[i], split, categories)
                         for i in split_indices[split])
    decisions.extend(make_decision("test", i, row, "test", categories)
                     for i, row in enumerate(test))
    if len(decisions) != len(train) - len(cross_test) - len(duplicate_train) + len(test):
        raise AssertionError("Decision count mismatch")
    if any(len(row["criteria"]) != N_OPTIONS or row["gold"] not in row["criteria"]
           for row in decisions):
        raise AssertionError("Invalid candidate set")

    manifest = {
        "dataset": "BANKING77",
        "source": "https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data",
        "source_commit": DATA_COMMIT,
        "license": "CC BY 4.0",
        "source_sha256": {name: sha256_file(SOURCE / name)
                          for name in ("categories.json", "train.csv", "test.csv")},
        "model_revision_for_baseline": MODEL_REVISION,
        "seed": SEED,
        "task": "oracle eight-candidate intent routing; gold plus seven uniformly sampled distractors",
        "limitation": "candidate set contains the gold by construction; not full 77-way classification",
        "source_counts": {"train": len(train), "test": len(test)},
        "duplicate_audit": {
            "train_internal_removed_indices": duplicate_train,
            "train_test_overlap_removed_train_indices": cross_test,
            "test_internal_duplicate_count_retained": duplicate_test,
            "normalization": "casefold, trim, collapse whitespace",
        },
        "split_method": "stratified by original intent; 70/20/10 of deduplicated official train; official test unchanged",
        "split_indices": split_indices,
        "split_counts": dict(Counter(row["split"] for row in decisions)),
        "gold_position_counts": {
            split: {str(position): count for position, count in sorted(Counter(
                list(row["criteria"]).index(row["gold"])
                for row in decisions if row["split"] == split).items())}
            for split in ("train", "validation", "calibration", "test")
        },
        "label_counts": {
            split: dict(sorted(Counter(row["gold_intent"] for row in decisions
                                       if row["split"] == split).items()))
            for split in ("train", "validation", "calibration", "test")
        },
    }
    if MANIFEST.exists() and json.loads(MANIFEST.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Existing frozen manifest differs")
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="\n") as stream:
        for row in decisions:
            # Option insertion order is part of the experiment. Sorting nested JSON keys here
            # would move the choices while leaving candidate_intents in their original order.
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"manifest": str(MANIFEST), "data": str(OUTPUT),
                      "splits": manifest["split_counts"],
                      "duplicate_audit": manifest["duplicate_audit"]}, indent=2))


if __name__ == "__main__":
    main()
