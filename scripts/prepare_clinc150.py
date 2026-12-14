"""Freeze audited CLINC150 data and train-only-retrieved Top-8 candidate files.

No model inference is performed. The retrieval configuration is transferred from
BANKING77, not selected on CLINC150 test. Gold enters training alternatives only;
evaluation alternatives never insert a missing gold intent.
"""

from __future__ import annotations

import json
import random
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from retrieve_banking77_candidates import rank_intents, sha256_file

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "source" / "clinc150-upstream"
SOURCE_FILE = SOURCE / "data" / "data_full.json"
COMMIT = "828f8093932c8fe6ca7936c3d2e52903b1c523de"
OUT = ROOT / "data" / "processed"
MANIFEST = ROOT / "reports" / "clinc150_manifest.json"
PROTOCOL = ROOT / "docs" / "clinc150_experiment_protocol.md"
SPLIT_SEED = 20261115
INSTRUCTIONS = "Select the supported assistant intent that best matches the user's message."
CONFIG = {"analyzer": "char", "method": "centroid"}


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    if path.exists() and path.read_text(encoding="utf-8") != content:
        raise ValueError(f"Frozen file differs: {path}")
    path.write_text(content, encoding="utf-8", newline="\n")


def options(intents: list[str], labels: list[str]) -> dict:
    return {f"i{labels.index(label):03d}": label.replace("_", " ") for label in intents}


def train_candidates(row: dict, labels: list[str], ranked: list[str] | None = None) -> dict:
    gold = row["gold_intent"]
    rng = random.Random(f"clinc150-random8-v1:{row['source_id']}")
    random_intents = [gold, *rng.sample([label for label in labels if label != gold], 7)]
    rng.shuffle(random_intents)
    if ranked is None:
        intents = random_intents
    else:
        rivals = [label for label in ranked if label != gold][:7]
        random.Random(f"clinc150-hard8-v1:{row['source_id']}").shuffle(rivals)
        intents = rivals[:]
        intents.insert(random_intents.index(gold), gold)
    result = dict(row, task="clinc150_train8", type="choice", instructions=INSTRUCTIONS,
                  criteria=options(intents, labels), candidate_intents=intents,
                  gold=f"i{labels.index(gold):03d}")
    if ranked is not None:
        result["retrieval_ranked_intents"] = ranked
    return result


def eval_candidates(row: dict, ranked: list[str], labels: list[str]) -> dict:
    # No gold label is read before ranking or ordering candidates.
    intents = ranked[:]
    random.Random(f"clinc150-retrieved8-v1:{row['source_id']}").shuffle(intents)
    result = {key: row[key] for key in ("id", "source_id", "source_index", "split", "state")}
    result.update(task="clinc150_retrieved8", type="choice", instructions=INSTRUCTIONS,
                  criteria=options(intents, labels), candidate_intents=intents,
                  retrieval_ranked_intents=ranked)
    result.update(gold_intent=row["gold_intent"], retrieval_hit=row["gold_intent"] in ranked)
    return result


def main() -> None:
    if not PROTOCOL.exists():
        raise ValueError("Freeze CLINC150 protocol before candidate generation")
    actual_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SOURCE,
                                           text=True).strip()
    if actual_commit != COMMIT:
        raise ValueError("Official source commit changed")
    data = json.loads(SOURCE_FILE.read_text(encoding="utf-8"))
    if {name: len(rows) for name, rows in data.items()} != {
            "train": 15000, "val": 3000, "test": 4500,
            "oos_train": 100, "oos_val": 100, "oos_test": 1000}:
        raise ValueError("Official full split sizes changed")
    labels = sorted({label for _, label in data["train"]})
    if len(labels) != 150:
        raise ValueError("Expected 150 in-scope intents")
    domains = json.loads((SOURCE / "data" / "domains.json").read_text(encoding="utf-8"))
    domain_by_label = {label: domain for domain, intents in domains.items() for label in intents}
    if set(domain_by_label) != set(labels):
        raise ValueError("Official domains and intent inventory differ")
    split_rows = {}
    removed = []
    seen = {}
    for source_split, split in (("test", "test"), ("val", "validation"), ("train", "train")):
        rows = []
        for index, (text, label) in enumerate(data[source_split]):
            key = normalized(text)
            row = {"id": f"clinc150:{source_split}:{index:05d}",
                   "source_id": f"clinc150:{source_split}:{index:05d}",
                   "source_split": source_split, "source_index": index,
                   "split": split, "state": text, "gold_intent": label,
                   "domain": domain_by_label[label]}
            if key in seen and split != "test":
                removed.append({"removed_source_id": row["source_id"], "removed_label": label,
                                "retained_source_id": seen[key]["source_id"],
                                "retained_label": seen[key]["gold_intent"],
                                "label_conflict": label != seen[key]["gold_intent"]})
                continue
            seen.setdefault(key, row)
            rows.append(row)
        split_rows[split] = rows
    calibration = []
    train = []
    by_label = defaultdict(list)
    for row in split_rows["train"]:
        by_label[row["gold_intent"]].append(row)
    for label in labels:
        group = by_label[label][:]
        random.Random(f"clinc150-calibration:{SPLIT_SEED}:{label}").shuffle(group)
        calibration.extend(dict(row, split="calibration") for row in group[:10])
        train.extend(group[10:])
    train.sort(key=lambda row: row["source_index"])
    calibration.sort(key=lambda row: row["source_index"])
    split_rows["train"] = train
    split_rows["calibration"] = calibration
    oos = []
    for source_split, split in (("oos_train", "train"), ("oos_val", "validation"),
                                ("oos_test", "test")):
        for index, (text, label) in enumerate(data[source_split]):
            if label != "oos":
                raise ValueError("Unexpected out-of-scope label")
            oos.append({"id": f"clinc150:{source_split}:{index:05d}",
                        "source_id": f"clinc150:{source_split}:{index:05d}",
                        "source_split": source_split, "source_index": index,
                        "split": split, "state": text, "gold_intent": "oos"})
    group_sets = {split: {normalized(row["state"]) for row in rows}
                  for split, rows in split_rows.items()}
    for a in group_sets:
        for b in group_sets:
            if a < b and group_sets[a] & group_sets[b]:
                raise ValueError(f"Exact overlap {a}/{b}")
    files = {}

    def emit(name: str, rows: list[dict]) -> None:
        path = OUT / f"clinc150_{name}.jsonl"
        write_jsonl(path, rows)
        files[name] = {"path": str(path.relative_to(ROOT)).replace("\\", "/"),
                       "count": len(rows), "sha256": sha256_file(path)}

    emit("cases", [row for split in ("train", "validation", "calibration", "test")
                    for row in split_rows[split]])
    emit("oos", oos)
    emit("train_random8", [train_candidates(row, labels) for row in train])
    train_ranked, index_info = rank_intents(train, train, labels, **CONFIG)
    emit("train_hard8", [train_candidates(row, labels, ranked)
                         for row, ranked in zip(train, train_ranked)])
    retrieval = {}
    for split in ("validation", "calibration", "test"):
        rows = split_rows[split]
        ranked, current_info = rank_intents(train, rows, labels, **CONFIG)
        if current_info != index_info:
            raise ValueError("Index changed between splits")
        candidates = [eval_candidates(row, ranks, labels) for row, ranks in zip(rows, ranked)]
        emit(f"retrieved8_{split}", candidates)
        hits = sum(row["retrieval_hit"] for row in candidates)
        retrieval[split] = {"count": len(rows), "hits": hits,
                            "recall_at_8": hits / len(rows)}
    categories_path = OUT / "clinc150_categories.json"
    categories_text = json.dumps(labels, ensure_ascii=False, indent=2) + "\n"
    if categories_path.exists() and categories_path.read_text(encoding="utf-8") != categories_text:
        raise ValueError("Frozen categories changed")
    categories_path.write_text(categories_text, encoding="utf-8", newline="\n")
    manifest = {
        "dataset": "CLINC150 full", "source": "https://github.com/clinc/oos-eval",
        "source_commit": COMMIT, "license": "CC BY 3.0",
        "source_sha256": {str(path.relative_to(SOURCE)).replace("\\", "/"): sha256_file(path)
                          for path in (SOURCE_FILE, SOURCE / "data" / "domains.json", SOURCE / "LICENSE")},
        "protocol_sha256": sha256_file(PROTOCOL), "split_seed": SPLIT_SEED,
        "in_scope_counts": {split: len(rows) for split, rows in split_rows.items()},
        "oos_counts": dict(Counter(row["split"] for row in oos)),
        "exact_overlap_policy": "test then validation then train; normalized casefold whitespace",
        "removed_exact_duplicates": removed,
        "test_internal_duplicate_count": len(split_rows["test"]) - len(group_sets["test"]),
        "calibration_cases_per_intent": 10,
        "categories_path": str(categories_path.relative_to(ROOT)).replace("\\", "/"),
        "categories_sha256": sha256_file(categories_path),
        "retriever": CONFIG, "retriever_configuration_transferred_from": "BANKING77 frozen char centroid",
        "index_info": index_info, "retrieval_metrics": retrieval,
        "test_labels_used_for_candidates": False,
        "training_gold_positions_aligned": True, "files": files,
    }
    if MANIFEST.exists() and json.loads(MANIFEST.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Frozen CLINC150 manifest changed")
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8", newline="\n")
    print(json.dumps({"counts": manifest["in_scope_counts"], "removed_duplicates": len(removed),
                      "retrieval": retrieval, "manifest": str(MANIFEST)}, indent=2))


if __name__ == "__main__":
    main()
