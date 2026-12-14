"""Build a bounded multi-task corpus from approved, frozen benchmark inputs."""

from __future__ import annotations

import json
from collections import Counter, defaultdict

from laya_research.core import read_jsonl, write_json, write_jsonl

from prepare_goemotions_noul import DATA, MANIFEST, ROOT, normalized, relative, sha256_file, stable_key

PROCESSED = ROOT / "data/processed"
OUTPUT = PROCESSED / "expanded_decision_corpus.jsonl"
SUMMARY = ROOT / "reports/expanded_decision_corpus_manifest.json"
LIMIT = 100_000
SPLIT_PRIORITY = {"test": 0, "confirmation": 1, "calibration": 2, "validation": 3, "train": 4}


def choice(row, dataset):
    candidates = row["candidate_intents"]
    descriptions = list(row["criteria"].values())
    if len(candidates) != 8 or len(set(candidates)) != 8:
        raise ValueError(f"Invalid frozen candidate slate: {row['id']}")
    hit = row["gold_intent"] in candidates
    if (row["split"] == "train" and not hit) or row.get("retrieval_hit", hit) != hit:
        raise ValueError(f"Invalid gold coverage flag: {row['id']}")
    return {
        "dataset": dataset, "id": row["id"], "source_id": row["source_id"], "group_id": row["source_id"],
        "task": f"{dataset}_intent", "type": "choice", "split": row["split"], "state": row["state"],
        "instructions": row["instructions"], "gold": row["gold_intent"],
        "options": [{"label": label, "description": description}
                    for label, description in zip(candidates, descriptions, strict=True)],
        "options_origin": "gold_plus_distractors" if row["split"] == "train" else "frozen_retrieved8",
        "candidate_contains_gold": hit,
    }


def score(row, confirmation, retained):
    split = row["split"]
    if split == "calibration":
        if row["id"] in confirmation:
            split = "confirmation"
        elif row["id"] not in retained:
            raise ValueError(f"Unmapped original calibration row: {row['id']}")
    question = row["question"]
    return {
        "dataset": "helpsteer2", "id": row["id"], "source_id": row["source_id"],
        "group_id": f'helpsteer2:{row["prompt_group_id"]}', "task": "helpsteer2_helpfulness", "type": "score",
        "split": split, "state": row["state"], "instructions": question["instructions"],
        "gold": row["target_score"], "options": question["criteria"],
    }


def noul(row):
    return {**row, "dataset": "goemotions", "group_id": f'goemotions:{row["thread_id"]}',
            "options": [False, True]}


def load_corpus_inputs():
    paths = {name: PROCESSED / f"{name}.jsonl" for name in (
        "banking77_candidate8", "clinc150_train_random8", "helpsteer2_helpfulness",
        "helpsteer2_ordinal_confirmation", "helpsteer2_ordinal_calibration_retained",
    )}
    for dataset in ("banking77", "clinc150"):
        for split in ("validation", "calibration", "test"):
            name = f"{dataset}_retrieved8_{split}"
            paths[name] = PROCESSED / f"{name}.jsonl"
    inputs = {key: read_jsonl(path) for key, path in paths.items()}
    ordinal_manifest = json.loads((ROOT / "reports/helpsteer2_ordinal_manifest.json").read_text(encoding="utf-8"))
    for role, key in (("train", "helpsteer2_helpfulness"), ("confirmation", "helpsteer2_ordinal_confirmation"),
                      ("retained_calibration", "helpsteer2_ordinal_calibration_retained")):
        if sha256_file(paths[key]) != ordinal_manifest["files"][role]["sha256"]:
            raise ValueError(f"HelpSteer2 {role} file differs from the frozen manifest")
    ge_manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if sha256_file(DATA) != ge_manifest["files"][relative(DATA)]:
        raise ValueError("GoEmotions data differs from the frozen manifest")

    banking_train = [row for row in inputs["banking77_candidate8"] if row["split"] == "train"]
    records = [choice(row, "banking77") for row in banking_train]
    records.extend(choice(row, "clinc150") for row in inputs["clinc150_train_random8"])
    for dataset in ("banking77", "clinc150"):
        for split in ("validation", "calibration", "test"):
            records.extend(choice(row, dataset) for row in inputs[f"{dataset}_retrieved8_{split}"])
    confirmation = {row["id"] for row in inputs["helpsteer2_ordinal_confirmation"]}
    retained = {row["id"] for row in inputs["helpsteer2_ordinal_calibration_retained"]}
    old_calibration = {row["id"] for row in inputs["helpsteer2_helpfulness"] if row["split"] == "calibration"}
    if confirmation & retained or confirmation | retained != old_calibration:
        raise ValueError("HelpSteer2 confirmation and retained calibration are not the frozen partition")
    records.extend(score(row, confirmation, retained) for row in inputs["helpsteer2_helpfulness"])
    records.extend(noul(row) for row in read_jsonl(DATA))
    return records, [*paths.values(), DATA]


def protected_continuation():
    path = ROOT / "reports/goemotions_noul_continuation_plan.json"
    plan = json.loads(path.read_text(encoding="utf-8"))
    ids = set()
    inputs = [path]
    for arm, filename in plan["paths"].items():
        source = ROOT / filename
        if sha256_file(source) != plan["files"][arm]:
            raise ValueError(f"Continuation {arm} set changed")
        ids.update(row["id"] for row in read_jsonl(source))
        inputs.append(source)
    return ids, inputs


def build(records, continuation_ids):
    kept = {}
    dropped = Counter()
    for row in sorted(records, key=lambda item: (SPLIT_PRIORITY[item["split"]], item["dataset"], item["id"])):
        key = normalized(row["state"])
        if key in kept:
            dropped[f'{row["dataset"]}/{row["split"]}'] += 1
        else:
            kept[key] = row

    excess = max(0, len(kept) - LIMIT)
    reservoir = sorted((key for key, row in kept.items()
                        if row.get("train_pool") == "continuation" and row["id"] not in continuation_ids),
                       key=lambda key: stable_key("expansion-cap", kept[key]["id"]))
    if excess > len(reservoir):
        raise ValueError("Cannot apply release cap without dropping an active training or evaluation case")
    for key in reservoir[:excess]:
        del kept[key]
    rows = sorted(kept.values(), key=lambda row: (row["dataset"], row["id"]))
    groups = defaultdict(set)
    for row in rows:
        groups[row["group_id"]].add(row["split"])
    if any(len(splits) != 1 for splits in groups.values()) or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Expanded corpus contains a split leak or duplicate decision ID")
    return rows, dropped, excess, groups


def main():
    records, inputs = load_corpus_inputs()
    continuation_ids, continuation_inputs = protected_continuation()
    rows, duplicates, capped, groups = build(records, continuation_ids)
    source_hashes = {relative(path): sha256_file(path) for path in inputs + continuation_inputs}
    if SUMMARY.exists():
        previous = json.loads(SUMMARY.read_text(encoding="utf-8"))
        if previous["sources_sha256"] != source_hashes or previous["corpus_sha256"] != sha256_file(OUTPUT):
            raise ValueError("Frozen expanded corpus identity changed")
    else:
        write_jsonl(OUTPUT, rows)
    count_by_dataset_and_split = Counter(f'{row["dataset"]}/{row["split"]}' for row in rows)
    manifest = {
        "corpus": relative(OUTPUT), "corpus_sha256": sha256_file(OUTPUT), "source_decisions_before_filters": len(records),
        "decisions": len(rows), "unique_source_cases": len({row["source_id"] for row in rows}),
        "independent_split_groups": len(groups), "counts_by_type": dict(Counter(row["type"] for row in rows)),
        "counts_by_split": dict(Counter(row["split"] for row in rows)),
        "counts_by_dataset_and_split": dict(sorted(count_by_dataset_and_split.items())),
        "normalized_text_duplicates_removed": dict(sorted(duplicates.items())),
        "unused_noul_train_rows_removed_at_release_cap": capped,
        "known_continuation_rows_kept": len(continuation_ids & {row["id"] for row in rows}),
        "human_disagreement_goemotions_test_count": sum(row["dataset"] == "goemotions" and row["split"] == "test" and
                                                        row["category"] == "difficult" for row in rows),
        "choice_evaluation_gold_outside_candidates": sum(row["type"] == "choice" and not row["candidate_contains_gold"]
                                                         for row in rows),
        "duplicate_policy": "One normalized text per release. Preserve test, confirmation, calibration and validation before train.",
        "sources_sha256": source_hashes,
    }
    if SUMMARY.exists() and manifest != previous:
        raise ValueError("Recomputed expanded corpus manifest differs")
    if not SUMMARY.exists():
        write_json(SUMMARY, manifest)
    print(json.dumps({key: value for key, value in manifest.items() if key != "sources_sha256"},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
