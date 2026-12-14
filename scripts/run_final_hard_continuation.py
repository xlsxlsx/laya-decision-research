"""Compare a small dose of mined errors with matched ordinary continuation."""

from __future__ import annotations

import argparse
import random
from bisect import bisect_left
from collections import Counter, defaultdict

import run_final_model_calibration as final
import run_multitask_decisions as study
from run_multitask_replication import read_json

PROTOCOL = study.ROOT / "docs/hard_and_cross_source_protocol.md"
SELECTION = final.SELECTION
ART = study.ROOT / "artifacts/final_hard_continuation"
PLAN = study.ROOT / "reports/final_hard_continuation_plan.json"
SEED = 20261213
ROLES = ("ordinary", "hard_mix")
LEARNING_RATES = (1e-5, 4e-5)
REPLACEMENTS = {False: 384, True: 128}


def sample_order(ids, salt):
    return sorted(ids, key=lambda row_id: study.digest([SEED, salt, row_id]))


def stratum(row):
    return row["gold"], row["category"], bisect_left((32, 64, 128), row["state_tokens"])


def qualified(row, parent_groups):
    if row.get("train_pool") != "continuation" or row["split"] != "train" or row["group_id"] in parent_groups:
        return False
    votes = row["human_votes"]
    total = votes["true"] + votes["false"]
    return total >= 3 and 3 * max(votes["true"], votes["false"]) >= 2 * total


def select_arms(candidates, predictions, by_id, parent_ids):
    groups = defaultdict(list)
    for row in candidates:
        groups[stratum(row)].append(row["id"])
    errors = [p for p in predictions if p["prediction"] != p["gold"]]
    errors.sort(key=lambda p: (p["log_probabilities"][int(p["gold"])], p["id"]))
    hard, label_counts = defaultdict(list), Counter()
    for p in errors:
        row_id = p["id"]
        key = stratum(by_id[row_id])
        gold = key[0]
        if label_counts[gold] < REPLACEMENTS[gold] and len(hard[key]) < len(groups[key]) // 2:
            hard[key].append(row_id)
            label_counts[gold] += 1
    if label_counts != REPLACEMENTS:
        raise ValueError(f"Too few training-only model errors: {label_counts}")
    controls, difficult = [], []
    for key, assigned in sorted(hard.items()):
        remainder = set(groups[key]) - set(assigned)
        controls.extend(sample_order(remainder, "ordinary")[:len(assigned)])
        difficult.extend(assigned)
    if [stratum(by_id[x]) for x in controls] != [stratum(by_id[x]) for x in difficult]:
        raise ValueError("Replacements do not match strata")
    if set(controls) & set(difficult):
        raise ValueError("Replacement groups overlap")

    unused = set(row["id"] for row in candidates) - set(controls) - set(difficult)
    common = []
    for label, count in ((False, 1152), (True, 384)):
        ids = sample_order((row_id for row_id in unused if by_id[row_id]["gold"] is label), "common-noul")
        common.extend(ids[:count])
    for dataset, count in (("banking77", 512), ("clinc150", 512), ("helpsteer2", 1024)):
        ids = sample_order((row_id for row_id in parent_ids if by_id[row_id]["dataset"] == dataset), "common-native")
        common.extend(ids[:count])

    positions = list(range(len(common) + len(difficult)))
    random.Random(SEED).shuffle(positions)
    arms = {}
    for mode, replacements in zip(ROLES, (controls, difficult), strict=True):
        rows = common + replacements
        arms[mode] = [rows[i] for i in positions]
        if len(arms[mode]) != 4096 or len(set(arms[mode])) != 4096:
            raise ValueError("Wrong continuation budget")
        if any(by_id[row_id]["split"] != "train" for row_id in arms[mode]):
            raise ValueError("Nontraining sample included in continuation")
    return arms, dict(zip(ROLES, (controls, difficult), strict=True)), common


def make_plan(data, by_id, corpus_hash, parent, selection):
    prior = read_json(study.PLAN)
    if selection["selected_seed"] != prior["seed"] or prior["corpus_sha256"] != corpus_hash:
        raise ValueError("The frozen winning checkpoint or corpus differs")
    parent_ids = prior["train_ids"]["mixed"]
    parent_groups = {by_id[x]["group_id"] for x in parent_ids}
    candidates = [row for row in data if qualified(row, parent_groups)]
    identity = {"protocol_sha256": study.sha256_file(PROTOCOL), "selection_sha256": study.sha256_file(SELECTION),
                "parent_checkpoint_hashes": study.model_hashes(parent), "corpus_sha256": corpus_hash}
    if identity["parent_checkpoint_hashes"] != selection["selected_model"]["checkpoint_hashes"]:
        raise ValueError("Starting model changed")
    if PLAN.exists():
        plan = read_json(PLAN)
        if plan["identity"] != identity:
            raise ValueError("Frozen hard continuation plan changed")
        return plan

    agent = study.load_agent(parent)
    predictions, checksum = study.eval_cell(agent, candidates, study.encode(agent, candidates), "mining_model",
                                            "noul_training_pool", identity, run=ART)
    del agent
    study.cleanup_cuda()
    arms, replacements, shared = select_arms(candidates, predictions, by_id, parent_ids)
    scores = {p["id"]: p for p in predictions}
    info = {mode: {"starting_errors": sum(scores[x]["prediction"] != by_id[x]["gold"] for x in ids),
                   "mining_nll_mean": sum(-scores[x]["log_probabilities"][int(by_id[x]["gold"])] for x in ids) / len(ids)}
            for mode, ids in replacements.items()}
    plan = {"identity": identity, "base_model": {"model_sha256": identity["parent_checkpoint_hashes"]["model.safetensors"]},
            "seed": SEED, "optimizer_updates": 128, "learning_rates": list(LEARNING_RATES),
            "train_ids": arms, "train_counts": {mode: dict(Counter(by_id[x]["dataset"] for x in ids))
                                                 for mode, ids in arms.items()},
            "mining_predictions_sha256": checksum, "eligible_training_candidates": len(candidates),
            "shared_training_ids": shared, "replacements": replacements, "replacement_diagnostics": info,
            "evaluation_ids": prior["evaluation_ids"]}
    final.frozen_json(PLAN, plan)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    data, by_id, corpus_hash = study.read_corpus()
    selection = read_json(SELECTION)
    parent = study.ROOT / selection["selected_model"]["checkpoint"]
    plan = make_plan(data, by_id, corpus_hash, parent, selection)
    print(f"Frozen {plan['eligible_training_candidates']} training-only mining candidates and both arms", flush=True)
    for mode in ROLES:
        study.train_arm(parent, mode, plan, by_id, run=ART, plan_path=PLAN, learning_rates=LEARNING_RATES)
        study.cleanup_cuda()


if __name__ == "__main__":
    main()
