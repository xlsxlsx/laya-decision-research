"""Freeze and train three matched pairs of binary vote-share continuation models."""

from collections import Counter

import evaluate_goemotions_ambiguity as ambiguity
import prepare_hard_cross_source as external
import run_final_hard_continuation as hard
import run_final_hard_continuation_replication as replicas
import run_final_model_calibration as final
import run_multitask_decisions as study
from run_multitask_replication import read_json

PROTOCOL = study.ROOT / "docs/goemotions_vote_supervision_protocol.md"
REPORTS = study.ROOT / "reports/goemotions_vote_supervision"
ART = study.ROOT / "artifacts/goemotions_vote_supervision"
SEEDS = (hard.SEED, *replicas.SEEDS)


def historical(seed):
    if seed == hard.SEED:
        return hard.PLAN, hard.ART, study.ROOT / "reports/hard_cross_source_results.json"
    return (replicas.REPORTS / f"seed_{seed}_plan.json", replicas.ART / f"seed_{seed}",
            replicas.REPORTS / f"seed_{seed}_results.json")


def freeze(by_id, corpus_hash, parent):
    roles = read_json(final.PLAN)
    ambiguous = read_json(ambiguity.PLAN)
    emotionlines = read_json(external.MANIFEST)
    evaluation = {"calibration": roles["calibration_ids"]["goemotions"],
                  "goemotions": roles["evaluation_ids"]["goemotions"],
                  "tied": [ambiguous["ambiguous_ids"][i] for i in ambiguous["slices"]["tied"]]}
    for domain, count in zip(external.EMOTION_DOMAINS, (632, 652), strict=True):
        evaluation[domain] = [i for i in emotionlines["emotionlines"][domain]["other_roles_difficult_ids"]
                              if ":dev:" in i]
        if len(evaluation[domain]) != count:
            raise ValueError(f"Unexpected independent confirmation set: {domain}")
    if [len(evaluation[key]) for key in ("calibration", "goemotions", "tied")] != [2334, 14315, 179]:
        raise ValueError("GoEmotions membership changed")
    cal_groups = {by_id[i]["group_id"] for i in evaluation["calibration"]}
    test_groups = {by_id[i]["group_id"] for i in evaluation["goemotions"]}
    held_out_groups = cal_groups | test_groups
    if (cal_groups & test_groups or any(by_id[i]["split"] != "calibration" for i in evaluation["calibration"])
            or any(by_id[i]["split"] != "test" for i in evaluation["goemotions"])):
        raise ValueError("GoEmotions evaluation roles overlap or changed")
    parent_hashes = study.model_hashes(parent)
    plans = {}
    for seed in SEEDS:
        old_path, old_run, result_path = historical(seed)
        previous = read_json(old_path)
        result = read_json(result_path)
        old_sha = study.sha256_file(old_path)
        if (old_sha != result["continuation_plan_sha256"] or previous["seed"] != seed
                or previous["identity"]["corpus_sha256"] != corpus_hash
                or previous["identity"]["parent_checkpoint_hashes"] != parent_hashes
                or previous["evaluation_ids"]["goemotions"] != evaluation["goemotions"]):
            raise ValueError("Prior experiment no longer matches its registered identity")
        vote_counts = {}
        for arm, ids in previous["train_ids"].items():
            control = study.check_completed(arm, previous, run=old_run, plan_path=old_path)
            if not control or control["checkpoint_hashes"] != result["checkpoint_hashes"][arm]:
                raise ValueError(f"Missing historical control for {seed}/{arm}")
            if any(by_id[i]["split"] != "train" or by_id[i]["group_id"] in held_out_groups for i in ids):
                raise ValueError("Training overlaps evaluation")
            votes = [by_id[i]["human_votes"] for i in ids if by_id[i]["type"] == "noul"]
            vote_counts[arm] = dict(Counter(f"{v['false']}/{v['true']}" for v in votes))
            if len(set(ids)) != 4096 or len(ids) != 4096 or len(votes) != 2048:
                raise ValueError(f"Unexpected training budget for {arm}")
        plan = {"seed": seed, "noul_target": "human_vote_share", "protocol_sha256": study.sha256_file(PROTOCOL),
                "historical_plan_sha256": old_sha, "corpus_sha256": corpus_hash,
                "external_manifest_sha256": study.sha256_file(external.MANIFEST),
                "ambiguity_plan_sha256": study.sha256_file(ambiguity.PLAN),
                "base_model": previous["base_model"], "parent_checkpoint_hashes": parent_hashes,
                "learning_rates": previous["learning_rates"], "optimizer_updates": previous["optimizer_updates"],
                "train_ids": previous["train_ids"], "train_counts": previous["train_counts"],
                "training_votes_false_true": vote_counts, "evaluation_ids": evaluation}
        path = REPORTS / f"seed_{seed}_plan.json"
        final.frozen_json(path, plan)
        plans[seed] = (path, plan)
    return plans


def main():
    _, by_id, corpus_hash = study.read_corpus()
    parent = study.ROOT / read_json(final.SELECTION)["selected_model"]["checkpoint"]
    plans = freeze(by_id, corpus_hash, parent)
    for seed, (path, plan) in plans.items():
        old_path, old_run, _ = historical(seed)
        old_plan = read_json(old_path)
        for arm in hard.ROLES:
            run = ART / f"seed_{seed}"
            print(f"Vote-share training {seed}/{arm}", flush=True)
            study.train_arm(parent, arm, plan, by_id, run=run, plan_path=path, learning_rates=plan["learning_rates"])
            soft = study.check_completed(arm, plan, run=run, plan_path=path)
            control = study.check_completed(arm, old_plan, run=old_run, plan_path=old_path)
            if any(soft[k] != control[k] for k in ("actual_order_sha256", "non_padding_tokens", "tokens_with_padding")):
                raise ValueError(f"Unmatched batch or token budget for {seed}/{arm}")
            study.cleanup_cuda()


if __name__ == "__main__":
    main()
