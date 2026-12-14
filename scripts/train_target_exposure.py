"""Train nine target-only controls using the actual microbatches of three frozen mixed runs."""

from collections import Counter
from pathlib import Path

import run_final_model_calibration as calibration
import run_multitask_decisions as study
import run_multitask_replication as replica

ROOT = study.ROOT
OUT = ROOT / "reports/target_exposure"
ART = ROOT / "artifacts/target_exposure"
PROTOCOL = ROOT / "docs/target_exposure_protocol.md"
SEEDS = (study.SEED, *replica.SEEDS)


def original_paths(seed):
    if seed == study.SEED:
        return study.PLAN, study.RESULTS
    return (replica.REPORTS / f"seed_{seed}_plan.json", replica.REPORTS / f"seed_{seed}_results.json")


def plan_path(seed):
    return OUT / f"seed_{seed}_plan.json"


def run_path(seed):
    return ART / f"seed_{seed}"


def training_dir(record):
    if (ROOT / "bundle_locations.json").is_file():
        from verify_reproduction_bundle import location
        roots = replica.read_json(ROOT / "bundle_locations.json")["historical_roots"]
        return location(record["checkpoint"], roots).parent
    return (ROOT / record["checkpoint"]).parent


def original_arm(result, arm):
    return training_dir(result["training"][arm])


def verify_training(seed, task, plan):
    record = study.check_completed(task, plan, run=run_path(seed), plan_path=plan_path(seed))
    audit = plan["target_alignment"][task]
    if record is None or any(record[k] != audit[k] for k in audit):
        raise ValueError(f"Observed training exposure differs for {seed}/{task}")
    return record


def freeze_plans(base, identity, by_id, corpus_hash):
    ref = replica.read_json(study.PLAN)
    agent = study.load_agent(base)
    items = study.encode(agent, [by_id[i] for i in ref["train_ids"]["mixed"]])
    del agent
    study.cleanup_cuda()
    eval_cases = [by_id[i] for ids in ref["evaluation_ids"].values() for i in ids]
    eval_groups = {r["group_id"] for r in eval_cases}
    if len(eval_cases) != 22919 or any(r["split"] not in ("test", "confirmation") for r in eval_cases):
        raise ValueError("Historical evaluation membership changed")
    plans = {}
    for seed in SEEDS:
        pp, rp = original_paths(seed)
        old, result = replica.read_json(pp), replica.read_json(rp)
        if (old["seed"] != seed or result["plan_sha256"] != study.sha256_file(pp)
                or old["base_model"] != identity or old["corpus_sha256"] != corpus_hash
                or old["evaluation_ids"] != ref["evaluation_ids"]
                or old["catalog_sha256"] != {k: study.sha256_file(p) for k, p in study.CATALOGS.items()}
                or (old["micro_batch"], old["accumulation"], old["optimizer_updates"]) != (8, 4, 192)):
            raise ValueError(f"Historical inputs differ for seed {seed}")
        previous = result["training"]["mixed"]
        mixed_dir = original_arm(result, "mixed")
        if (replica.read_json(mixed_dir / "training.json") != previous
                or study.model_hashes(mixed_dir / "checkpoint") != result["checkpoint_hashes"]["mixed"]
                or previous["checkpoint_hashes"] != result["checkpoint_hashes"]["mixed"]):
            raise ValueError(f"Mixed checkpoint or training log changed for {seed}")
        raw = old["train_ids"]["mixed"]
        if len(raw) != 6144 or set(raw) != set(items) or any(
                by_id[i]["split"] != "train" or by_id[i]["group_id"] in eval_groups for i in raw):
            raise ValueError("Training membership or group isolation changed")
        actual = list(study.ordered_microbatches(raw, items))
        trace = [i for window in actual for batch in window for i in batch]
        if (study.digest(trace) != previous["actual_order_sha256"]
                or sum(len(items[i]["ids"]) for i in trace) != previous["non_padding_tokens"]):
            raise ValueError(f"Could not reconstruct the historical mixed exposure for {seed}")
        projected, ids, counts, audits = {}, {}, {}, {}
        for task in study.TASKS:
            steps = [[[i for i in batch if by_id[i]["type"] == task] for batch in w] for w in actual]
            target = [i for w in steps for batch in w for i in batch]
            if (len(set(target)) != 2048 or len(target) != 2048 or not all(any(w) for w in steps)
                    or not set(target) <= set(old["train_ids"][task])):
                raise ValueError(f"Invalid target projection for {seed}/{task}")
            projected[task], ids[task] = steps, target
            counts[task] = dict(Counter(by_id[i]["dataset"] for i in target))
            audits[task] = {"actual_microbatches_sha256": study.digest(steps),
                            "actual_order_sha256": study.digest(target), "sample_exposures": len(target),
                            "non_padding_tokens": sum(len(items[i]["ids"]) for i in target),
                            "loss_denominator_per_update": study.UPDATE_SIZE}
        plan = {"seed": seed, "protocol_sha256": study.sha256_file(PROTOCOL), "corpus_sha256": corpus_hash,
                "original_plan_sha256": study.sha256_file(pp), "original_results_sha256": study.sha256_file(rp),
                "base_model": identity, "mixed_hashes": previous["checkpoint_hashes"],
                "mixed_actual_order_sha256": previous["actual_order_sha256"],
                "optimizer_updates": old["optimizer_updates"], "train_ids": ids, "train_counts": counts,
                "target_microbatches": projected, "target_alignment": audits, "evaluation_ids": old["evaluation_ids"]}
        calibration.frozen_json(plan_path(seed), plan)
        plans[seed] = plan
    return plans


def main():
    _, by_id, corpus_hash = study.read_corpus()
    base, identity = study.model_identity("base")
    plans = freeze_plans(Path(base), identity, by_id, corpus_hash)
    for seed, plan in plans.items():
        for task in study.TASKS:
            print(f"Seed {seed} / {task}", flush=True)
            study.train_arm(Path(base), task, plan, by_id, run=run_path(seed), plan_path=plan_path(seed))
            verify_training(seed, task, plan)
            study.cleanup_cuda()


if __name__ == "__main__":
    main()
