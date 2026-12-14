"""Compare the exposure-matched controls with the frozen mixed and full specialist predictions."""

import argparse
from statistics import mean, stdev

from sklearn.metrics import roc_auc_score

import run_final_model_calibration as calibration
import run_multitask_decisions as study
import run_multitask_replication as replica
import train_target_exposure as experiment

ENDPOINTS = {"banking77": "accuracy", "clinc150": "accuracy", "helpsteer2_confirmation": "mae",
             "helpsteer2_challenge": "mae", "goemotions": "macro_f1", "goemotions_human_disagreement": "macro_f1"}


def original_predictions(old, old_plan_hash, arm, cell, cases):
    root = experiment.original_arm(old, arm).parent
    model = old["checkpoint_hashes"][arm]
    identity = {"plan_sha256": old_plan_hash, "model": model}
    rows, checksum = study.eval_cell(None, cases, None, arm, cell, identity, run=root)
    if checksum != old["predictions_sha256"][arm][cell]:
        raise ValueError(f"Historical results do not match {arm}/{cell}")
    return rows


def compare(endpoint, cell, task, cases, mixed, matched, full, historical):
    if task == "choice":
        for row, a, b, c in zip(cases, mixed, matched, full, strict=True):
            labels = [option["label"] for option in row["options"]]
            if any(x["candidate_labels"] != labels for x in (a, b, c)):
                raise ValueError(f"Candidate order changed for {row['id']}")
    if endpoint == "goemotions_human_disagreement":
        if any(w["category"] != row["category"] for row, a, b, c in zip(cases, mixed, matched, full, strict=True)
               for w in (a, b, c)):
            raise ValueError("Disagreement labels changed")
        mixed, matched, full = ([p for p in rows if p["category"] == "difficult"] for rows in (mixed, matched, full))
    metric = ENDPOINTS[endpoint]
    catalogs = study.read_catalogs()

    def value(rows):
        if task == "noul":
            return study.binary_metrics(rows)[metric]
        return study.cell_metrics(cell, rows, catalogs)[metric]

    scores = {name: value(rows) for name, rows in (("mixed", mixed), ("matched", matched), ("full", full))}
    pair = study.paired_interval(matched, mixed, task)
    old = historical["paired_comparisons"][endpoint][f"mixed_minus_{task}"]
    if (abs(scores["mixed"] - scores["full"] - old["delta"]) > 1e-10
            or abs(scores["mixed"] - scores["matched"] - pair["delta"]) > 1e-10):
        raise ValueError(f"Difference does not reproduce the raw endpoints for {endpoint}")
    return {**scores, "metric": metric, "mixed_minus_matched": pair, "mixed_minus_full": old}


def evaluate_seed(seed, by_id, corpus_hash):
    path = experiment.plan_path(seed)
    plan = replica.read_json(path)
    old_plan, old_result = experiment.original_paths(seed)
    old = replica.read_json(old_result)
    if (plan["seed"] != seed or plan["corpus_sha256"] != corpus_hash
            or plan["original_plan_sha256"] != study.sha256_file(old_plan)
            or plan["original_results_sha256"] != study.sha256_file(old_result)
            or plan["protocol_sha256"] != study.sha256_file(experiment.PROTOCOL)):
        raise ValueError(f"Unpaired evaluation inputs for {seed}")
    study_hash = study.sha256_file(path)
    endpoints, training, files = {}, {}, {}
    rows = {c: [by_id[i] for i in ids] for c, ids in plan["evaluation_ids"].items()}
    for task in study.TASKS:
        record = experiment.verify_training(seed, task, plan)
        training[task] = record
        run = experiment.run_path(seed)
        checkpoint = study.checkpoint_path(task, run)
        target_cells = {c: rs for c, rs in rows.items() if rs[0]["type"] == task}
        agent = study.load_agent(checkpoint)
        items = study.encode(agent, [r for rs in target_cells.values() for r in rs])
        for cell, cases in target_cells.items():
            identity = {"plan_sha256": study_hash, "model": record["checkpoint_hashes"]}
            matched, checksum = study.eval_cell(agent, cases, items, task, cell, identity, run=run)
            historical_hash = plan["original_plan_sha256"]
            mixed = original_predictions(old, historical_hash, "mixed", cell, cases)
            full = original_predictions(old, historical_hash, task, cell, cases)
            files[cell] = {"matched": checksum, "mixed": old["predictions_sha256"]["mixed"][cell],
                           "full": old["predictions_sha256"][task][cell]}
            names = (cell, "goemotions_human_disagreement") if task == "noul" else (cell,)
            for name in names:
                endpoints[name] = compare(name, cell, task, cases, mixed, matched, full, old)
            print(f"Verified {seed}/{cell}: {len(cases)} paired requests", flush=True)
        del agent, items
        study.cleanup_cuda()
    result = {"seed": seed, "plan_sha256": study_hash, "original_results_sha256": plan["original_results_sha256"],
              "training": training, "mixed_training": old["training"]["mixed"], "endpoints": endpoints,
              "predictions_sha256": files}
    calibration.frozen_json(experiment.OUT / f"seed_{seed}_results.json", result)
    return result


def summarize():
    results = []
    for seed in experiment.SEEDS:
        path = experiment.OUT / f"seed_{seed}_results.json"
        r = replica.read_json(path)
        if r["plan_sha256"] != study.sha256_file(experiment.plan_path(seed)):
            raise ValueError(f"Stale seed result {seed}")
        results.append(r)
    endpoints = {}
    for endpoint, metric in ENDPOINTS.items():
        entries = [r["endpoints"][endpoint] for r in results]
        new = [e["mixed_minus_matched"]["delta"] for e in entries]
        old = [e["mixed_minus_full"]["delta"] for e in entries]
        endpoints[endpoint] = {"metric": metric, "count": entries[0]["mixed_minus_matched"]["count"],
                               "means": {arm: mean(e[arm] for e in entries) for arm in ("mixed", "matched", "full")},
                               "old_gap_mean": mean(old), "matched_gap_mean": mean(new), "matched_gap_sd": stdev(new),
                               "new_minus_old_gap": mean(new)-mean(old),
                               "by_seed": {str(r["seed"]): e for r, e in zip(results, entries, strict=True)}}
    costs = {task: {"mean_train_seconds": mean(r["training"][task]["training_seconds"] for r in results),
                    "non_padding_tokens": results[0]["training"][task]["non_padding_tokens"],
                    "max_peak_gpu_gib": max(r["training"][task]["peak_gpu_gib"] for r in results)}
             for task in study.TASKS}
    costs["mixed"] = {"mean_train_seconds": mean(r["mixed_training"]["training_seconds"] for r in results),
                      "non_padding_tokens": results[0]["mixed_training"]["non_padding_tokens"],
                      "max_peak_gpu_gib": max(r["mixed_training"]["peak_gpu_gib"] for r in results)}
    summary = {"seeds": list(experiment.SEEDS), "endpoints": endpoints, "training_cost": costs,
               "seed_results_sha256": {str(s): study.sha256_file(experiment.OUT / f"seed_{s}_results.json")
                                       for s in experiment.SEEDS}}
    calibration.frozen_json(experiment.OUT / "summary.json", summary)
    diagnostic = {}
    for r in results:
        by_arm = {}
        for arm, record in (("mixed", r["mixed_training"]), ("matched", r["training"]["noul"])):
            directory = experiment.training_dir(record)
            output = directory / "goemotions_predictions.jsonl"
            if study.sha256_file(output) != r["predictions_sha256"]["goemotions"][arm]:
                raise ValueError("Unexpected GoEmotions diagnostic input")
            rows = study.read_jsonl(output)
            by_arm[arm] = {"auroc": float(roc_auc_score([v["gold"] for v in rows],
                                                        [v["probabilities"][1] for v in rows])),
                           "neutral_prediction_rate": mean(v["prediction"] for v in rows),
                           "neutral_gold_rate": mean(v["gold"] for v in rows)}
        diagnostic[str(r["seed"])] = by_arm
    calibration.frozen_json(experiment.OUT / "goemotions_diagnostic.json",
                            {"status": "Post-hoc descriptive comparison, no threshold fitting.", "by_seed": diagnostic})
    for k, v in endpoints.items():
        print(k, "old gap", v["old_gap_mean"], "matched gap", v["matched_gap_mean"], "SD", v["matched_gap_sd"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=experiment.SEEDS, help="Evaluate just one completed seed")
    args = parser.parse_args()
    _, by_id, corpus_hash = study.read_corpus()
    for seed in (experiment.SEEDS if args.seed is None else (args.seed,)):
        evaluate_seed(seed, by_id, corpus_hash)
    if args.seed is None or all((experiment.OUT / f"seed_{s}_results.json").exists() for s in experiment.SEEDS):
        summarize()
