"""Replay the follow-up studies from the files in a relocated delivery."""

from statistics import mean, stdev
from types import SimpleNamespace

import numpy as np
from scipy.special import softmax
from transformers import AutoTokenizer

import evaluate_target_exposure as exposure
import run_clinc_independent_blind as independent
import run_cross_source_rejection as cross
import run_final_scope_blind as scope
import run_score_calibration_budget as score
from verify_reproduction_bundle import ROOT, location, read, read_jsonl, read_saved, sha, study


def same(actual, expected, label):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"Different fields: {label}")
        for k in expected:
            same(actual[k], expected[k], f"{label}/{k}")
    elif isinstance(expected, list):
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            same(a, b, f"{label}/{i}")
    elif isinstance(expected, float):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10, err_msg=label)
    elif actual != expected:
        raise ValueError(f"{label}: observed {actual}, expected {expected}")


def check_scope(by_id, selected, temperatures):
    plan, policy, expected = (read(scope.OUT / f"{name}.json") for name in ("plan", "policies", "results"))
    same(plan["model_hashes"], selected["checkpoint_hashes"], "scope checkpoint")
    same(plan["temperature"], temperatures["by_domain"][scope.DOMAIN]["relative_temperature"], "scope temperature")
    same(sha(scope.PROTOCOL), plan["protocol_sha256"], "scope protocol")
    same(sha(scope.PLAN), policy["plan_sha256"], "scope plan")
    same(sha(scope.POLICY), expected["policy_sha256"], "scope policy")
    cal = read(scope.calibration.PLAN)
    sets = scope.panels(list(by_id.values()), by_id, cal)
    requests = scope.bench.Requests(by_id, cal, (scope.DOMAIN,))
    records = {}
    for role, cases in sets.items():
        case_path = scope.ART / f"{role}_cases.jsonl"
        same(sha(case_path), plan["panels"][role]["sha256"], role)
        if read_jsonl(case_path) != cases:
            raise ValueError(f"Reconstructed source panel differs: {role}")
        path = scope.ART / f"{role}_predictions.jsonl"
        if role in policy["prediction_sha256"]:
            same(sha(path), policy["prediction_sha256"][role], role)
        raw = read_jsonl(path)
        for case, p in zip(cases, raw, strict=True):
            _, options = requests.prepare(scope.DOMAIN, case["state"], case["id"])
            same(options, p["options"], p["id"])
            same(options[np.argmax(p["probabilities"])], p["decision"], p["id"])
            rebuilt = scope.features(requests, case["id"], case["state"], p)
            for key in ("max_probability", "margin", "lexical_evidence"):
                same(rebuilt[key], p[key], p["id"])
        records[role] = scope.joined(cases, raw)
    fit = records["fit"]
    gate = scope.lexical.fit_gate([r for r in fit if r["gold"] != "oos"], [r for r in fit if r["gold"] == "oos"])
    same(gate, policy["gate"], "refitted gate")
    dev = records["dev"]
    scope.lexical.add_scores(dev, gate)
    thresholds = {m: scope.threshold([r[m] for r in dev if r["gold"] == "oos"]) for m in scope.MODES}
    same(thresholds, policy["thresholds"], "development thresholds")
    fitted = {"gate": gate, "thresholds": thresholds}
    same(scope.apply_policy(dev, fitted), policy["development"], "development")
    records["historical_id"] = scope.historical(requests, by_id, selected["checkpoint_hashes"], cal)
    summary = {}
    for role in ("test", "extra", "historical_id"):
        rows = records[role]
        summary[role] = scope.apply_policy(rows, fitted)
        same(summary[role], expected["summary"][role], role)
        saved = read_saved(scope.ART / f"{role}_decisions.jsonl", expected["decision_sha256"][role])
        for actual, previous in zip(rows, saved, strict=True):
            same(actual["id"], previous["id"], role)
            same(actual["accepted"], previous["accepted"], actual["id"])
    return {"requests": sum(map(len, records.values())), "primary": plan["primary_gate"], "summary": summary}


def check_shared_gate():
    # Both frozen verifiers reconstruct inputs, compare decisions and recompute exact bounds.
    cross.evaluate(verify=True)
    independent.prepare(verify=True)
    independent.evaluate(verify=True)
    policy = read(cross.POLICY)
    original = read(cross.OUT / "results.json")
    blind = read(independent.out / "results.json")
    plan = read(independent.plan_path)
    same(original["policy_sha256"], blind["policy_sha256"], "shared threshold identity")
    same(original["roles"], {"massive": "new_blind", "clinc": "historical_replay"}, "panel roles")
    same((policy["score"], policy["comparison"]), ("max_probability", ">"), "decision rule")
    same(policy["threshold"], max(s["strict_threshold"] for s in policy["by_source"].values()), "common cut")
    panels = read(cross.PLAN)["panels"]
    shared = {"threshold": policy["threshold"], "policy_sha256": sha(cross.POLICY),
              "requests": sum(r["in_scope"] + r["out_of_scope"] for r in panels.values()),
              "roles": original["roles"], "panels": original["panels"]}
    supplement = {"history_files": len(plan["history_files"]), "unique_history_texts": plan["unique_history_texts"],
                  "screening_counts": plan["screening_counts"], "requests": plan["in_scope"] + plan["out_of_scope"],
                  "policy_sha256": blind["policy_sha256"], "metrics": blind["metrics"],
                  "by_source_intent": blind["by_source_intent"]}
    return shared, supplement


def replay_gate_gpu():
    # The frozen scoring functions compare every regenerated row with the saved JSONL.
    plan = cross.load_plan()
    files = {}
    for role in ("dev", "test"):
        cross.score_requests(plan, role)
        for source in cross.SOURCES:
            path = cross.file_for(source, role, "predictions")
            files[study.relative(path)] = len(read_jsonl(path))
    independent.score(read(independent.plan_path))
    files[study.relative(independent.predictions)] = len(read_jsonl(independent.predictions))
    return {"exact_prediction_rows": sum(files.values()), "compared_files": files}


def check_exposure(by_id, locations):
    exp = exposure.experiment
    summary = read(exp.OUT / "summary.json")
    base = location(locations["base_checkpoint"], {})
    tokenizer = AutoTokenizer.from_pretrained(base / "tokenizer", local_files_only=True)
    agent = SimpleNamespace(tok=tokenizer, cfg=read(base / "rl_agent_config.json"))
    ids = read(study.PLAN)["train_ids"]["mixed"]
    items = study.encode(agent, [by_id[i] for i in ids])
    by_endpoint = {k: [] for k in exposure.ENDPOINTS}
    raw_count = 0
    for seed in exp.SEEDS:
        old_plan_path, old_result_path = exp.original_paths(seed)
        old_plan, old = read(old_plan_path), read(old_result_path)
        plan = read(exp.plan_path(seed))
        result_path = exp.OUT / f"seed_{seed}_results.json"
        frozen = read(result_path)
        same(sha(result_path), summary["seed_results_sha256"][str(seed)], "seed result")
        for path, key in ((old_plan_path, "original_plan_sha256"), (old_result_path, "original_results_sha256"),
                          (exp.PROTOCOL, "protocol_sha256")):
            same(sha(path), plan[key], key)
        same(plan["evaluation_ids"], old_plan["evaluation_ids"], "target test IDs")
        windows = list(study.ordered_microbatches(old_plan["train_ids"]["mixed"], items))
        trace = [i for w in windows for b in w for i in b]
        same(study.digest(trace), old["training"]["mixed"]["actual_order_sha256"], "mixed order")
        for task in study.TASKS:
            training = exp.verify_training(seed, task, plan)
            steps = [[[i for i in batch if by_id[i]["type"] == task] for batch in window] for window in windows]
            flat = [i for w in steps for b in w for i in b]
            if (steps != plan["target_microbatches"][task] or flat != plan["train_ids"][task] or
                    len(flat) != len(set(flat)) or len(flat) != 2048 or len(steps) != 192):
                raise ValueError(f"Unmatched exposure: {seed}/{task}")
            audit = {"actual_order_sha256": study.digest(flat), "actual_microbatches_sha256": study.digest(steps),
                     "non_padding_tokens": sum(len(items[i]["ids"]) for i in flat),
                     "sample_exposures": len(flat), "loss_denominator_per_update": study.UPDATE_SIZE}
            same(audit, plan["target_alignment"][task], "training trace")
            same(training, frozen["training"][task], "training log")
        for cell, case_ids in plan["evaluation_ids"].items():
            cases = [by_id[i] for i in case_ids]
            task = cases[0]["type"]
            ref = frozen["predictions_sha256"][cell]
            predictions = {}
            for name, arm in (("mixed", "mixed"), ("full", task), ("matched", task)):
                directory = exp.run_path(seed) / arm
                if name != "matched":
                    directory = location(old["training"][arm]["checkpoint"], locations["historical_roots"]).parent
                    same(ref[name], old["predictions_sha256"][arm][cell], "historical digest")
                predictions[name] = read_saved(directory / f"{cell}_predictions.jsonl", ref[name], cases)
            raw_count += len(cases)
            for endpoint in ((cell, "goemotions_human_disagreement") if task == "noul" else (cell,)):
                result = exposure.compare(endpoint, cell, task, cases, predictions["mixed"], predictions["matched"],
                                          predictions["full"], old)
                same(result, frozen["endpoints"][endpoint], f"{seed}/{endpoint}")
                same(result, summary["endpoints"][endpoint]["by_seed"][str(seed)], endpoint)
                by_endpoint[endpoint].append(result)
    totals = {}
    for k, values in by_endpoint.items():
        new = [v["mixed_minus_matched"]["delta"] for v in values]
        totals[k] = {"old_gap_mean": mean(v["mixed"] - v["full"] for v in values),
                     "matched_gap_mean": mean(new), "matched_gap_sd": stdev(new),
                     "paired_95_ci_by_seed": [v["mixed_minus_matched"]["paired_95_ci"] for v in values]}
        for key in ("old_gap_mean", "matched_gap_mean", "matched_gap_sd"):
            same(totals[k][key], summary["endpoints"][k][key], f"{k}/{key}")
    return {"seeds": list(exp.SEEDS), "matched_predictions": raw_count, "endpoints": totals}


def check_budgets(locations, selected, temperatures):
    exp = score.exp
    plan, lock, expected = read(exp.PLAN), read(score.LOCK), read(exp.OUT / "results.json")
    same(sha(exp.PLAN), lock["plan_sha256"], "budget plan")
    same(sha(exp.PROTOCOL), plan["protocol_sha256"], "budget protocol")
    same(sha(score.LOCK), expected["calibrators_sha256"], "calibrators")
    models = {"base": locations["base_checkpoint"],
              "score_sft": read("reports/helpsteer2_ordinal_model_plan.json")["models"]["ce"]["model"],
              "final_mixed": selected["checkpoint"]}
    metrics, gains = {}, {}
    count, fits = 0, 0
    for index, (source, (source_path, _, _)) in enumerate(exp.SOURCES.items()):
        entry = plan["sources"][source]
        path = exp.OUT / f"{source}_draws.json"
        same(sha(path), entry["draws_sha256"], "budget draws")
        same(sha(ROOT / source_path), entry["raw_sha256"], source)
        groups = {}
        draws = read(path)["nested_draws"]
        panels = {role: score.panel(plan, source, role) for role in ("calibration", "test")}
        decode = exp.prism if source == "prism" else exp.oasst
        targets = {f"{source}:{i}": (study.digest([source, exp.normalize(prompt)]), y)
                   for _, _, prompt, i, _, y in decode(ROOT / source_path)}
        for role, rows in panels.items():
            groups[role] = {r["group_id"] for r in rows}
            for r in rows:
                if targets[r["id"]] != (r["group_id"], r["gold"]):
                    raise ValueError(f"Source target differs: {r['id']}")
        if groups["calibration"] & groups["test"]:
            raise ValueError(f"Calibration question in test: {source}")
        rng = np.random.default_rng(20261210 + index)
        repetitions = [rng.permutation(len(groups["calibration"]))[:100].tolist() for _ in range(exp.DRAWS)]
        if repetitions != draws:
            raise ValueError(f"Nested draws differ: {source}")
        gains[source] = {m: [] for m in score.METRICS}
        metrics[source] = {}
        for model in exp.MODELS:
            identity = plan["model_identity"][model]
            same(study.model_hashes(location(models[model], {})), identity["hashes"], model)
            temp = temperatures["by_domain"]["helpsteer2"]["relative_temperature"] if model == "final_mixed" else 1.
            same(temp, identity["relative_temperature"], "deployed temperature")
            scores = {}
            for role, rows in panels.items():
                checksum = (lock["calibration_prediction_sha256"][model][source] if role == "calibration"
                            else expected["test_prediction_sha256"][source][model])
                p = read_saved(exp.ART / "predictions" / model / f"{source}_{role}_predictions.jsonl", checksum, rows)
                log_p = np.array([r["log_probabilities"] for r in p])
                native = np.array([r["expected_score"] for r in p])
                np.testing.assert_allclose(np.exp(log_p) @ np.arange(5), native, rtol=0, atol=score.TOL)
                x = native if temp == 1. else softmax(log_p/temp, axis=1) @ np.arange(5)
                scores[role] = x.reshape(-1, 2), np.array([r["gold"] for r in rows]).reshape(-1, 2)
                count += len(p)
            x, y = scores["calibration"]
            maps = {}
            for budget in exp.BUDGETS[1:]:
                params = []
                for order in draws:
                    ids = order[:budget]
                    f = score.historical.fit_scale(x[ids].ravel(), y[ids].ravel())
                    params.append([f["intercept"], f["slope"]])
                np.testing.assert_allclose(params, lock["maps"][model][source][str(budget)], rtol=0, atol=score.TOL)
                maps[str(budget)] = params
                fits += len(params)
            curve, group_gains = score.curve(*scores["test"], maps)
            metrics[source][model] = curve
            for m in score.METRICS:
                gains[source][m].extend(group_gains[m])
    minima = score.stable_budgets(metrics, gains)
    same(metrics, expected["metrics"], "budget metrics and bounds")
    same(minima, expected["minimum_stable_tested_budget"], "stable budgets")
    return {"predictions": count, "refitted_maps": fits, "minimum_stable_tested_budget": minima, "metrics": metrics}
