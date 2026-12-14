"""Fit all budget curves on calibration prompts, then evaluate three frozen models on held-out prompts."""

import argparse

import numpy as np
from scipy.special import softmax

import evaluate_cross_source_score as historical
import prepare_score_calibration_budget as exp
from laya_research.core import read_jsonl
from run_final_model_calibration import frozen_json
from run_multitask_replication import read_json

study = exp.study
LOCK = exp.OUT / "calibrators.json"
METRICS = ("mae", "within_prompt_accuracy")
TOL = 1e-12


def panel(plan, source, role):
    path = exp.ART / "panels" / f"{source}_{role}.jsonl"
    entry = plan["sources"][source]["cells"][role]
    if study.sha256_file(path) != entry["sha256"]:
        raise ValueError(f"Changed data for {source}/{role}")
    rows = read_jsonl(path)
    groups = [r["group_id"] for r in rows[::2]]
    if (len(rows) != 2*entry["questions"] or len(set(groups)) != len(groups)
            or groups != [r["group_id"] for r in rows[1::2]] or any(r["split"] != role for r in rows)):
        raise ValueError("Unpaired questions in panel")
    return rows


def scores(agent, model, source, role, rows, identity, plan_sha):
    items = study.encode(agent, rows)
    observation = {"model": identity["hashes"], "plan_sha256": plan_sha}
    predictions, checksum = study.eval_cell(agent, rows, items, model, f"{source}_{role}", observation,
                                           run=exp.ART / "predictions")
    lp = np.array([r["log_probabilities"] for r in predictions], dtype=float)
    native = np.array([r["expected_score"] for r in predictions], dtype=float)
    if not np.allclose(np.exp(lp) @ np.arange(5), native, rtol=0, atol=TOL):
        raise ValueError("Native expected score differs from stored probabilities")
    temp = identity["relative_temperature"]
    x = native if temp == 1.0 else softmax(lp/temp, axis=1) @ np.arange(5)
    return x.reshape(-1, 2), checksum


def fit(plan, paths, plan_sha):
    maps, digests = {}, {}
    for model, path in paths.items():
        agent = study.load_agent(path)
        maps[model], digests[model] = {}, {}
        for source in exp.SOURCES:
            rows = panel(plan, source, "calibration")
            x, checksum = scores(agent, model, source, "calibration", rows, plan["model_identity"][model], plan_sha)
            y = np.array([r["gold"] for r in rows]).reshape(-1, 2)
            dp = exp.OUT / f"{source}_draws.json"
            if study.sha256_file(dp) != plan["sources"][source]["draws_sha256"]:
                raise ValueError("Draws changed before calibration")
            draws = read_json(dp)["nested_draws"]
            curves = {}
            for budget in exp.BUDGETS[1:]:
                parameters = []
                for order in draws:
                    indices = order[:budget]
                    if len(set(indices)) != budget or min(indices) < 0 or max(indices) >= len(y):
                        raise ValueError("Invalid budget membership")
                    f = historical.fit_scale(x[indices].ravel(), y[indices].ravel())
                    parameters.append([f["intercept"], f["slope"]])
                curves[str(budget)] = parameters
            maps[model][source], digests[model][source] = curves, checksum
            print(f"Fitted {model}/{source} using calibration only", flush=True)
        del agent
        study.cleanup_cuda()
    frozen_json(LOCK, {"plan_sha256": plan_sha, "parameter_order": ["intercept", "nonnegative_slope"],
                       "calibration_prediction_sha256": digests, "maps": maps})


def ranking(x, y):
    valid = y[:, 0] != y[:, 1]
    signs = np.sign(x[..., valid, 0] - x[..., valid, 1])
    return (1 + signs*np.sign(y[valid, 0]-y[valid, 1]))/2, signs == 0


def stats(values, gains):
    means = gains.mean(axis=1)
    return {"mean": float(values.mean()), "draw_q05_q95": np.quantile(values, [.05, .95]).tolist(),
            "mean_gain": float(means.mean()), "gain_q05_q95": np.quantile(means, [.05, .95]).tolist(),
            "fraction_improved": float((means > TOL).mean())}


def curve(x, y, maps):
    err = np.abs(x-y).mean(axis=1)
    order, ties = ranking(x, y)
    if not len(order):
        raise ValueError("No human-unequal answer pairs")
    result = {"0": {"mae": {"mean": float(err.mean())}, "within_prompt_accuracy": {"mean": float(order.mean())},
                    "rankable_questions": len(order), "predictive_tie_rate": float(ties.mean())}}
    group_gains = {m: [] for m in METRICS}
    for budget in exp.BUDGETS[1:]:
        params = np.asarray(maps[str(budget)], dtype=float)
        if params.shape != (exp.DRAWS, 2) or (params[:, 1] < 0).any() or not np.isfinite(params).all():
            raise ValueError("Invalid frozen calibration parameters")
        calibrated = np.clip(params[:, 0, None, None] + params[:, 1, None, None]*x[None], 0, 4)
        errors = np.abs(calibrated-y).mean(axis=2)
        ranks, ties = ranking(calibrated, y)
        mae_gain, rank_gain = err[None]-errors, ranks-order[None]
        result[str(budget)] = {"mae": stats(errors.mean(axis=1), mae_gain),
                               "within_prompt_accuracy": stats(ranks.mean(axis=1), rank_gain),
                               "predictive_tie_rate": float(ties.mean()),
                               "zero_slope_fraction": float((params[:, 1] == 0).mean())}
        for metric, gain in zip(METRICS, (mae_gain, rank_gain), strict=True):
            group_gains[metric].append(gain.mean(axis=0))
    return result, group_gains


def test_intervals(group_gains, seed):
    # Rows are held-out questions. Resample the same questions across all models and budgets.
    matrix = np.stack(group_gains, axis=1)
    rng = np.random.default_rng(seed)
    n = len(matrix)
    boot = []
    for _ in range(0, 20_000, 200):
        indices = rng.integers(n, size=(200, n))
        boot.append(matrix[indices].mean(axis=1))
    boot = np.concatenate(boot)
    lower, upper = np.quantile(boot, [.025, .975], axis=0)
    simultaneous = np.quantile(boot, .05/(len(exp.SOURCES)*len(exp.MODELS)*(len(exp.BUDGETS)-1)), axis=0)
    return lower, upper, simultaneous


def evaluate(plan, paths, plan_sha):
    lock = read_json(LOCK)
    if lock["plan_sha256"] != plan_sha:
        raise ValueError("Frozen mapping belongs to another plan")
    results = {s: {} for s in exp.SOURCES}
    arrays = {s: {m: [] for m in METRICS} for s in exp.SOURCES}
    hashes = {s: {} for s in exp.SOURCES}
    for model, path in paths.items():
        agent = study.load_agent(path)
        for source in exp.SOURCES:
            raw = exp.ART / "predictions" / model / f"{source}_calibration_predictions.jsonl"
            if study.sha256_file(raw) != lock["calibration_prediction_sha256"][model][source]:
                raise ValueError("Calibration predictions changed")
            rows = panel(plan, source, "test")
            x, checksum = scores(agent, model, source, "test", rows, plan["model_identity"][model], plan_sha)
            y = np.array([r["gold"] for r in rows], dtype=float).reshape(-1, 2)
            metrics, gains = curve(x, y, lock["maps"][model][source])
            hashes[source][model] = checksum
            results[source][model] = metrics
            for metric in METRICS:
                arrays[source][metric].extend(gains[metric])
            print(f"Scored {source}/{model} on {len(x)} held-out questions", flush=True)
        del agent
        study.cleanup_cuda()
    minima = stable_budgets(results, arrays)
    frozen_json(exp.OUT / "results.json", {"plan_sha256": plan_sha, "calibrators_sha256": study.sha256_file(LOCK),
                                          "test_prediction_sha256": hashes, "metrics": results,
                                          "minimum_stable_tested_budget": minima})
    print(minima, flush=True)


def stable_budgets(results, arrays):
    """Attach question-bootstrap bounds and find each stable suffix of the tested budgets."""
    minima = {}
    for s, source in enumerate(exp.SOURCES):
        minima[source] = {model: {} for model in exp.MODELS}
        for i, metric in enumerate(METRICS):
            low, high, adjusted = test_intervals(arrays[source][metric], 20261211 + 2*s+i)
            index = 0
            for model in exp.MODELS:
                stable = []
                for budget in exp.BUDGETS[1:]:
                    m = results[source][model][str(budget)][metric]
                    m["test_gain_ci95"] = [float(low[index]), float(high[index])]
                    m["adjusted_one_sided_lower"] = float(adjusted[index])
                    m["stable_at_budget"] = bool(m["fraction_improved"] >= .95 and adjusted[index] > TOL)
                    stable.append(m["stable_at_budget"])
                    index += 1
                positive = exp.BUDGETS[1:]
                minima[source][model][metric] = next((b for j, b in enumerate(positive) if all(stable[j:])), None)
    return minima


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "test", "all"))
    stage = p.parse_args().stage
    plan = read_json(exp.PLAN)
    paths, identity = exp.models()
    if plan["model_identity"] != identity or study.sha256_file(exp.PROTOCOL) != plan["protocol_sha256"]:
        raise ValueError("Frozen identities or protocol differ")
    digest = study.sha256_file(exp.PLAN)
    if stage != "test":
        fit(plan, paths, digest)
    if stage != "fit":
        evaluate(plan, paths, digest)


if __name__ == "__main__":
    main()
