"""Compare hard and vote-share supervision at fixed and calibration-fitted thresholds."""

import argparse

import numpy as np
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer

import evaluate_goemotions_ambiguity as ambiguity
import prepare_hard_cross_source as external
import run_final_hard_continuation as hard
import run_final_model_calibration as final
import run_multitask_decisions as study
import train_goemotions_vote_supervision as experiment
from laya_research.core import read_jsonl
from run_multitask_replication import read_json


def neutral_probability(predictions):
    p = np.asarray([r["probabilities"] for r in predictions])
    if p.shape != (len(predictions), 2) or not np.all((p >= 0) & (p <= 1)) or not np.allclose(p.sum(axis=1), 1):
        raise ValueError("Invalid binary probability pair")
    # Renormalize to make equal logits an exact 0.5 even when exp(logp) sums to 1 +/- one ulp.
    return p[:, 1] / p.sum(axis=1)


def fit_threshold(predictions):
    p = neutral_probability(predictions)
    y = np.asarray([r["gold"] for r in predictions], dtype=int)
    if not np.isfinite(p).all() or set(y) != {0, 1}:
        raise ValueError("Threshold calibration requires finite probabilities and both labels")
    order = p.argsort()
    candidates = np.unique(np.r_[0, 0.5, 1, p])
    rejected = np.searchsorted(p[order], candidates, side="right")
    fn = np.r_[0, y[order].cumsum()][rejected]
    tn = rejected - fn
    counts = np.column_stack((tn, len(y) - y.sum() - tn, fn, y.sum() - fn))
    scores = study.macro_f1(counts)
    winners = np.flatnonzero(scores == scores.max())
    i = min(winners, key=lambda idx: (abs(candidates[idx] - 0.5), candidates[idx]))
    return {"threshold": float(candidates[i]), "macro_f1": float(scores[i]), "n": len(p)}


def read_cells(data, by_id, parent, ids):
    cases, _, slices, _ = ambiguity.read_cases()
    tied = [cases[i] for i in slices["tied"]]
    if study.sha256_file(external.SOURCE / "2018_EmotionX.zip") != external.INPUTS["2018_EmotionX.zip"]:
        raise ValueError("EmotionLines source changed")
    tokenizer = AutoTokenizer.from_pretrained(parent / "tokenizer", local_files_only=True)
    rows, metadata = external.emotion_rows(data, tokenizer, read_json(parent / "rl_agent_config.json"))
    if metadata != read_json(external.MANIFEST)["emotionlines"]:
        raise ValueError("External rows differ from previously frozen reserve")
    cells = {k: [by_id[i] for i in ids[k]] for k in ("calibration", "goemotions")}
    cells["tied"] = tied
    for domain in external.EMOTION_DOMAINS:
        cells[domain] = [r for r in rows[domain] if r["source_split"] == "dev" and r["category"] == "difficult"]
    if any([r["id"] for r in values] != ids[k] for k, values in cells.items()):
        raise ValueError("Evaluation membership or order changed")
    calibration_groups = {r["group_id"] for r in cells["calibration"]}
    if any(r["group_id"] in calibration_groups for k in cells if k != "calibration" for r in cells[k]):
        raise ValueError("Calibration and evaluation share a group")
    return cells


def probabilities(rows, predictions):
    if any((r["id"], r["group_id"], r["gold"]) != (p["id"], p["group_id"], p["gold"])
           for r, p in zip(rows, predictions, strict=True)):
        raise ValueError("Predictions and votes are not paired")
    shares = []
    for row in rows:
        if "human_votes" in row:
            negative, positive = ambiguity.votes(row)
            if negative + positive < 2:
                raise ValueError("Too few valid votes for evaluation")
            shares.append(positive / (negative + positive))
        else:
            shares.append(row["neutral_votes"] / 5)
    logp = np.asarray([p["log_probabilities"] for p in predictions])
    p = np.asarray([p["probabilities"] for p in predictions])
    if not np.isfinite(logp).all() or not np.allclose(np.exp(logp), p):
        raise ValueError("Invalid binary probabilities")
    share = np.asarray(shares)
    neutral = neutral_probability(predictions)
    if not np.array_equal(neutral > 0.5, [p["prediction"] for p in predictions]):
        raise ValueError("The fixed threshold disagrees with native binary inference")
    return neutral, -(1 - share) * logp[:, 0] - share * logp[:, 1]


def confusion_metrics(y, predicted):
    counts = np.bincount(2 * y + predicted, minlength=4)
    tn, fp, fn, tp = map(int, counts)
    return {"macro_f1": float(study.macro_f1(counts)), "tn_fp_fn_tp": counts.tolist(),
            "neutral_precision": tp / max(1, tp + fp), "neutral_recall": tp / max(1, tp + fn),
            "nonneutral_precision": tn / max(1, tn + fn), "nonneutral_recall": tn / max(1, tn + fp),
            "predicted_neutral": tp + fp}


def measure(rows, predictions, threshold, labeled):
    p, losses = probabilities(rows, predictions)
    metrics = {"count": len(rows), "vote_cross_entropy": float(losses.mean())}
    observations = {"vote_cross_entropy": losses}
    if labeled:
        y = np.asarray([r["gold"] for r in rows], dtype=int)
        metrics["auroc"] = float(roc_auc_score(y, p))
        for name, value in (("fixed", 0.5), ("calibrated", threshold)):
            predicted = (p > value).astype(int)
            metrics[name] = confusion_metrics(y, predicted)
            observations[name] = 2 * y + predicted
    return metrics, observations


def paired(groups, a, b, classification):
    _, index = np.unique(groups, return_inverse=True)
    n = index.max() + 1
    if classification:
        left = np.bincount(4 * index + a, minlength=4*n).reshape(n, 4)
        right = np.bincount(4 * index + b, minlength=4*n).reshape(n, 4)
        values = np.column_stack((left, right))
        def difference(sums):
            return study.macro_f1(sums[..., 4:]) - study.macro_f1(sums[..., :4])
    else:
        values = np.column_stack((np.bincount(index, weights=b-a), np.bincount(index)))
        def difference(sums):
            return sums[..., 0] / sums[..., 1]
    rng = np.random.default_rng(study.SEED)
    draws = []
    for start in range(0, 2000, 32):
        sample = rng.integers(n, size=(min(32, 2000-start), n))
        draws.extend(difference(values[sample].sum(axis=1)))
    return {"delta": float(difference(values.sum(axis=0))), "ci95": np.percentile(draws, [2.5, 97.5]).tolist(),
            "groups": int(n), "n": len(a)}


def assess_seed(seed, path, plan, cells):
    old_path, old_run, result_path = experiment.historical(seed)
    old_plan, old_result = read_json(old_path), read_json(result_path)
    run = experiment.ART / f"seed_{seed}"
    plan_sha = study.sha256_file(path)
    groups = {k: [r["group_id"] for r in rows] for k, rows in cells.items()}
    subset_indices = {k: [i for i, r in enumerate(cells["goemotions"]) if r["category"] == category]
                      for k, category in (("difficult", "difficult"), ("unanimous", "normal"))}
    for k, indices in subset_indices.items():
        groups[k] = [groups["goemotions"][i] for i in indices]
    items = None
    record = {"plan_sha256": plan_sha, "models": {}, "comparisons": {}}
    observations = {}
    for arm in hard.ROLES:
        for soft in (False, True):
            name = f"{arm}_{'soft' if soft else 'hard'}"
            base = run if soft else old_run
            checkpoint = study.checkpoint_path(arm, base)
            training = study.check_completed(arm, plan if soft else old_plan, run=base, plan_path=path if soft else old_path)
            if not training:
                raise FileNotFoundError(f"Train the checkpoint first: {checkpoint}")
            identity = {"plan_sha256": plan_sha, "model": training["checkpoint_hashes"]}
            agent = study.load_agent(checkpoint)
            if items is None:
                items = study.encode(agent, [r for rows in cells.values() for r in rows])
            cache = run / "evaluation"
            def predict(cell):
                return study.eval_cell(agent, cells[cell], items, name, cell, identity, run=cache)
            calibration, cal_sha = predict("calibration")
            fit = {**fit_threshold(calibration), "calibration_predictions_sha256": cal_sha, **identity}
            final.frozen_json(cache / name / "threshold.json", fit)
            metrics, hashes, observed = {}, {"calibration": cal_sha}, {}
            for cell, rows in cells.items():
                if cell == "calibration":
                    continue
                if cell == "goemotions" and not soft:
                    archive = old_run / "evaluation" / arm / "goemotions_predictions.jsonl"
                    hashes[cell] = study.sha256_file(archive)
                    if hashes[cell] != old_result["predictions_sha256"][arm][cell]:
                        raise ValueError(f"Archived prediction hash changed: {archive}")
                    preds = read_jsonl(archive)
                else:
                    preds, hashes[cell] = predict(cell)
                metrics[cell], observed[cell] = measure(rows, preds, fit["threshold"], cell != "tied")
                if cell == "goemotions":
                    for subset, indices in subset_indices.items():
                        metrics[subset], observed[subset] = measure([rows[i] for i in indices],
                                                                    [preds[i] for i in indices], fit["threshold"], True)
            record["models"][name] = {"threshold_fit": fit, "metrics": metrics, "prediction_hashes": hashes}
            observations[name] = observed
            del agent
            study.cleanup_cuda()
            print(f"{seed}/{name}: calibration threshold {fit['threshold']:.5f}, verified predictions", flush=True)
        left, right = observations[arm + "_hard"], observations[arm + "_soft"]
        record["comparisons"][arm + "_soft_minus_hard"] = {
            cell: {m: paired(groups[cell], left[cell][m], right[cell][m], m != "vote_cross_entropy") for m in right[cell]}
            for cell in ("difficult", "tied", *external.EMOTION_DOMAINS)}
        for label, model in (("hard", left), ("soft", right)):
            obs = model["difficult"]
            record["comparisons"][f"{arm}_{label}_threshold_gain_difficult"] = paired(
                groups["difficult"], obs["fixed"], obs["calibrated"], True)
    final.frozen_json(experiment.REPORTS / f"seed_{seed}_results.json", record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=experiment.SEEDS, help="Evaluate one completed training pair")
    args = parser.parse_args()
    data, by_id, corpus_hash = study.read_corpus()
    parent = study.ROOT / read_json(final.SELECTION)["selected_model"]["checkpoint"]
    plans = experiment.freeze(by_id, corpus_hash, parent)
    cells = read_cells(data, by_id, parent, next(iter(plans.values()))[1]["evaluation_ids"])
    for seed, (path, plan) in plans.items():
        if args.seed is None or args.seed == seed:
            assess_seed(seed, path, plan, cells)
    runs = {}
    for seed, (path, _) in plans.items():
        result_path = experiment.REPORTS / f"seed_{seed}_results.json"
        if not result_path.exists():
            return
        result = read_json(result_path)
        if result["plan_sha256"] != study.sha256_file(path):
            raise ValueError(f"Result does not match the registered plan for {seed}")
        runs[str(seed)] = result
    primary = {seed: result["comparisons"]["hard_mix_soft_minus_hard"]["difficult"]["fixed"]
               for seed, result in runs.items()}
    final.frozen_json(experiment.REPORTS / "summary.json", {
        "seeds": list(experiment.SEEDS), "primary_soft_minus_hard": primary,
        "mean_difference": float(np.mean([p["delta"] for p in primary.values()])),
        "all_seed_lower_bounds_above_zero": all(p["ci95"][0] > 0 for p in primary.values()),
        "per_seed_results": {s: f"seed_{s}_results.json" for s in runs}})


if __name__ == "__main__":
    main()
