"""Offline, exploratory calibration audit of frozen final-model predictions. Prints JSON."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
SEED = 20261212


def rows(path, checksum):
    raw = (ROOT / path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError(f"Unexpected SHA-256 for {path}")
    return [json.loads(line) for line in raw.splitlines()]


def match(source, split, path, checksum, *, ties=False):
    votes = {r["id"]: r for r in source if r["split"] == split}
    predictions = rows(path, checksum)
    if len(predictions) != len(votes) or {p["id"] for p in predictions} != votes.keys():
        raise ValueError(f"Unexpected prediction IDs in {path}")
    data = []
    for p in predictions:
        r = votes[p["id"]]
        v = r["human_votes"]
        n = v["true"] + v["false"]
        if r["gold"] != p["gold"] or "goemotions:" + r["thread_id"] != p["group_id"]:
            raise ValueError(f"Prediction/annotation mismatch at {p['id']}")
        if ties and (n < 2 or 2 * v["true"] != n):
            continue
        if not ties and (n < 2 or 2 * v["true"] == n or (2 * v["true"] > n) != r["gold"]):
            raise ValueError(f"Invalid majority at {p['id']}")
        neg, pos = p["log_probabilities"]
        data.append((pos - neg, v["true"] / n, r["thread_id"]))
    z, h, groups = zip(*data)
    return np.array(z), np.array(h), np.array(groups)


def ce(logits, target):
    return np.logaddexp(0, logits) - target * logits


def fit(z, target, intercept):
    def objective(ab):
        score = ab[0] * z + ab[1]
        residual = expit(score) - target
        return ce(score, target).mean(), np.array([(residual * z).mean(), residual.mean()])

    bounds = [(0.05, 20.0), (None, None) if intercept else (0.0, 0.0)]
    result = minimize(objective, [1., 0.], jac=True, method="L-BFGS-B", bounds=bounds,
                      options={"gtol": 1e-10, "ftol": 1e-14})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x.tolist()


def paired_interval(delta, groups):
    """Resample whole threads, keeping equal weight per comment within each draw."""
    _, index = np.unique(groups, return_inverse=True)
    totals = np.bincount(index, weights=delta)
    counts = np.bincount(index)
    rng = np.random.default_rng(SEED)
    indices = (rng.integers(len(counts), size=len(counts)) for _ in range(2000))
    means = [totals[i].sum() / counts[i].sum() for i in indices]
    return [float(delta.mean()), *np.quantile(means, [.025, .975]).tolist()]


def main():
    def report(name):
        return json.loads((REPORTS / f"{name}.json").read_text(encoding="utf-8"))

    plan = report("goemotions_ambiguity_plan")
    ambiguity = report("goemotions_ambiguity_results")
    final = report("final_multitask_calibration")
    temp = report("final_multitask_temperatures")
    digest = hashlib.sha256((REPORTS / "final_multitask_temperatures.json").read_bytes())
    if digest.hexdigest() != final["temperatures_sha256"] or temp["checkpoint_sha256"] != plan["models"]["final"]["checkpoint_hashes"]:
        raise ValueError("Frozen temperatures changed")
    sources = {Path(k).stem: rows(k, v) for k, v in plan["source_sha256"].items()}
    labeled = sources["goemotions_noul"]
    x, votes, cal_group = match(
        labeled, "calibration",
        "artifacts/final_multitask_model/calibration/selected/goemotions_predictions.jsonl",
        temp["calibration_predictions_sha256"]["goemotions"])
    z, h, group = match(labeled, "test", "artifacts/multitask_decisions/mixed/goemotions_predictions.jsonl",
                        final["shipped_test_predictions_sha256"]["goemotions"])
    tied, _, tie_group = match(
        sources["goemotions_noul_ambiguous"], "test",
        "artifacts/goemotions_ambiguity/final/goemotions_ambiguous_predictions.jsonl",
        ambiguity["predictions_sha256"]["final"], ties=True)
    if set(cal_group) & (set(group) | set(tie_group)):
        raise ValueError("Thread overlap between calibration and test")
    if (len(x), len(z), len(tied)) != (2334, 14315, 179):
        raise ValueError("Unexpected panel sizes")
    slope = 1 / temp["by_domain"]["goemotions"]["relative_temperature"]
    np.testing.assert_allclose(fit(x, votes > .5, False), [slope, 0.], atol=1e-5)
    mappings = {"native": [1., 0.], "majority_temperature": [slope, 0.],
                "vote_temperature": fit(x, votes, False),
                "majority_platt": fit(x, votes > .5, True), "vote_platt": fit(x, votes, True)}
    # Positive slopes preserve rank. Fractional weights make selection independent of tie order.
    k = round(len(z) / 4)
    cutoff = np.partition(z, -k)[-k]
    w = (z > cutoff) + (z == cutoff) * ((k - (z > cutoff).sum()) / (z == cutoff).sum())
    hard = (h > 0) & (h < 1)
    y = h > .5
    data = {"seed": SEED, "bootstrap_draws": 2000, "n_calibration": len(x), "n_test": len(z),
            "n_threads": len(set(group)), "n_disagreement": int(hard.sum()), "n_ties": len(tied),
            "top_quarter": {"count": k, "vote_share": float(w @ h / k),
                            "majority_positive": float(w @ y / k)}, "methods": {}}
    for name, (a, b) in mappings.items():
        s = a * z + b
        prob = expit(s)
        confidence = expit(abs(s))
        bins = np.minimum((15 * confidence).astype(int), 14)
        gaps = np.bincount(bins, weights=confidence - ((s > 0) == y))
        data["methods"][name] = {
            "slope": a, "intercept": b, "majority_ece15": float(abs(gaps).sum() / len(z)),
            "majority_nll": float(ce(s, y).mean()), "vote_ce": float(ce(s, h).mean()),
            "disagreement_vote_ce": float(ce(s[hard], h[hard]).mean()),
            "tie_vote_ce": float(ce(a * tied + b, .5).mean()),
            "top_quarter_mean_probability": float(w @ prob / k),
            "top_quarter_signed_vote_gap": float(w @ (prob - h) / k)}
    for name, stage in [("native", "before"), ("majority_temperature", "after")]:
        np.testing.assert_allclose(data["methods"][name]["majority_ece15"],
                                   final["metrics"]["goemotions"][stage]["ece_15"], atol=1e-10)
    # Hold the mapping family fixed when comparing calibration targets.
    paired = {}
    for method in ("temperature", "platt"):
        a, b = mappings[f"vote_{method}"]
        c, d = mappings[f"majority_{method}"]
        v, m = a * z + b, c * z + d
        paired[method] = {
            "vote_ce": paired_interval(ce(v, h) - ce(m, h), group),
            "majority_nll": paired_interval(ce(v, y) - ce(m, y), group)}
    data["vote_minus_majority_estimate_ci95"] = paired
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
