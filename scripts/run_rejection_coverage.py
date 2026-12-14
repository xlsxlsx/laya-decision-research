"""Lock a source-independent expansion gate, then run or verify paired request evaluations."""

import argparse
import re
from collections import Counter

import numpy as np
import sklearn
import torch
from scipy.stats import binomtest
from sklearn.svm import LinearSVC

import prepare_rejection_coverage as data
from laya_research.core import read_jsonl

cross, crowd, old, study = data.cross, data.crowd, data.old, data.study
bench, cal = old.bench, old.calibration
read, sha, check, path = data.read, data.sha, data.check, data.file_for
POLICY = data.OUT / "policy.json"
RESULT = data.OUT / "results.json"
METHODS = ("original", "agreement", "combined")


def load_plan():
    plan = read(data.PLAN)
    check(plan["identity"], data.identity(), "Frozen protocol, gate or reference changed")
    check(plan["model"], cross.load_plan()["model"], "Wrong delivery checkpoint")
    check(sha(cross.POLICY), crowd.policy_hash, "Wrong original threshold")
    for source in data.SOURCES:
        for role in ("inputs", "labels"):
            check(sha(path(source, role)), plan["panels"][source][role + "_sha256"], "Frozen panel changed")
    return plan


def train_verifier():
    entry = read(bench.CLINC_MANIFEST)["files"]["cases"]
    cases = data.ROOT / entry["path"]
    check(sha(cases), entry["sha256"], "Changed training pool")
    rows = [r for r in read_jsonl(cases) if r["split"] == "train"]
    check(len(rows), 13495, "Unexpected SVM sample count")
    vectorizer = bench.vectorizer_for("char")
    x = vectorizer.fit_transform([r["state"] for r in rows])
    model = LinearSVC(C=1, dual=True, random_state=20261212, max_iter=3000)
    model.fit(x, [r["gold_intent"] for r in rows])
    check(list(model.classes_), sorted(read(study.CATALOGS[old.DOMAIN])), "Wrong intent catalog")
    if model.n_iter_ >= model.max_iter:
        raise ValueError("Linear verifier did not converge")
    return vectorizer, model


def balance_cue(text):
    q = cross.norm(text)
    if re.search(r"\b(bill\w*|loan\w*|credit|limit\w*|points?|rewards?|due|negative|overdraft|owe|"
                 r"withdraw\w*|taken?|taking|transfer\w*|statement\w*|deposit\w*|pay\w*|fees?|charges?|"
                 r"close|closing|open|opening|dispute|vacation|pto|leave|gift)\b", q):
        return False
    return bool(re.search(r"\b(balance[s]?|available funds|funds available|"
                          r"how much (cash|money|funds) (is|do|have|are)|"
                          r"(cash|money|funds) (i have|in my|left|available))\b", q))


def features(inputs, predictions, verifier):
    vectorizer, model = verifier
    scores = model.decision_function(vectorizer.transform([r["state"] for r in inputs]))
    out = []
    for r, p, score in zip(inputs, predictions, scores, strict=True):
        check(r["id"], p["id"], "Mismatched request")
        probs = np.asarray(p["probabilities"])
        if (len(probs) != 8 or len(p["options"]) != 8 or len(set(p["options"])) != 8 or
                not np.isfinite(probs).all() or min(probs) < 0 or abs(probs.sum()-1) > 1e-10):
            raise ValueError("Invalid eight-option distribution")
        check((p["decision"], p["confidence"]), (p["options"][probs.argmax()], float(probs.max())), "Wrong top label")
        choice = str(model.classes_[score.argmax()])
        out.append({"id": r["id"], "decision": p["decision"], "confidence": p["confidence"],
                    "svm_label": choice, "svm_score": float(score.max()), "balance_cue": balance_cue(r["state"])})
    return out


def decisions(f, original, cut):
    keep = f["confidence"] > original
    eligible = f["confidence"] > .75
    agree = eligible and f["svm_label"] == f["decision"] and f["svm_score"] > cut
    balance = eligible and f["decision"] == "balance" and f["balance_cue"]
    return {"original": keep, "agreement": keep or agree, "combined": keep or agree or balance}


def calibrate(verifier):
    previous = read(cross.POLICY)
    prior = read(cross.PLAN)
    check(cross.threshold_policy(prior), previous, "Prior threshold not reproducible")
    base = previous["threshold"]
    dev, limits = {}, {}
    for source in cross.SOURCES:
        rows, preds = cross.predictions(prior, source, "dev")
        fs = features(rows, preds, verifier)
        dev[source] = list(zip(rows, fs, strict=True))
        outside = [f for r, f in dev[source] if r["gold"] == "oos"]
        allowed = previous["by_source"][source]["rank_allowed_above"]
        budget = allowed - sum(decisions(f, base, np.inf)["combined"] for f in outside)
        if budget < 0:
            raise ValueError("Fixed expansion consumes more than the allowed development risk")
        pool = sorted((f["svm_score"] for f in outside if not decisions(f, base, np.inf)["combined"]
                       and f["confidence"] > .75 and f["decision"] == f["svm_label"]), reverse=True)
        limits[source] = {"n": len(outside), "allowed": allowed, "remaining": budget,
                          "bound": pool[budget] if budget < len(pool) else None}
    cut = max([.25] + [v["bound"] for v in limits.values() if v["bound"] is not None])
    stats = {}
    for source, pairs in dev.items():
        stats[source] = {}
        for method in METHODS:
            keep = [decisions(f, base, cut)[method] for r, f in pairs]
            n = limits[source]["n"]
            k = sum(a and r["gold"] == "oos" for a, (r, f) in zip(keep, pairs, strict=True))
            upper = old.upper95(k, n)
            if upper >= .05:
                raise ValueError("Development risk constraint failed")
            stats[source][method] = {"false_accepts": k, "upper95_one_sided": upper, "id_accepted": sum(keep)-k,
                                     "id_total": len(pairs)-n}
    return {"plan_sha256": sha(data.PLAN), "original": base, "svm_threshold": cut, "limits": limits,
            "dev": stats, "sklearn": sklearn.__version__, "primary": "combined"}


def predict_new(plan):
    _, by_id, checksum = study.read_corpus()
    cal_plan = read(cal.PLAN)
    check(checksum, cal_plan["corpus_sha256"], "Wrong corpus")
    requests = bench.Requests(by_id, cal_plan, (old.DOMAIN,))
    for k, v in read(bench.CLINC_MANIFEST)["index_info"].items():
        check(requests.index_stats[old.DOMAIN][k], v, "Wrong retrieval index")
    model = plan["model"]
    agent = study.load_agent(data.ROOT / model["checkpoint"])
    agent.model.eval()
    with torch.inference_mode():
        for source in data.SOURCES:
            scored = []
            for r in read_jsonl(path(source, "inputs")):
                p, _ = bench.predict(agent, requests, old.DOMAIN, r["state"], r["id"], model["relative_temperature"])
                scored.append(dict(p, id=r["id"]))
            old.frozen_rows(path(source, "predictions"), scored)
            print(source, len(scored), "scored", flush=True)


def paired(rows, method):
    # Resample whole workers when a speaker ID is available. Preserve the ratio's denominator.
    by_group = Counter()
    sizes = Counter()
    gains = losses = 0
    for r in rows:
        a, b = r["accepted"]["original"], r["accepted"][method]
        group = r.get("group", r["id"])
        by_group[group] += int(b) - int(a)
        sizes[group] += 1
        gains += b and not a
        losses += a and not b
    rng = np.random.default_rng(20261212)
    if len(sizes) == len(rows):
        samples = rng.binomial(len(rows), gains/len(rows), size=10000) / len(rows)
    else:
        delta = np.array([by_group[g] for g in sizes])
        weights = np.array(list(sizes.values()))
        idx = rng.integers(len(sizes), size=(10000, len(sizes)))
        samples = delta[idx].sum(axis=1) / weights[idx].sum(axis=1)
    check(losses, 0, "Expansion rejected an originally accepted request")
    return {"new": gains, "lost": losses, "delta": gains / len(rows), "groups": len(sizes),
            "paired_ci95": np.quantile(samples, [.025, .975]).tolist()}


def summarize(rows):
    inside = [r for r in rows if r["gold"] != "oos"]
    stats = {}
    for method in METHODS:
        m = old.stats(rows, method)
        m["correct_coverage"] = (m["id_accepted"] - m["accepted_errors"]) / len(inside)
        if method != "original":
            m["change"] = paired(inside, method)
        if "oos_total" in m:
            interval = binomtest(m["false_accepts"], m["oos_total"], alternative="less").proportion_ci(.95)
            if abs(interval.high - m["upper95_one_sided"]) > 1e-10:
                raise ValueError("One-sided interval mismatch")
        stats[method] = m
    return stats


def panel(name):
    if name == "replay_massive":
        rows, preds = cross.predictions(read(cross.PLAN), "massive", "test")
        prior = read(cross.OUT / "results.json")
        digest = sha(cross.file_for("massive", "test", "predictions"))
        check(digest, prior["prediction_sha256"]["massive"], "Historical MASSIVE prediction mismatch")
        return rows, rows, preds, digest, prior["panels"]["massive"]
    if name == "replay_outlier":
        plan, prior = read(crowd.plan_path), read(crowd.out / "results.json")
        for f in (crowd.inputs, crowd.gold):
            check(sha(f), plan["panel_sha256"][f.name], "Historical Outlier panel changed")
        check(sha(crowd.predictions), prior["predictions_sha256"], "Historical Outlier prediction mismatch")
        return (read_jsonl(crowd.inputs), read_jsonl(crowd.gold), read_jsonl(crowd.predictions),
                sha(crowd.predictions), prior["metrics"])
    return (read_jsonl(path(name, "inputs")), read_jsonl(path(name, "labels")),
            read_jsonl(path(name, "predictions")), sha(path(name, "predictions")), None)


def evaluate(plan, verifier, verify):
    policy = read(POLICY)
    check(calibrate(verifier), policy, "Cannot reproduce locked gate from development data")
    if not verify:
        predict_new(plan)
    results = {}
    for name in (*data.SOURCES, "replay_massive", "replay_outlier"):
        inputs, labels, pred, digest, reference = panel(name)
        fs = features(inputs, pred, verifier)
        rows = []
        for label, p, f in zip(labels, pred, fs, strict=True):
            check(label["id"], f["id"], "Gold alignment error")
            accepted = decisions(f, policy["original"], policy["svm_threshold"])
            rows.append({**label, **f, "options": p["options"], "accepted": accepted})
        decision_file = path(name, "decisions")
        if verify:
            check(read_jsonl(decision_file), rows, "Per-request decision mismatch")
        else:
            old.frozen_rows(decision_file, rows)
        metrics = summarize(rows)
        if reference:
            check(old.stats(rows, "original"), reference, "Old baseline mismatch")
        result = {"metrics": metrics, "prediction_sha256": digest, "decision_sha256": sha(decision_file)}
        balance = [r for r in rows if r["gold"] == "balance"]
        if balance:
            result["balance"] = summarize(balance)
        results[name] = result
        print(name, metrics["combined"], flush=True)
    result = {"policy_sha256": sha(POLICY), "panels": results,
              "both_primary_pass": all(results[s]["metrics"]["combined"]["below_5pct_confirmed"]
                                       for s in ("massive", "outlier"))}
    if verify:
        check(read(RESULT), result, "Replayed metrics differ")
        print("Verified source screening, development thresholds, decisions, bounds and paired intervals.")
    else:
        cal.frozen_json(RESULT, result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare", "lock", "test", "verify"))
    stage = cli.parse_args().stage
    if stage in ("prepare", "verify"):
        data.freeze(verify=stage == "verify")
    if stage != "prepare":
        frozen = load_plan()
        verifier = train_verifier()
        if stage == "lock":
            policy = calibrate(verifier)
            cal.frozen_json(POLICY, policy)
            print(policy)
        else:
            evaluate(frozen, verifier, verify=stage == "verify")
