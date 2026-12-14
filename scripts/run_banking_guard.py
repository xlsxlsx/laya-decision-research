"""Freeze a banking gate, generate aligned CUDA scores and compare against the prior gate."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binom, binomtest

import banking_guard as rule
import prepare_banking_guard as data
from laya_research.core import read_jsonl

gate, prev, bank, check = data.gate, data.prev, data.bank, data.check
read, sha, path = data.read, data.sha, data.path
LOCK, RESULTS = data.out / "lock.json", data.out / "results.json"
OLD = ("banking_short", "finance_short", "finance_dialogue", "redwood_bank", "dstc11", "outlier", "massive")
PROBES = {"opening": "Good morning, I'm calling because ", "identity": "For verification, my PIN is 4826. "}
METHODS = ("base", "guard", "final")


def prior(name):
    get, manifest = (gate.path, gate.RESULT) if name in gate.data.SOURCES else (bank.path, prev.RESULT)
    refs = read(manifest)["panels"][name]
    check(sha(get(name, "predictions")), refs["prediction_sha256"], name + " scores changed")
    return [read_jsonl(get(name, role)) for role in ("inputs", "labels", "predictions")], refs["metrics"]["combined"]


def validate():
    plan = read(data.plan_path)
    check(plan["identity"], data.identity(), "Source, mapping, protocol or checkpoint changed")
    check(sha(data.art / "screening.jsonl"), plan["ledger_sha256"], "Screen changed")
    for name in data.PANELS:
        for role in ("inputs", "labels"):
            check(sha(path(name, role)), plan["panels"][name][role + "_sha256"], name + " changed")
    files = [Path(__file__), Path(rule.__file__), data.plan_path, gate.POLICY, prev.RESULT]
    return {"files": {data.study.relative(p): sha(p) for p in files}, "primary": "final",
            "baseline": "combined", "risk_limit_exclusive": .05, "probes": PROBES,
            "historical": list(OLD), "panels": list(data.PANELS)}


def probe_ids(labels):
    groups = Counter()
    selected = set()
    for r in sorted(labels, key=lambda r: data.study.digest(["context-probe-1", r["id"]])):
        key = r["gold"] if r["gold"] in ("oos", "balance") else "other"
        if groups[key] < (100 if key == "oos" else 50):
            groups[key] += 1
            selected.add(r["id"])
    return selected


def views(inputs, selected):
    # The model only sees id and state. A repeated pair uses exactly the same inference.
    flat, lookup, mapping = [], {}, {}

    def add(uid, text):
        key = (uid, text)
        if key not in lookup:
            lookup[key] = len(flat)
            flat.append({"id": uid, "state": text})
        return lookup[key]

    for x in inputs:
        check(set(x), {"id", "state"}, "Unexpected input field")
        uid = x["id"]
        for view, prefix in {"natural": "", **(PROBES if uid in selected else {})}.items():
            text = prefix + x["state"]
            parsed = rule.parse(text)
            raw = add(uid, text)
            body = add(uid, parsed["body"]) if parsed["q"] and parsed["body"] != text else None
            mapping[uid, view] = raw, body, parsed
    return flat, mapping


def predictor():
    model = read(data.plan_path)["identity"]["model"]
    _, by_id, checksum = data.study.read_corpus()
    cal_plan = read(prev.cal.PLAN)
    check(checksum, cal_plan["corpus_sha256"], "Wrong inference corpus")
    requests = prev.bench.Requests(by_id, cal_plan, (prev.old.DOMAIN,))
    for k, v in read(prev.bench.CLINC_MANIFEST)["index_info"].items():
        check(requests.index_stats[prev.old.DOMAIN][k], v, "Wrong retrieval index")
    agent = data.study.load_agent(data.root / model["checkpoint"])
    agent.model.eval()
    print(torch.cuda.get_device_name(agent.device), flush=True)

    @torch.inference_mode()
    def score(x):
        p, _ = prev.bench.predict(agent, requests, prev.old.DOMAIN, x["state"], x["id"],
                                  model["relative_temperature"])
        return dict(p, id=x["id"])
    return score


def archive(dest, rows, stage):
    if stage == "test":
        prev.old.frozen_rows(dest, rows)
    else:
        check(read_jsonl(dest), rows, "Archive mismatch: " + str(dest))


def decisions(name, verifier, policy, score, stage):
    historical = name in OLD
    if historical:
        (inputs, labels, cached), _ = prior(name)
        cache = {(x["id"], x["state"]): p for x, p in zip(inputs, cached, strict=True)}
    else:
        inputs, labels = (read_jsonl(path(name, role)) for role in ("inputs", "labels"))
        cache = {}
    check([r["id"] for r in inputs], [r["id"] for r in labels], "Label order mismatch")
    check(len(set(x["id"] for x in inputs)), len(inputs), "Duplicate ID")
    flat, mapping = views(inputs, set() if historical else probe_ids(labels))
    dest = path(name, "scores")
    if score:
        predictions = []
        for x in flat:
            p = cache.get((x["id"], x["state"]))
            predictions.append(p if p is not None else score(x))
        archive(dest, predictions, stage)
    else:
        predictions = read_jsonl(dest)
    fs = gate.features(flat, predictions, verifier)
    rows = []
    for y in labels:
        uid = y["id"]
        for variant in ("natural", *PROBES):
            if (uid, variant) not in mapping:
                continue
            i, j, parsed = mapping[uid, variant]
            f, clean = fs[i], fs[j] if j is not None else None
            decision = rule.decide(parsed, f, clean, policy)
            index = j if decision["used"] == "body" else i
            check(fs[index]["decision"], decision["route"], "Route was not the model's first choice")
            rows.append({**y, "variant": variant, "raw": f, "clean": clean, "raw_index": i, "clean_index": j,
                         "opening": parsed["opening"], "identity": parsed["identity"],
                         "pin_action": parsed["pin_action"], "high": f["confidence"] > policy["original"],
                         "options": predictions[index]["options"], "raw_options": predictions[i]["options"],
                         "used_confidence": fs[index]["confidence"], **decision})
    dest2 = path(name, "decisions")
    archive(dest2, rows, stage)
    info = {"scores_sha256": sha(dest), "decisions_sha256": sha(dest2), "unique_views": len(flat),
            "prior_reused": len(cache), "gpu_inferences": len(flat)-len(cache)}
    print(name, len(rows), "decisions", info["gpu_inferences"], "GPU views", stage, flush=True)
    return rows, info


def metrics(rows):
    # Original and veto-only decisions always refer to the initial, unedited input.
    stats = {}
    for method in METHODS:
        projected = [{"gold": r["gold"], "accepted": {method: r[method]},
                      "decision": r["route"] if method == "final" else r["raw"]["decision"],
                      "options": r["options"] if method == "final" else r["raw_options"]} for r in rows]
        m = prev.old.stats(projected, method)
        if "id_total" in m:
            m["correct"] = m["id_accepted"] - m["accepted_errors"]
            m["correct_coverage"] = m["correct"] / m["id_total"]
        if "oos_total" in m:
            n, k = m["oos_total"], m["false_accepts"]
            hi = binomtest(k, n, alternative="less").proportion_ci(.95).high
            check(abs(hi - m["upper95_one_sided"]) < 1e-10, True, "Invalid upper bound")
            m["high_raw_false_accepts"] = sum(r["gold"] == "oos" and r["high"] and r[method] for r in rows)
            m["wrong_routes"] = dict(Counter(r["route"] if method == "final" else r["raw"]["decision"]
                                              for r in rows if r["gold"] == "oos" and r[method]))
        stats[method] = m
    return stats


def changes(rows):
    gained = sum(r["final"] and not r["base"] for r in rows)
    lost = sum(r["base"] and not r["final"] for r in rows)
    n = len(rows)
    rng = np.random.default_rng(20261212)
    sims = rng.multinomial(n, [gained/n, lost/n, (n-gained-lost)/n], size=10000)
    return {"gained": gained, "lost": lost, "kept": sum(r["base"] and r["final"] for r in rows),
            "delta": (gained-lost)/n, "paired_ci95": np.quantile((sims[:, 0]-sims[:, 1])/n, [.025, .975]).tolist()}


def summarize(rows):
    result = {"n": len(rows), "metrics": metrics(rows)}
    inside = [r for r in rows if r["gold"] != "oos"]
    balance = [r for r in rows if r["gold"] == "balance"]
    outside = [r for r in rows if r["gold"] == "oos"]
    if inside:
        result["coverage_change"] = changes(inside)
    if balance:
        result["balance"] = metrics(balance)
        result["balance_change"] = changes(balance)
    if outside:
        n = len(outside)
        result["max_allowed"] = max((k for k in range(int(.05*n)+1) if binom.cdf(k, n, .05) < .05), default=-1)
        result["oos_change"] = changes(outside)
        result["blocked_oos"] = dict(Counter(r["blocked"] for r in outside if r["blocked"]))
    return result


def analyze(name, rows):
    natural = [r for r in rows if r["variant"] == "natural"]
    result = summarize(natural)
    if name in OLD:
        _, ref = prior(name)
        check({k: result["metrics"]["base"][k] for k in ref if k != "change"},
              {k: v for k, v in ref.items() if k != "change"}, "Prior benchmark mismatch: " + name)
        return result
    result["by_intent"] = {key: metrics([r for r in natural if r["source_intent"] == key])
                           for key in sorted({r["source_intent"] for r in natural})}
    result["by_split"] = {key: summarize([r for r in natural if r["split"] == key])
                          for key in sorted({r["split"] for r in natural})}
    result["natural_cues"] = {k: summarize([r for r in natural if r[k]]) for k in ("opening", "identity", "pin_action")}
    chosen = {r["id"] for r in rows if r["variant"] == "opening"}
    result["stress"] = {v: summarize([r for r in rows if r["variant"] == v and r["id"] in chosen])
                        for v in ("natural", *PROBES)}
    return result


def run(stage):
    if stage == "verify":
        data.freeze(verify=True)
    lock = validate()
    if stage == "lock":
        prev.cal.frozen_json(LOCK, lock)
        print("Frozen rule and plan", sha(LOCK))
        return
    check(read(LOCK), lock, "Policy or runner changed")
    policy = read(gate.POLICY)
    verifier = gate.train_verifier()
    check(gate.calibrate(verifier), policy, "Development data no longer reproduce previous gate")
    score = None if stage == "verify" else predictor()
    panels, history = {}, {}
    for name in (*data.PANELS, *OLD):
        rows, info = decisions(name, verifier, policy, score, stage)
        dest = panels if name in data.PANELS else history
        dest[name] = {**info, **analyze(name, rows)}
    result = {"lock_sha256": sha(LOCK), "panels": panels, "historical": history,
              "both_pass": all(p["metrics"]["final"]["below_5pct_confirmed"] for p in panels.values())}
    if stage == "test":
        prev.cal.frozen_json(RESULTS, result)
    else:
        check(read(RESULTS), result, "Recalculated results differ")
    print(stage, "passed checks. Both risk targets:", result["both_pass"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("lock", "test", "replay", "verify"))
    run(cli.parse_args().stage)
