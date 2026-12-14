"""Recount the banking study from archived decisions using only Python 3.10+."""

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/banking_transfer"
ART = ROOT / "artifacts/banking_transfer"


def require(test, where):
    if not test:
        raise ValueError(f"Mismatch: {where}")


def read(path, digest=None):
    raw = path.read_bytes()
    if digest:
        require(hashlib.sha256(raw).hexdigest() == digest, path)
    return [json.loads(s) for s in raw.splitlines()] if path.suffix == ".jsonl" else json.loads(raw)


def cdf(k, n, p):
    return math.fsum(math.comb(n, j) * p**j * (1-p)**(n-j) for j in range(k+1))


def upper(k, n):
    lo, hi = 0., 1.
    for _ in range(60):
        x = (lo + hi) / 2
        if cdf(k, n, x) > .05:
            lo = x
        else:
            hi = x
    return hi


def decide(d, policy):
    p = d["confidence"]
    agree = p > .75 and d["decision"] == d["svm_label"] and d["svm_score"] > policy["svm_threshold"]
    balance = p > .75 and d["decision"] == "balance" and d["balance_cue"]
    keep = p > policy["original"]
    require(d["accepted"] == dict(original=keep, agreement=keep or agree, combined=keep or agree or balance),
            d["id"])


def recount(name, rows, metrics):
    inside = [r for r in rows if r["gold"] != "oos"]
    outside = [r for r in rows if r["gold"] == "oos"]
    line = [name]
    passed = None
    for key in ("original", "agreement", "combined"):
        m = metrics[key]
        if outside:
            n = len(outside)
            k = sum(r["accepted"][key] for r in outside)
            u = upper(k, n)
            require((k, n, k/n) == (m["false_accepts"], m["oos_total"], m["false_accept_rate"]), name)
            require(abs(u - m["upper95_one_sided"]) < 1e-10 and (u < .05) == m["below_5pct_confirmed"], name)
            if key == "combined":
                limit = max(j for j in range(int(.05*n) + 1) if cdf(j, n, .05) < .05)
                line.append(f"OOS {k}/{n} upper {u:.2%} allowable {limit}")
                passed = u < .05
        if inside:
            kept = [r for r in inside if r["accepted"][key]]
            correct = sum(r["gold"] == r["decision"] for r in kept)
            require((len(kept), len(inside), len(kept)-correct) ==
                    (m["id_accepted"], m["id_total"], m["accepted_errors"]), name)
            require(len(kept)/len(inside) == m["id_coverage"] and
                    correct/len(inside) == m["correct_coverage"], name)
            line.append(f"{key} {len(kept)}/{len(inside)} correct {correct}")
    print(" | ".join(line))
    return passed


def main():
    diag = read(OUT / "diagnostics.json")
    results = read(OUT / "results.json", diag["results_sha256"])
    lock = read(OUT / "lock.json", results["lock_sha256"])
    policy = read(ROOT / "reports/rejection_coverage/policy.json", lock["policy_sha256"])
    plan = read(OUT / "plan.json", lock["plan_sha256"])
    prior_file = "reports/rejection_coverage/results.json"
    prior = read(ROOT / prior_file, plan["identity"]["files"][prior_file])
    old = read(ROOT / "artifacts/rejection_coverage/dstc11_decisions.jsonl",
               prior["panels"]["dstc11"]["decision_sha256"])
    originals = {("dstc11", r["id"]): r for r in old}
    tests = {}
    for name, panel in results["panels"].items():
        labels = read(ART / f"{name}_labels.jsonl", plan["panels"][name]["labels_sha256"])
        preds = read(ART / f"{name}_predictions.jsonl", panel["prediction_sha256"])
        rows = read(ART / f"{name}_decisions.jsonl", panel["decision_sha256"])
        for l, p, d in zip(labels, preds, rows, strict=True):
            require(all(d[k] == v for k, v in l.items()) and p["id"] == d["id"], name)
            probs = p["probabilities"]
            require(len(probs) == len(set(p["options"])) == len(p["options"]) == 8 and
                    min(probs) >= 0 and abs(sum(probs)-1) < 1e-10 and p["options"] == d["options"], name)
            require(max(probs) == d["confidence"] == p["confidence"] and
                    p["options"][probs.index(max(probs))] == p["decision"] == d["decision"], name)
            decide(d, policy)
            require((name, d["id"]) not in originals, name)
            originals[name, d["id"]] = d
        if name == "negative_balance":
            for key, counts in panel["accepted_as"].items():
                require(Counter(d["decision"] for d in rows if d["accepted"][key]) == counts, key)
            print(name, len(rows), panel["accepted_as"]["combined"])
            continue
        passed = recount(name, rows, panel["metrics"])
        if name in plan["primary"]:
            tests[name] = passed
        if "inside_by_gold" in panel:
            recount(name + "/balance", [r for r in rows if r["gold"] == "balance"],
                    panel["inside_by_gold"]["balance"])
    require(len(tests) == 4 and all(tests.values()) == results["all_four_pass"], "primary results")
    subset = [r for (p, uid), r in originals.items() if p == "banking_short" and
              uid != diag["excluded_id_for_sensitivity"] and r["gold"] == "oos"]
    sensitivity = upper(sum(r["accepted"]["combined"] for r in subset), len(subset))
    require(abs(sensitivity - diag["banking_short_excluding_one"]["upper95_one_sided"]) < 1e-10, "sensitivity")
    edited = read(ART / "ablation_decisions.jsonl", diag["decision_sha256"])
    pairs = defaultdict(list)
    for d in edited:
        decide(d, policy)
        r = originals[d["panel"], d["id"]]
        scope = "outside" if r["gold"] == "oos" else "inside"
        pairs[d["panel"], d["cue"], scope].append((r["accepted"]["combined"], d["accepted"]["combined"]))
    for (name, cue, scope), seq in pairs.items():
        m = diag["token_ablation"][name][cue][scope]
        require((len(seq), sum(a for a, b in seq), sum(b for a, b in seq),
                 seq.count((True, False)), seq.count((False, True))) ==
                (m["n"], m["before"], m["after"], m["lost"], m["added"]), (name, cue, scope))
    require(len(edited) == diag["n_pairs"], "ablations")
    print(f"Verified {len(originals)-len(old)} requests, {len(edited)} ablations, {sum(tests.values())}/4 passed.")


if __name__ == "__main__":
    main()
