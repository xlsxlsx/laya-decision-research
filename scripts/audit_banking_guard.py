"""Independent score recount, multiplicity sensitivity and one post-hoc diagnostic. Python 3.10+."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/banking_guard"
ART = ROOT / "artifacts/banking_guard"
EXTRA = OUT / "sensitivity.json"


def require(condition, label):
    if not condition:
        raise ValueError(f"Mismatch: {label}")


def read(p, digest=None):
    raw = p.read_bytes()
    if digest:
        require(hashlib.sha256(raw).hexdigest() == digest, p)
    return [json.loads(s) for s in raw.splitlines()] if p.suffix == ".jsonl" else json.loads(raw)


def cdf(k, n, p):
    return math.fsum(math.comb(n, i) * p**i * (1-p)**(n-i) for i in range(k+1))


def bound(k, n, alpha=.05):
    lo, hi = 0., 1.
    for _ in range(60):
        p = (lo + hi) / 2
        if cdf(k, n, p) > alpha:
            lo = p
        else:
            hi = p
    return hi


def old_gate(f, policy):
    p, label = f["confidence"], f["decision"]
    agree = label == f["svm_label"] and f["svm_score"] > policy["svm_threshold"]
    return p > policy["original"] or (p > .75 and (agree or (label == "balance" and f["balance_cue"])))


def check_trace(d, scores, policy):
    for field, idx in [("raw", "raw_index"), ("clean", "clean_index")]:
        f = d[field]
        if not f:
            require(field == "clean" and d[idx] is None, "unexpected missing view")
            continue
        p = scores[d[idx]]
        probs = p["probabilities"]
        require(p["id"] == f["id"] == d["id"], "id")
        require(len(probs) == len(p["options"]) == len(set(p["options"])) == 8 and
                min(probs) >= 0 and abs(sum(probs)-1) < 1e-10, "probabilities")
        require(p["confidence"] == max(probs) == f["confidence"] and
                p["decision"] == p["options"][probs.index(max(probs))] == f["decision"], "model winner")
    require(d["base"] == old_gate(d["raw"], policy), "baseline")
    require(d["high"] == (d["raw"]["confidence"] > policy["original"]), "high confidence")
    require(d["guard"] == (d["base"] and not d["blocked"]), "guard")
    require(d["final"] == (d["used"] != "reject") and d["guard"] == (d["used"] == "kept"), "policy")
    f = d["clean"] if d["used"] == "body" else d["raw"]
    require(f["decision"] == d["route"] and f["confidence"] == d["used_confidence"], "new route")
    if d["final"] and not d["guard"]:
        require(d["route"] in d["anchors"] and f["confidence"] > .75 and
                (old_gate(f, policy) or f["svm_label"] == d["route"]), "recovery")


def count(rows, key):
    oos = [d for d in rows if d["gold"] == "oos"]
    inside = [d for d in rows if d["gold"] != "oos"]
    n, k = len(oos), sum(d[key] for d in oos)
    kept = [d for d in inside if d[key]]
    correct = sum((d["raw"]["decision"] if key in ("base", "guard") else d["route"]) == d["gold"] for d in kept)
    m = {}
    if n:
        m.update(oos_total=n, false_accepts=k, upper95_one_sided=bound(k, n),
                 high_raw_false_accepts=sum(d[key] and d["high"] for d in oos))
    if inside:
        m.update(id_total=len(inside), id_accepted=len(kept), id_coverage=len(kept)/len(inside),
                 correct=correct, correct_coverage=correct/len(inside), accepted_errors=len(kept)-correct)
    return m


def match(rows, metrics):
    for key in ("base", "guard", "final"):
        for field, value in count(rows, key).items():
            require(abs(metrics[key][field] - value) < 1e-10, (key, field))


def analyze(panel, result, plan, policy):
    ys = read(ART / f"{panel}_labels.jsonl", plan["panels"][panel]["labels_sha256"])
    scores = read(ART / f"{panel}_scores.jsonl", result["scores_sha256"])
    rows = read(ART / f"{panel}_decisions.jsonl", result["decisions_sha256"])
    labels = {r["id"]: r for r in ys}
    pairs = {(r["id"], r["variant"]) for r in rows}
    require(len(pairs) == len(rows) and len(labels) == len(ys), "duplicate records")
    require(len(scores) == result["gpu_inferences"], "view count")
    for d in rows:
        require(all(d[k] == v for k, v in labels[d["id"]].items()), "label alignment")
        check_trace(d, scores, policy)
        # This restricted second pass is exploratory, outside the locked comparison.
        d["strict_body"] = d["guard"] or (d["used"] == "body" and old_gate(d["clean"], policy))
    originals = [d for d in rows if d["variant"] == "natural"]
    require(len(originals) == len(ys) == result["n"], "primary size")
    match(originals, result["metrics"])
    match([d for d in originals if d["gold"] == "balance"], result["balance"])
    for k, v in result["by_intent"].items():
        match([d for d in originals if d["source_intent"] == k], v)
    for k, v in result["by_split"].items():
        match([d for d in originals if d["split"] == k], v["metrics"])
    for k, v in result["natural_cues"].items():
        match([d for d in originals if d[k]], v["metrics"])
    idx = {d["id"] for d in rows if d["variant"] == "identity"}
    require(idx == {d["id"] for d in rows if d["variant"] == "opening"}, "unpaired probes")
    changes = {}
    for variant in ("natural", "opening", "identity", "all_originals"):
        group = originals if variant == "all_originals" else [
            d for d in rows if d["variant"] == variant and d["id"] in idx]
        balance = [d for d in group if d["gold"] == "balance"]
        if variant != "all_originals":
            match(group, result["stress"][variant]["metrics"])
            match(balance, result["stress"][variant]["balance"])
        changes[variant] = {"metrics": count(group, "strict_body"), "balance": count(balance, "strict_body")}
    uppers = {}
    for method in ("base", "guard", "final"):
        m = count(originals, method)
        k, n = m["false_accepts"], m["oos_total"]
        require(m["upper95_one_sided"] < .05 if result["metrics"][method]["below_5pct_confirmed"]
                else m["upper95_one_sided"] >= .05, "pass flag")
        if method != "base":
            uppers[method] = bound(k, n, .05/4)
        print(f"{panel:10} {method:6} OOS {k}/{n} upper {m['upper95_one_sided']:.3%} "
              f"ID {m['id_accepted']}/{m['id_total']} correct {m['correct']}")
    n = result["metrics"]["base"]["oos_total"]
    require(max(k for k in range(int(.05*n)+1) if cdf(k, n, .05) < .05) == result["max_allowed"], "risk budget")
    added = Counter(d["source_intent"] + " -> " + d["route"] for d in originals
                    if d["gold"] == "oos" and d["final"] and not d["guard"])
    return {"bonferroni_upper_98_75": uppers, "exploratory_body_with_old_cut": changes,
            "false_accepts_added_by_recovery": dict(added)}


def main(write=False):
    result = read(OUT / "results.json")
    lock = read(OUT / "lock.json", result["lock_sha256"])
    plan = read(OUT / "plan.json", lock["files"]["reports/banking_guard/plan.json"])
    name = "reports/rejection_coverage/policy.json"
    policy = read(ROOT / name, lock["files"][name])
    extra = {p: analyze(p, result["panels"][p], plan, policy) for p in lock["panels"]}
    gpu = sum(v["gpu_inferences"] for v in result["panels"].values())
    for name in lock["historical"]:
        hist = result["historical"][name]
        ds = read(ART / f"{name}_decisions.jsonl", hist["decisions_sha256"])
        scores = read(ART / f"{name}_scores.jsonl", hist["scores_sha256"])
        require(len(ds) == hist["n"] == hist["prior_reused"], "historical rows")
        require(len(scores) == hist["gpu_inferences"] + len(ds), "historical view count")
        for d in ds:
            check_trace(d, scores, policy)
        match(ds, hist["metrics"])
        gpu += hist["gpu_inferences"]
        pin = [d for d in ds if d["gold"] == "pin_change"]
        incidental = [d for d in ds if d["identity"] and d["gold"] == "oos"
                      and d["raw"]["decision"] == "pin_change" and d["base"]]
        if pin or incidental:
            print(name, "PIN accepted before/guard/total", sum(d["base"] for d in pin),
                  sum(d["guard"] for d in pin), len(pin), "incidental PIN errors blocked",
                  sum(not d["guard"] for d in incidental))
    print("Unique model evaluations excluding previously archived requests:", gpu)
    require(result["both_pass"] == all(p["metrics"]["final"]["below_5pct_confirmed"]
                                       for p in result["panels"].values()), "primary verdict")
    if write and not EXTRA.exists():
        EXTRA.write_text(json.dumps(extra, indent=2) + "\n", encoding="utf8")
    require(read(EXTRA) == extra, "supplementary analysis")
    print("All fresh decisions and variants verified. Locked full policy passes both:", result["both_pass"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    main(cli.parse_args().write)
