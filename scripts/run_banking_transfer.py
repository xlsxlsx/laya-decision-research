"""Lock, score and audit the unchanged CLINC gate on other banking scenarios."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from scipy.stats import binom, binomtest

import prepare_banking_transfer as bank
from laya_research.core import read_jsonl

gate, check, sha, read, path = bank.gate, bank.check, bank.sha, bank.read, bank.path
bench, cal, old, study = gate.bench, gate.cal, gate.old, gate.study
LOCK = bank.OUT / "lock.json"
RESULT = bank.OUT / "results.json"
COMMON = {
    "open": {"OpenBankingAccount", "OpenAccount"}, "address": {"UpdateStreetAddress"},
    "close": {"CloseBankAccount", "CloseAccount"}, "phone": {"UpdatePhoneNumber"},
    "email": {"UpdateEmail"}, "hours": {"GetBranchHours"},
}


def validate():
    plan = read(bank.PLAN)
    check(plan["identity"], bank.identity(), "Source, policy, model or protocol changed")
    check(plan["primary"], list(bank.PRIMARY), "Primary set changed")
    check(sha(bank.ART / "screening.jsonl"), plan["screening_sha256"], "Screening changed")
    for panel in bank.PANELS:
        for role in ("inputs", "labels"):
            check(sha(path(panel, role)), plan["panels"][panel][role + "_sha256"], "Changed " + panel)
    return {"plan_sha256": sha(bank.PLAN), "runner_sha256": sha(Path(__file__)),
            "policy_sha256": sha(gate.POLICY), "primary": "combined", "upper_strictly_below": .05}


def predict(model, replay):
    _, by_id, checksum = study.read_corpus()
    cal_plan = read(cal.PLAN)
    check(checksum, cal_plan["corpus_sha256"], "Unexpected corpus")
    requests = bench.Requests(by_id, cal_plan, (old.DOMAIN,))
    for key, value in read(bench.CLINC_MANIFEST)["index_info"].items():
        check(requests.index_stats[old.DOMAIN][key], value, "Unexpected index")
    agent = study.load_agent(bank.ROOT / model["checkpoint"])
    agent.model.eval()
    device = next(agent.model.parameters()).device
    check(device.type, "cuda", "CUDA required for frozen inference")
    print(torch.cuda.get_device_name(device), flush=True)
    with torch.inference_mode():
        for panel in bank.PANELS:
            predictions = []
            for r in read_jsonl(path(panel, "inputs")):
                check(set(r), {"id", "state"}, "Labels in inference inputs")
                p, _ = bench.predict(agent, requests, old.DOMAIN, r["state"], r["id"], model["relative_temperature"])
                predictions.append(dict(p, id=r["id"]))
            dest = path(panel, "predictions")
            if replay:
                check(read_jsonl(dest), predictions, "GPU prediction mismatch: " + panel)
            else:
                old.frozen_rows(dest, predictions)
            print(panel, len(predictions), "matched" if replay else "scored", flush=True)


def branch(r):
    accepted = r["accepted"]
    if accepted["original"]:
        return "original"
    if accepted["agreement"]:
        return "svm_added"
    return "balance_added" if accepted["combined"] else "rejected"


def risk(rows):
    check(all(r["gold"] == "oos" for r in rows), True, "Wrong risk denominator")
    m = old.stats(rows, "combined")
    mistakes = [r for r in rows if r["accepted"]["combined"]]
    k, n = m["false_accepts"], m["oos_total"]
    high = binomtest(k, n, alternative="less").proportion_ci(.95).high
    low = binomtest(k, n, alternative="greater").proportion_ci(.95).low
    check(abs(high - m["upper95_one_sided"]) < 1e-10, True, "Inconsistent upper limit")
    return {**m, "lower95_one_sided": low,
            "by_branch": dict(Counter(map(branch, mistakes))),
            "destinations": dict(Counter(r["decision"] for r in mistakes))}


def statistics(rows):
    if any(r["gold"] == "boundary" for r in rows):
        check({r["gold"] for r in rows}, {"boundary"}, "Mixed boundary panel")
        return {"n": len(rows), "by_branch": dict(Counter(map(branch, rows))),
                "accepted_as": {key: dict(Counter(r["decision"] for r in rows if r["accepted"][key]))
                                for key in gate.METHODS}}
    inside = [r for r in rows if r["gold"] != "oos"]
    outside = [r for r in rows if r["gold"] == "oos"]
    metrics = gate.summarize(rows) if inside else {m: old.stats(rows, m) for m in gate.METHODS}
    result = {"metrics": metrics}
    if outside:
        result["risk"] = risk(outside)
        for m in metrics.values():
            n, k, u = m["oos_total"], m["false_accepts"], m["upper95_one_sided"]
            if k < n:
                check(abs(binom.cdf(k, n, u) - .05) < 1e-9, True, "Invalid Clopper-Pearson limit")
        result["outside_by_intent"] = {
            key: risk([r for r in outside if r["source_intent"] == key])
            for key in sorted({r["source_intent"] for r in outside})
        }
    if inside:
        result["inside_by_gold"] = {
            label: gate.summarize([r for r in inside if r["gold"] == label])
            for label in sorted({r["gold"] for r in inside})
        }
        result["accepted_errors"] = dict(Counter(
            r["gold"] + " -> " + r["decision"] for r in inside
            if r["accepted"]["combined"] and r["gold"] != r["decision"]))
    return result


def common_mix(rows):
    groups = {k: [r for r in rows if r["source_intent"] in intents] for k, intents in COMMON.items()}
    stats = {k: risk(rs) for k, rs in groups.items()}
    return {"groups": stats, "equal_weight_far": sum(v["false_accept_rate"] for v in stats.values()) / len(stats),
            "open_or_address": risk(groups["open"] + groups["address"])}


def evaluate(verifier, policy, verify):
    panels, diagnostic = {}, {}
    for name in bank.PANELS:
        prediction_file, decision_file = path(name, "predictions"), path(name, "decisions")
        predictions = read_jsonl(prediction_file)
        features = gate.features(read_jsonl(path(name, "inputs")), predictions, verifier)
        rows = []
        for label, p, f in zip(read_jsonl(path(name, "labels")), predictions, features, strict=True):
            check(label["id"], f["id"], "Label does not match prediction")
            accepted = gate.decisions(f, policy["original"], policy["svm_threshold"])
            check(accepted["original"] <= accepted["agreement"] <= accepted["combined"], True, "Lost accept")
            rows.append({**label, **f, "options": p["options"], "accepted": accepted})
        if verify:
            check(read_jsonl(decision_file), rows, "Per-request decision changed")
        else:
            old.frozen_rows(decision_file, rows)
        panels[name] = {**statistics(rows), "prediction_sha256": sha(prediction_file),
                        "decision_sha256": sha(decision_file)}
        if name in bank.DSTC:
            diagnostic[name] = common_mix(rows)
        print(name, panels[name].get("metrics", {}).get("combined", panels[name].get("by_branch")), flush=True)
    prior = read(gate.RESULT)["panels"]
    ref = gate.path("dstc11", "decisions")
    check(sha(ref), prior["dstc11"]["decision_sha256"], "Prior stress panel changed")
    rows = read_jsonl(ref)
    check(gate.summarize(rows), prior["dstc11"]["metrics"], "Historical mismatch")
    diagnostic["historical_banking_dialogue"] = common_mix(rows)
    result = {"lock_sha256": sha(LOCK), "panels": panels, "common_mix": diagnostic,
              "prior_combined": {p: prior[p]["metrics"]["combined"] for p in bank.data.SOURCES},
              "all_four_pass": all(panels[k]["risk"]["below_5pct_confirmed"] for k in bank.PRIMARY)}
    if verify:
        check(read(RESULT), result, "Recomputed results differ")
        print("Verified frozen inputs, predictions, route decisions, per-panel bounds and subgroups.")
    else:
        cal.frozen_json(RESULT, result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("lock", "test", "verify", "replay"))
    stage = cli.parse_args().stage
    if stage == "verify":
        bank.freeze(verify=True)
    lock = validate()
    if stage == "lock":
        cal.frozen_json(LOCK, lock)
        print(lock)
    else:
        check(read(LOCK), lock, "Experiment configuration changed")
        policy = read(gate.POLICY)
        verifier = gate.train_verifier()
        check(gate.calibrate(verifier), policy, "Development data do not reproduce archived policy")
        if stage != "verify":
            predict(read(bank.PLAN)["identity"]["model"], stage == "replay")
        evaluate(verifier, policy, stage != "test")
