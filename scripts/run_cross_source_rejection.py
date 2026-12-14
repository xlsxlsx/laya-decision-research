"""Calibrate one maximum-probability gate on two sources and replay its held-out decisions."""

import argparse
import csv
from collections import Counter, defaultdict

import numpy as np
import torch
from scipy.stats import binom, binomtest

import run_final_scope_blind as old
from laya_research.core import read_jsonl

study, bench, calibration = old.study, old.bench, old.calibration
ROOT = study.ROOT
OUT = ROOT / "reports/cross_source_rejection"
ART = ROOT / "artifacts/cross_source_rejection"
PROTOCOL = ROOT / "docs/cross_source_rejection_protocol.md"
PLAN = OUT / "plan.json"
POLICY = OUT / "policy.json"
SOURCES = ("massive", "clinc")
SCORE = "max_probability"
ROLES = {("massive", "test"): "new_blind", ("clinc", "test"): "historical_replay"}
read, sha, norm = old.read_json, study.sha256_file, old.normalized


def file_for(source, role, kind):
    return ART / f"{source}_{role}_{kind}.jsonl"


def check(value, expected, message):
    if value != expected:
        raise ValueError(message)


def counts(rows):
    outside = sum(r["gold"] == "oos" for r in rows)
    return {"in_scope": len(rows) - outside, "out_of_scope": outside}


def freeze_identity():
    selected = read(calibration.SELECTION)["selected_model"]
    weights = study.model_hashes(ROOT / selected["checkpoint"])
    temps = read(calibration.TEMPERATURES)
    check(weights, selected["checkpoint_hashes"], "Wrong final model")
    check(weights, temps["checkpoint_sha256"], "Wrong temperature checkpoint")
    check(sha(calibration.SELECTION), temps["selection_sha256"], "Temperature selection changed")
    return {"checkpoint": selected["checkpoint"], "hashes": weights,
            "selection_sha256": sha(calibration.SELECTION), "temperatures_sha256": sha(calibration.TEMPERATURES),
            "relative_temperature": temps["by_domain"][old.DOMAIN]["relative_temperature"],
            "clinc_manifest_sha256": sha(bench.CLINC_MANIFEST), "calibration_plan_sha256": sha(calibration.PLAN)}


def clinc_exhaustion(full, plus):
    # Identify actual exposures by source ID or frozen text. No probabilities enter the inventory.
    source = {r["id"]: norm(r["state"]) for r in read_jsonl(ROOT / "data/processed/clinc150_oos.jsonl")}
    used = set()
    evidence = {}
    for role in ("fit", "extra"):
        path = old.ART / f"{role}_cases.jsonl"
        used.update(norm(r["state"]) for r in read_jsonl(path) if r["gold"] == "oos")
        evidence[study.relative(path)] = sha(path)
    for path in (ROOT / "artifacts/clinc150/calibration_oos/oos_validation_logits.jsonl",
                 ROOT / "artifacts/final_model_scope/final/out_of_scope_predictions.jsonl"):
        used.update(source[r["id"]] for r in read_jsonl(path))
        evidence[study.relative(path)] = sha(path)
    official = {}
    for key, data in (("full", full), ("plus", plus)):
        for split in ("oos_train", "oos_val", "oos_test"):
            texts = {norm(s) for s, label in data[split] if label == "oos"}
            official[f"{key}/{split}"] = {"unique_texts": len(texts), "previously_unused": len(texts - used)}
    return {"panels": official, "evidence_sha256": evidence}


def frozen_panels():
    for path, digest in old.SOURCE_HASHES.items():
        check(sha(path), digest, f"Changed upstream data: {path}")
    full, plus = (read(old.CLINC / f"data_{name}.json") for name in ("full", "oos_plus"))
    bank = set()
    for split in ("train", "test"):
        with (old.BANKING / f"{split}.csv").open(encoding="utf8") as fp:
            bank.update(norm(r["text"]) for r in csv.DictReader(fp))
    all_project, project_fit = set(), set()
    for release in ("expanded_decision_corpus_manifest", "expanded_decision_corpus_v2_manifest"):
        manifest = read(ROOT / f"reports/{release}.json")
        path = ROOT / manifest["corpus"]
        check(sha(path), manifest["corpus_sha256"], "Corpus changed")
        for r in read_jsonl(path):
            key = norm(r["state"])
            all_project.add(key)
            if r["split"] in ("train", "calibration"):
                project_fit.add(key)
    clinc_texts = {norm(s) for rows in plus.values() for s, _ in rows}
    clinc_texts.update(norm(s) for rows in full.values() for s, _ in rows)
    dev_path = old.ART / "dev_cases.jsonl"
    check(sha(dev_path), read(old.PLAN)["panels"]["dev"]["sha256"], "Original MASSIVE dev changed")
    cells = {("massive", "dev"): read_jsonl(dev_path)}
    massive = read_jsonl(old.MASSIVE)
    blocked = all_project | bank | clinc_texts | {norm(r["utt"]) for r in massive if r["partition"] != "train"}
    templates = {old.template(r) for r in massive if r["partition"] != "train"}
    seen = Counter()
    training = []
    for r in sorted((r for r in massive if r["partition"] == "train"), key=lambda x: int(x["id"])):
        seen[r["intent"]] += 1
        if seen[r["intent"]] <= 5:
            blocked.add(norm(r["utt"]))
            templates.add(old.template(r))
        else:
            training.append(r)
    blind = []
    for r in sorted(training, key=lambda x: study.digest(["cross-source-gate-v1", x["id"]])):
        text, pattern = norm(r["utt"]), old.template(r)
        gold = old.gold(r, text)
        if gold is None or not text or text in blocked or pattern in templates:
            continue
        blind.append(old.case("massive-en:" + r["id"], r["utt"], gold, r["intent"], "train"))
        blocked.add(text)
        templates.add(pattern)
    cells["massive", "test"] = blind

    blocked = bank | project_fit | {norm(r["state"]) for r in cells["massive", "dev"]}
    for name in ("train", "oos_train"):
        blocked.update(norm(s) for records in (full, plus) for s, _ in records[name])
    for role, split in (("dev", "val"), ("test", "test")):
        items = [(old.case(f"clinc150:{part}:{i:05}", s, label, label, part), norm(s))
                 for part in (split, "oos_" + split) for i, (s, label) in enumerate(full[part])]
        labels = defaultdict(set)
        for r, key in items:
            labels[key].add(r["gold"])
        keep = []
        for r, key in items:
            if key and key not in blocked and len(labels[key]) == 1:
                keep.append(r)
                blocked.add(key)
        blocked.update(labels)
        cells["clinc", role] = keep

    keys = [norm(r["state"]) for rows in cells.values() for r in rows]
    check(len(set(keys)), len(keys), "Normalized text overlap within or between panels")
    return cells, clinc_exhaustion(full, plus)


def prepare():
    cells, exhausted = frozen_panels()
    entries = {}
    for (source, role), rows in cells.items():
        path = file_for(source, role, "cases")
        old.frozen_rows(path, rows)
        entries[f"{source}_{role}"] = {"sha256": sha(path), **counts(rows),
                                      "status": ROLES.get((source, role), "threshold_development")}
    plan = {"protocol_sha256": sha(PROTOCOL), "script_sha256": sha(ROOT / "scripts/run_cross_source_rejection.py"),
            "scope_mapping_sha256": sha(ROOT / "scripts/run_final_scope_blind.py"),
            "source_sha256": {study.relative(p): h for p, h in old.SOURCE_HASHES.items()},
            "model": freeze_identity(), "panels": entries, "clinc_inventory": exhausted}
    calibration.frozen_json(PLAN, plan)
    print(entries, flush=True)


def load_plan():
    plan = read(PLAN)
    check(sha(PROTOCOL), plan["protocol_sha256"], "Protocol changed")
    check(sha(ROOT / "scripts/run_cross_source_rejection.py"), plan["script_sha256"], "Experiment code changed")
    check(sha(ROOT / "scripts/run_final_scope_blind.py"), plan["scope_mapping_sha256"], "Mapping changed")
    check(freeze_identity(), plan["model"], "Model changed")
    return plan


def cases(plan, source, role):
    path = file_for(source, role, "cases")
    check(sha(path), plan["panels"][f"{source}_{role}"]["sha256"], "Cases changed")
    return read_jsonl(path)


def score_requests(plan, role):
    _, by_id, digest = study.read_corpus()
    cal_plan = read(calibration.PLAN)
    check(digest, cal_plan["corpus_sha256"], "Corpus changed")
    agent = study.load_agent(ROOT / plan["model"]["checkpoint"])
    agent.model.eval()
    requests = bench.Requests(by_id, cal_plan, (old.DOMAIN,))
    manifest = read(bench.CLINC_MANIFEST)
    for k, v in manifest["index_info"].items():
        check(requests.index_stats[old.DOMAIN][k], v, "Retrieval mismatch")
    with torch.inference_mode():
        for source in SOURCES:
            inputs = [(r["id"], r["state"]) for r in cases(plan, source, role)]
            predictions = []
            for request_id, state in inputs:
                answer, _ = bench.predict(agent, requests, old.DOMAIN, state, request_id, plan["model"]["relative_temperature"])
                predictions.append(dict(answer, id=request_id))
            old.frozen_rows(file_for(source, role, "predictions"), predictions)
            print(f"Scored {len(predictions)} {source}/{role} requests", flush=True)


def predictions(plan, source, role):
    rows = cases(plan, source, role)
    pred = read_jsonl(file_for(source, role, "predictions"))
    for r, p in zip(rows, pred, strict=True):
        check(p["id"], r["id"], "Unpaired prediction")
        probs = np.array(p["probabilities"], dtype=float)
        if (len(probs) != 8 or len(set(p["options"])) != 8 or not np.isfinite(probs).all()
                or min(probs) < 0 or abs(probs.sum()-1) > 1e-10):
            raise ValueError(f"Invalid probabilities: {r['id']}")
        check(p["options"][probs.argmax()], p["decision"], "Predicted label mismatch")
        check(float(probs.max()), p["confidence"], "Confidence mismatch")
    return rows, pred


def threshold_policy(plan):
    candidates = {}
    for source in SOURCES:
        rows, preds = predictions(plan, source, "dev")
        candidates[source] = old.threshold([p["confidence"] for r, p in zip(rows, preds, strict=True) if r["gold"] == "oos"])
    common = max(v["strict_threshold"] for v in candidates.values())
    return {"plan_sha256": sha(PLAN), "score": SCORE, "comparison": ">", "threshold": common,
            "by_source": candidates,
            "development_prediction_sha256": {s: sha(file_for(s, "dev", "predictions")) for s in SOURCES}}


def apply(plan, policy, source, role, save):
    rows, preds = predictions(plan, source, role)
    cut = policy["threshold"]
    decisions = [{**p, "gold": r["gold"], "source_intent": r["source_intent"],
                  "accepted": {SCORE: p["confidence"] > cut}} for r, p in zip(rows, preds, strict=True)]
    if save:
        old.frozen_rows(file_for(source, role, "decisions"), decisions)
    else:
        check(read_jsonl(file_for(source, role, "decisions")), decisions, "Decision file mismatch")
    return old.stats(decisions, SCORE)


def lock():
    plan = load_plan()
    score_requests(plan, "dev")
    calibration.frozen_json(POLICY, threshold_policy(plan))
    policy = read(POLICY)
    metrics = {s: apply(plan, policy, s, "dev", True) for s in SOURCES}
    calibration.frozen_json(OUT / "development.json", metrics)
    print(f"Frozen common threshold {policy['threshold']!r}", flush=True)


def evaluate(verify=False):
    plan, policy = load_plan(), read(POLICY)
    check(threshold_policy(plan), policy, "Development evidence does not reproduce the locked policy")
    if not verify:
        score_requests(plan, "test")
    metrics = {s: apply(plan, policy, s, "test", not verify) for s in SOURCES}
    result = {"policy_sha256": sha(POLICY), "panels": metrics, "roles": {s: ROLES[s, "test"] for s in SOURCES},
              "both_observed_upper_bounds_below_5pct": all(m["below_5pct_confirmed"] for m in metrics.values()),
              "two_source_independent_confirmation": "unavailable_without_new_clinc_requests",
              "prediction_sha256": {s: sha(file_for(s, "test", "predictions")) for s in SOURCES},
              "decision_sha256": {s: sha(file_for(s, "test", "decisions")) for s in SOURCES}}
    if verify:
        rebuilt, inventory = frozen_panels()
        for (s, role), rows in rebuilt.items():
            check(cases(plan, s, role), rows, "Source reconstruction mismatch")
        check(inventory, plan["clinc_inventory"], "CLINC exposure inventory changed")
        check(result, read(OUT / "results.json"), "Held-out result mismatch")
        dev = {s: apply(plan, policy, s, "dev", False) for s in SOURCES}
        check(dev, read(OUT / "development.json"), "Development result mismatch")
        for source in SOURCES:
            for role, observed in (("dev", dev[source]), ("test", metrics[source])):
                rows, preds = predictions(plan, source, role)
                keep = np.array([max(p["probabilities"]) > policy["threshold"] for p in preds])
                oos = np.array([r["gold"] == "oos" for r in rows])
                k, n = int(keep[oos].sum()), int(oos.sum())
                check(k, observed["false_accepts"], "False accept mismatch")
                check(int(keep[~oos].sum()), observed["id_accepted"], "Coverage mismatch")
                upper = binomtest(k, n, alternative="less").proportion_ci(confidence_level=.95).high
                if abs(upper-observed["upper95_one_sided"]) > 1e-10:
                    raise ValueError("One-sided confidence bound mismatch")
                if role == "dev":
                    # Invert the binomial tail directly to recover the development order statistic.
                    allowed = max(j for j in range(n) if binom.cdf(j, n, .05) < .05)
                    sorted_scores = sorted((p["confidence"] for r,p in zip(rows,preds,strict=True) if r["gold"] == "oos"), reverse=True)
                    check(sorted_scores[allowed], policy["by_source"][source]["strict_threshold"], "Threshold mismatch")
        print("Verified source panels, gate, decisions and one-sided bounds", flush=True)
    else:
        calibration.frozen_json(OUT / "results.json", result)
    print(metrics, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "lock", "test", "verify"])
    stage = p.parse_args().stage
    if stage == "prepare":
        prepare()
    elif stage == "lock":
        lock()
    else:
        evaluate(verify=stage == "verify")
