"""Evaluate the already locked CLINC gate on an independent English crowd collection."""

import argparse
import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from scipy.stats import binomtest
from sklearn.feature_extraction.text import CountVectorizer

import run_cross_source_rejection as cross
from laya_research.core import read_jsonl

old, study, bench, cal = cross.old, cross.study, cross.bench, cross.calibration
root, read, sha, norm, check = cross.ROOT, cross.read, cross.sha, cross.norm, cross.check
src = root / "data/source"
out = root / "reports/clinc_independent_blind"
art = root / "artifacts/clinc_independent_blind"
protocol = root / "docs/clinc_independent_blind_protocol.md"
plan_path = out / "plan.json"
inputs, gold, audit, predictions = (art / f"{x}.jsonl" for x in ("inputs", "labels", "screening", "predictions"))
revision = "6866e941d92209d74402bc7194c65897ea05ab42"
source_hash = {"train": "49e49cf5ec939dbbe61e3d4d4a2bac299341c7400822bc05cd616139cb45ce41",
               "test": "c81ab7062e5c2df5bf039084c089f43bde0866c1ad3fa768a3c46de8f0b0f079"}
policy_hash = "9a42a00faa4a1af4332b6995a914b5a2387888de33b9814a7f4cb4170eebd7c6"
# Require the utterance itself to support the task label in a standalone request.
scope = {
    "balance": ("balance", r"\b(balance|funds|money|cash)\b"),
    "checks": ("order_checks", r"\b(checks?|checkbooks?)\b"),
    "routing": ("routing", r"\b(aba|routing)\b|\bbank\b.*\brouter\b|\brouter\b.*\bbank\b"),
    "hours": ("oos", r"\b(open(s|ing)?|clos(e|ed|es|ing)|business hours|operating hours|banking hours)\b|\b(hours?|early|late|latest)\b.*\b(bank|branch)\b|\b(bank|branch)\b.*\b(hours?|early|late|latest)\b"),
    "safe": ("oos", r"\b(box(es)?|lockbox(es)?|valuables?)\b"),
    "withdrawal": ("oos", r"\bwithdraw\w*\b"),
}


def scope_label(intent, text):
    if intent not in scope:
        return None
    if intent == "balance" and re.search(r"\b(statement|email|transfer|payday)\b", text):
        return None
    label, pattern = scope[intent]
    return label if re.search(pattern, text) else None


def raw_candidates():
    cats = read(study.CATALOGS["clinc150"])
    check(len(set(cats)), 150, "Changed CLINC scope")
    assert all(label == "oos" or label in cats for label, _ in scope.values())
    rows = []
    for split, expected in source_hash.items():
        path = src / "redwood-independent" / f"naive_redwood_{split}.json"
        check(sha(path), expected, "Wrong Redwood source snapshot")
        for i, r in enumerate(read(path)):
            if r.get("source_dataset") != "outlier":
                continue
            check(r["split"], split, "Wrong source partition")
            intent = r["source_intent"]
            check(r["label"], f"outlier__{intent}", "Source intent mismatch")
            rows.append({"id": f"redwood-outlier:{split}:{i}", "state": r["text"], "source_intent": intent})
    check(len(rows), 1500, "Incomplete Outlier collection")
    return rows


def history_paths():
    files = {root / "data/sample.jsonl", src / "feedbackqa/feedback_test.json",
             src / "cross_source_validation/2018_EmotionX.zip", old.CLINC / "all_wiki_sents.txt"}
    files.update((root / "data/processed").rglob("*.jsonl"))
    for pattern in ("cross_source_rejection/*_cases.jsonl", "final_scope_blind/*_cases.jsonl",
                    "*/panels/*.jsonl", "typed_decisions_sft/predictions_*.jsonl"):
        files.update((root / "artifacts").glob(pattern))
    files.update(p for p in old.CLINC.glob("*.json") if p.name != "domains.json")
    files.update(old.BANKING.glob("*.csv"))
    files.update((src / "goemotions").glob("*.csv"))
    files.update(src.glob("*/*.jsonl"))
    files.update(src.glob("*/*.jsonl.gz"))
    return sorted(files)


def text_leaves(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, (dict, list)):
        for child in value.values() if isinstance(value, dict) else value:
            yield from text_leaves(child)


def historical_texts(path):
    if path.suffix == ".csv":
        with path.open(encoding="utf8", newline="") as f:
            yield from (r["text"] for r in csv.DictReader(f))
    elif path.suffix == ".txt":
        yield from path.read_text(encoding="utf8").splitlines()
    elif path.suffix == ".zip":
        with ZipFile(path) as z:
            for name in z.namelist():
                if re.fullmatch(r"(friends|emotionpush)\.(train|dev|test)\.json", name):
                    for dialogue in json.loads(z.read(name)):
                        yield from (r["utterance"] for r in dialogue)
    elif path.parent == old.CLINC:
        for chunk in read(path).values():
            yield from (text for text, _ in chunk)
    elif path.suffix == ".json":
        yield from (r["question"] for r in read(path))
    else:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf8") as f:
            for r in map(json.loads, f):
                for field in ("state", "user_prompt", "prompt", "utt"):
                    for text in text_leaves(r.get(field)):
                        yield text
                        if text.startswith("User prompt:\n"):
                            yield text.removeprefix("User prompt:\n").split("\n\nAssistant response:\n", 1)[0]
                if r.get("role") == "prompter":
                    yield r["text"]
                if path.parent.name.startswith("helpsteer3_"):
                    for turn in r["context"]:
                        if turn["role"] == "user":
                            yield turn["content"]


def trigrams(text):
    text = f" {text} "
    return {text[i:i+3] for i in range(len(text)-2)}


def history_matches(candidates, history):
    """Find exact Jaccard >= 4/5, including grams absent from the query vocabulary."""
    queries = sorted(set(candidates) - history)
    found = {}
    if not queries:
        return found
    sets = [trigrams(q) for q in queries]
    vec = CountVectorizer(analyzer=lambda grams: grams, binary=True, dtype=np.int32)
    query_matrix = vec.fit_transform(sets)
    sizes = np.array([len(s) for s in sets])[:, None]
    max_size = int(sizes.max()) * 5 // 4
    def compare(block):
        texts, spans = zip(*block)
        intersections = (query_matrix @ vec.transform(spans).T).toarray()
        unions = sizes + np.array([len(s) for s in spans]) - intersections
        for i, j in zip(*np.where(5 * intersections >= 4 * unions), strict=True):
            found.setdefault(queries[i], texts[j])
    block = []
    for text in sorted(history):
        # One segment already exceeding the cardinality bound rules out the entire text.
        if len(text) > 300 and len({text[i:i+3] for i in range(298)}) > max_size:
            continue
        g = trigrams(text)
        if len(g) <= max_size:
            block.append((text, g))
        if len(block) == 512:
            compare(block)
            block.clear()
    if block:
        compare(block)
    return found


def construct(paths):
    history = set()
    history_files = {}
    for path in paths:
        seen = 0
        for raw in historical_texts(path):
            history.add(norm(raw))
            seen += 1
        if not seen:
            raise ValueError(f"Empty historical input: {path}")
        history_files[study.relative(path)] = {"sha256": sha(path), "texts": seen}
    history.discard("")
    candidates = raw_candidates()
    intents = defaultdict(set)
    for r in candidates:
        intents[norm(r["state"])].add(r["source_intent"])
    eligible = [q for q, labels in intents.items() if len(labels) == 1 and scope_label(next(iter(labels)), q)]
    near = history_matches(eligible, history)
    ledger, requests, labels, kept = [], [], [], []
    for r in sorted(candidates, key=lambda r: study.digest(["clinc-independent-v1", r["id"]])):
        q, intent = norm(r["state"]), r["source_intent"]
        label = scope_label(intent, q)
        row = {"id": r["id"], "source_intent": intent}
        if intent not in scope:
            reason = "unmapped_intent"
        elif len(intents[q]) != 1:
            reason = "conflicting_intents"
        elif label is None:
            reason = "ambiguous_text"
        elif q in history or q in near:
            reason = "history_exact" if q in history else "history_near"
            row["matched_normalized_sha256"] = hashlib.sha256(near.get(q, q).encode()).hexdigest()
        else:
            grams = trigrams(q)
            for prior_id, prior_q, prior_grams in kept:
                if 5 * len(grams & prior_grams) >= 4 * len(grams | prior_grams):
                    reason = "panel_exact" if q == prior_q else "panel_near"
                    row["matched_id"] = prior_id
                    break
            else:
                reason = "included"
                requests.append({"id": r["id"], "state": r["state"]})
                labels.append({**row, "gold": label})
                kept.append((r["id"], q, grams))
        ledger.append({**row, "status": reason})
    inventory = {"history_files": history_files, "unique_history_texts": len(history),
                 "screening_counts": dict(Counter(r["status"] for r in ledger)), **cross.counts(labels)}
    return requests, labels, ledger, inventory


def plan_header():
    prior = cross.load_plan()
    check(sha(cross.POLICY), policy_hash, "Prior shared policy changed")
    policy = read(cross.POLICY)
    check(policy["plan_sha256"], sha(cross.PLAN), "Prior plan changed")
    check(cross.threshold_policy(prior), policy, "Prior development scores do not reproduce policy")
    return {"upstream_revision": revision, "upstream_sha256": source_hash, "model": prior["model"],
            "policy_sha256": policy_hash, "comparison": policy["comparison"], "threshold": policy["threshold"],
            "catalog_sha256": sha(study.CATALOGS["clinc150"]), "protocol_sha256": sha(protocol),
            "script_sha256": sha(Path(__file__)), "inference_code_sha256": sha(Path(bench.__file__))}


def prepare(verify=False):
    header = plan_header()
    paths = [root / p for p in read(plan_path)["history_files"]] if verify else history_paths()
    req, labels, ledger, inventory = construct(paths)
    for path, rows in ((inputs, req), (gold, labels), (audit, ledger)):
        if verify:
            check(read_jsonl(path), rows, f"Source reconstruction mismatch: {path.name}")
        else:
            old.frozen_rows(path, rows)
    plan = {**header, **inventory, "panel_sha256": {p.name: sha(p) for p in (inputs, gold, audit)}}
    if verify:
        check(plan, read(plan_path), "Frozen panel manifest mismatch")
    else:
        cal.frozen_json(plan_path, plan)
    print(inventory["screening_counts"], cross.counts(labels), flush=True)


def score(plan):
    _, by_id, corpus_hash = study.read_corpus()
    cal_plan = read(cal.PLAN)
    check(corpus_hash, cal_plan["corpus_sha256"], "Training corpus changed")
    requests = bench.Requests(by_id, cal_plan, (old.DOMAIN,))
    for k, v in read(bench.CLINC_MANIFEST)["index_info"].items():
        check(requests.index_stats[old.DOMAIN][k], v, "Retrieval mismatch")
    model = plan["model"]
    agent = study.load_agent(root / model["checkpoint"])
    agent.model.eval()
    scored = []
    with torch.inference_mode():
        for r in read_jsonl(inputs):
            answer, _ = bench.predict(agent, requests, old.DOMAIN, r["state"], r["id"], model["relative_temperature"])
            scored.append({"id": r["id"], **answer})
    old.frozen_rows(predictions, scored)


def evaluate(verify):
    plan = read(plan_path)
    header = plan_header()
    check(header, {k: plan[k] for k in header}, "Model, policy or protocol changed")
    for p in (inputs, gold, audit):
        check(sha(p), plan["panel_sha256"][p.name], "Panel changed")
    if not verify:
        score(plan)
    decisions, groups = [], defaultdict(list)
    for req, label, p in zip(read_jsonl(inputs), read_jsonl(gold), read_jsonl(predictions), strict=True):
        check((req["id"], label["id"]), (p["id"], p["id"]), "Unpaired inputs")
        probs = np.asarray(p["probabilities"])
        if (len(set(p["options"])) != 8 or len(probs) != 8 or len(p["options"]) != 8 or not np.isfinite(probs).all()
                or min(probs) < 0 or abs(probs.sum()-1) > 1e-10):
            raise ValueError("Invalid prediction")
        check((p["confidence"], p["decision"]), (float(probs.max()), p["options"][probs.argmax()]), "Wrong scores")
        d = {**label, "decision": p["decision"], "options": p["options"],
             "accepted": {cross.SCORE: float(probs.max()) > plan["threshold"]}}
        decisions.append(d)
        groups[label["source_intent"]].append(d)
    metrics = old.stats(decisions, cross.SCORE)
    ci = binomtest(metrics["false_accepts"], metrics["oos_total"], alternative="less").proportion_ci(.95)
    if abs(ci.high-metrics["upper95_one_sided"]) > 1e-10:
        raise ValueError("One-sided exact bound mismatch")
    result = {"plan_sha256": sha(plan_path), "policy_sha256": policy_hash, "predictions_sha256": sha(predictions),
              "metrics": metrics, "by_source_intent": {k: old.stats(v, cross.SCORE) for k, v in sorted(groups.items())}}
    if verify:
        check(result, read(out / "results.json"), "Result replay mismatch")
    else:
        cal.frozen_json(out / "results.json", result)
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare", "test", "verify"))
    stage = cli.parse_args().stage
    if stage in ("prepare", "verify"):
        prepare(verify=stage == "verify")
    if stage in ("test", "verify"):
        evaluate(verify=stage == "verify")
