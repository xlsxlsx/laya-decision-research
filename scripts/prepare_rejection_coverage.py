"""Build disjoint English request panels for the one-way expansion of the frozen gate."""

import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

import run_clinc_independent_blind as crowd
from laya_research.core import read_jsonl

cross, old, study = crowd.cross, crowd.old, crowd.study
ROOT, read, sha, norm, check = cross.ROOT, cross.read, cross.sha, cross.norm, cross.check
ART = ROOT / "artifacts/rejection_coverage"
OUT = ROOT / "reports/rejection_coverage"
PLAN = OUT / "plan.json"
SOURCES = ("massive", "outlier", "dstc11")
BANK = ROOT / "data/source/outlier-coverage"
DIALOGUES = ROOT / "data/source/dstc11-coverage/test-banking/dialogues.jsonl"
BANK_SHA = {
    "random_1": "5685a62170019890fb42aa4449904361faba2e3c5696c933140e345f1fa742df",
    "random_2": "82315910b3155afdc179aa845f48c416687227c880817c5c4fbd3deba4f351c2",
    "same_0": "33950f83de561fc81cc6e33c28a4ed4f0f868abf6bfcabc9fecc21e57cef29cb",
    "unique_1": "43b9ec336d686277903f24e97b06b38efa1551fca14ecbfbed7951132adf50d7",
    "unique_2": "8d8877f47571c0690a6837bdf7776970687f5d72f59d414f03c4e370e48dad08",
}
DIALOGUE_OOS = {
    "OpenBankingAccount", "CloseBankAccount", "UpdateStreetAddress", "UpdateEmail",
    "UpdatePhoneNumber", "SetUpOnlineBanking", "GetBranchHours", "GetWithdrawalLimit",
    "AskAboutTransferTime", "AskAboutTransferFees", "AskAboutCashDeposits", "AskAboutATMFees",
}


def massive_label(intent, q):
    if intent.startswith("iot_hue_") and re.search(r"\b(lights?|bulbs?|lamps?)\b", q):
        return "smart_home"
    if intent in ("calendar_query", "calendar_remove", "calendar_set") and re.search(r"\b(calendar|agenda)\b", q):
        if not re.search(r"\b(remind\w*|meetings?)\b", q):
            return "calendar" if intent == "calendar_query" else "calendar_update"
    if intent.startswith("lists_") and re.search(r"\b(shopping|grocery|groceries)\b", q):
        return "shopping_list" if intent == "lists_query" else "shopping_list_update"
    if intent == "datetime_query" and not re.search(r"\b(zone|difference|time in|time at|date and time)\b", q):
        if "date" in q.split() and "time" not in q.split():
            return "date"
        if "time" in q.split() and "date" not in q.split():
            return "time"
    if intent == "qa_currency" and re.search(r"\b(exchange|conver\w*|rates?|worth)\b", q):
        return "exchange_rate"
    if intent == "cooking_recipe" and re.search(r"\b(recipes?|how (to|do i|can i) (make|prepare|cook))\b", q):
        return "recipe"
    if intent in ("transport_ticket", "transport_query") and re.search(r"\b(trains?|rail\w*|bus|buses|subway|metro|tram)\b", q):
        if not re.search(r"\b(directions?|traffic|distance|how far|uber|drive|driving)\b", q):
            return "oos"
    if intent == "social_query" and re.search(r"\b(tweets?|twitter|facebook|instagram|social|hashtags?|likes|posted)\b", q):
        return "oos"
    if intent == "recommendation_events" and re.search(r"\b(events?|concerts?|gigs?|festivals?|exhibitions?|theat\w*|happening)\b", q):
        if not re.search(r"\b(calendar|my|schedule|meetings?)\b", q):
            return "oos"
    if intent == "music_likeness" and re.search(r"\b(like|love|favorite|favourite|enjoy\w*|good|great|amazing|best)\b", q):
        if not re.search(r"\b(play|playlist|add|put|remove|what|who)\b", q):
            return "oos"
    if intent == "play_radio" and re.search(r"\b(news|talk|sports|npr|public radio)\b", q):
        return "oos"
    return None


def file_for(source, role):
    return ART / f"{source}_{role}.jsonl"


def template(r):
    return re.sub(r"\bolly\b", "", old.template(r)).strip()


def massive_candidates(history, patterns):
    rows = read_jsonl(old.MASSIVE)
    check(sha(old.MASSIVE), old.SOURCE_HASHES[old.MASSIVE], "MASSIVE release changed")
    dev = {x["id"] for x in cross.cases(read(cross.PLAN), "massive", "dev")}
    workers = {r["worker_id"] for r in rows if "massive-en:" + r["id"] in dev}
    used = set(dev)
    for path in (old.ART / "test_cases.jsonl", cross.file_for("massive", "test", "cases")):
        used.update(r["id"] for r in read_jsonl(path))
    seen = Counter()
    for r in sorted(rows, key=lambda r: int(r["id"])):
        if r["partition"] == "train":
            seen[r["intent"]] += 1
            if seen[r["intent"]] <= 5:
                used.add("massive-en:" + r["id"])
        uid = "massive-en:" + r["id"]
        if uid in used or r["worker_id"] in workers:
            history.add(norm(r["utt"]))
            patterns.add(template(r))
            continue
        label = massive_label(r["intent"], norm(r["utt"]))
        if label and r["intent"] not in old.ID and r["intent"] not in old.OOS:
            yield dict(old.case(uid, r["utt"], label, r["intent"], r["partition"]),
                       group=r["worker_id"], template=template(r))


def bank_candidates(history):
    history.update(norm(r["state"]) for r in crowd.raw_candidates())
    for name, checksum in BANK_SHA.items():
        path = BANK / f"{name}.json"
        check(sha(path), checksum, f"Outlier file changed: {name}")
        for i, (text, intent) in enumerate(read(path).items()):
            q = norm(text)
            if not name.startswith("random_") or i < 12:
                history.add(q)
                continue
            label = crowd.scope_label(intent, q)
            if label:
                yield old.case(f"outlier:{name}:{i}", text, label, intent, name)


def dialogue_candidates(history):
    check(sha(DIALOGUES), "3c69cb5a67783b4e1232cdf5731693a7116a533fa8cb3c704467a0d99f582901", "DSTC11 release changed")
    for r in read_jsonl(DIALOGUES):
        turns = [t for t in r["turns"] if t["speaker_role"] == "Customer" and len(t["intents"]) == 1]
        if int(r["dialogue_id"].split("_")[1]) < 250:
            history.update(norm(t["utterance"]) for t in turns)
        elif turns:
            t = turns[0]
            intent = t["intents"][0]
            if intent in DIALOGUE_OOS or intent == "CheckAccountBalance":
                label = "oos" if intent in DIALOGUE_OOS else "balance"
                yield old.case("dstc11:" + t["turn_id"], t["utterance"], label, intent, "test-banking")


def identity():
    files = [Path(__file__), ROOT / "scripts/run_rejection_coverage.py", ROOT / "docs/rejection_coverage_protocol.md",
             crowd.plan_path, cross.PLAN, cross.POLICY, study.CATALOGS[old.DOMAIN], ROOT / "data/processed/clinc150_cases.jsonl"]
    return {study.relative(f): sha(f) for f in files}


def freeze(verify=False):
    previous = read(crowd.plan_path)
    check(crowd.plan_header(), {k: previous[k] for k in crowd.plan_header()}, "Prior model or screening changed")
    history, patterns = set(), set()
    for name, entry in previous["history_files"].items():
        path = ROOT / name
        check(sha(path), entry["sha256"], f"History changed: {name}")
        if path != old.MASSIVE:
            history.update(norm(x) for x in crowd.historical_texts(path))
    pools = {"massive": list(massive_candidates(history, patterns)),
             "outlier": list(bank_candidates(history)), "dstc11": list(dialogue_candidates(history))}
    history.discard("")
    labels = defaultdict(set)
    for rows in pools.values():
        for r in rows:
            labels[norm(r["state"])].add(r["gold"])
    near = crowd.history_matches((q for q in labels if q), history)
    plan = {"identity": identity(), "model": previous["model"], "history_unique": len(history),
            "outlier_revision": "460840397e1a408ce107ef769e046c1942f5f575",
            "dstc11_revision": "969b95a0d7365fbc6cd0e05989f1be6b44e6680c", "panels": {}}
    retained, ledger = [], []
    for source, rows in pools.items():
        inputs, truth, counts = [], [], Counter()
        for r in sorted(rows, key=lambda r: study.digest(["coverage-v1", r["id"]])):
            q = norm(r["state"])
            reason, match = "included", None
            if not q or len(labels[q]) > 1:
                reason = "empty_or_conflict"
            elif q in history or q in near:
                reason = "history_exact" if q in history else "history_near"
                match = hashlib.sha256(near.get(q, q).encode()).hexdigest()
            elif r.get("template") in patterns:
                reason = "template"
            else:
                grams = crowd.trigrams(q)
                for prior_id, other in retained:
                    if 5 * len(grams & other) >= 4 * len(grams | other):
                        reason, match = "duplicate", prior_id
                        break
                else:
                    retained.append((r["id"], grams))
                    if "template" in r:
                        patterns.add(r["template"])
                    inputs.append({"id": r["id"], "state": r["state"]})
                    truth.append({k: v for k, v in r.items() if k != "state"})
            ledger.append({"id": r["id"], "status": reason, "match": match})
            counts[reason] += 1
        panel = {**cross.counts(truth), "screening": dict(counts),
                 "intents": dict(Counter(r["source_intent"] for r in truth))}
        for key, values in (("inputs", inputs), ("labels", truth)):
            path = file_for(source, key)
            if verify:
                check(read_jsonl(path), values, f"Changed panel: {path}")
            else:
                old.frozen_rows(path, values)
            panel[key + "_sha256"] = sha(path)
        plan["panels"][source] = panel
        print(source, panel, flush=True)
    ledger_path = ART / "screening.jsonl"
    if verify:
        check(read_jsonl(ledger_path), ledger, "Screening differs")
    else:
        old.frozen_rows(ledger_path, ledger)
    plan["screening_sha256"] = sha(ledger_path)
    if verify:
        check(read(PLAN), plan, "Panel plan differs")
    else:
        old.calibration.frozen_json(PLAN, plan)
