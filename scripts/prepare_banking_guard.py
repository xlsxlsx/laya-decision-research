"""Build new English audio-transcript and dialogue holdouts, without reading scores."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

import run_banking_transfer as prev
from laya_research.core import read_jsonl

bank, gate, read, check, sha = prev.bank, prev.gate, prev.read, prev.check, prev.sha
root, norm, study = bank.ROOT, bank.norm, bank.study
src = root / "data/source/banking-guard"
art = root / "artifacts/banking_guard"
out = root / "reports/banking_guard"
plan_path = out / "plan.json"
PANELS = ("short", "dialogue")
FILES = {
    "minds14/minds-en-AU.parquet": "74476455327528992aa23a321ca3f1de3037c863a7d76b56e2a05df19cba4bab",
    "minds14/minds-en-GB.parquet": "52c988dc66991be64109bb7043fd3acb8c00a7cfc1006670ee0b3906868a9b00",
    "minds14/minds-en-US.parquet": "37004471dc896ce20771b3fdda0ee8fb33ec7a030fb4e2fd047c561ec0a1ee30",
    "multidogo/train.tsv": "7d7853d875e85664423c25cc1fd628073c466defa5bf0f9a024a3fd60940b5b5",
    "multidogo/dev.tsv": "a2ac427bf993f184efc6b5ec87285ce5c27504489ff1f06d317a82d8e07e1a2f",
    "multidogo/test.tsv": "0c9851a327c062bf73932624e0a970342c1fd2c1b12c4c4a16dc97e7f7914b9d",
}
SCOPES = {
    "short": {"balance": "balance", "latest_transactions": "transactions", "pay_bill": "pay_bill",
              **dict.fromkeys(("address", "app_error", "atm_limit", "business_loan", "cash_deposit",
                               "joint_account", "direct_debit"), "oos")},
    "dialogue": {"checkbalance": "balance", "transfermoney": "transfer", "reportlostcard": "report_lost_card",
                 "getroutingnumber": "routing", "orderchecks": "order_checks",
                 **dict.fromkeys(("openaccount", "closeaccount", "updateaddress", "checkoffereligibility"), "oos")},
}
SOCIAL = {"contentonly", "openinggreeting", "closinggreeting", "confirmation", "rejection", "thankyou"}


def path(panel, role):
    return art / f"{panel}_{role}.jsonl"


def identity():
    check(prev.validate(), read(prev.LOCK), "Prior experiment changed")
    check(sha(prev.RESULT), "e628517a2ebe1eb70229ee454d5251825a2f7b66e445bfe9e39da2f9cabb569b", "Prior results changed")
    check(sha(bank.ART / "ablation_predictions.jsonl"), read(bank.OUT / "diagnostics.json")["prediction_sha256"],
          "Previous diagnostic changed")
    check({name: sha(src / name) for name in FILES}, FILES, "Wrong public release")
    catalog = set(read(study.CATALOGS[prev.old.DOMAIN]))
    for mapping in SCOPES.values():
        check(set(mapping.values()) <= catalog | {"oos"}, True, "Unknown intent")
    files = [Path(__file__), src / "README.md", prev.RESULT, prev.LOCK, bank.OUT / "diagnostics.json",
             root / "docs/banking_guard_protocol.md", gate.POLICY]
    return {"release_files": FILES, "frozen": {study.relative(p): sha(p) for p in files},
            "model": read(bank.PLAN)["identity"]["model"]}


def pool():
    pools, excluded = {s: [] for s in PANELS}, {s: Counter() for s in PANELS}

    def add(panel, split, loc, text, intent):
        label = SCOPES[panel].get(intent)
        if label is None:
            excluded[panel][intent] += 1
        elif panel == "short" and len(norm(text).split()) > 30:
            excluded[panel]["over_30"] += 1
        else:
            uid = study.digest(["bank-guard-v1", panel, split, loc])
            row = prev.old.case(uid, text, label, intent, split)
            pools[panel].append(dict(row, locator=loc))

    for locale in ("en-AU", "en-GB", "en-US"):
        table = pq.read_table(src / f"minds14/minds-{locale}.parquet",
                              columns=["transcription", "lang_id", "intent_class"])
        fields = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]
        for i, item in enumerate(table.to_pylist()):
            check(fields["lang_id"]["names"][item["lang_id"]], locale, "Wrong language")
            add("short", locale, i, item["transcription"], fields["intent_class"]["names"][item["intent_class"]])
    seen = set()
    for split in ("train", "dev", "test"):
        dialogues = defaultdict(list)
        with (src / f"multidogo/{split}.tsv").open(encoding="utf8", newline="") as f:
            for turn in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                check(None in turn or None in turn.values(), False, "Invalid turn")
                dialogues[turn["conversationId"]].append(turn)
        check(seen.isdisjoint(dialogues), True, "Duplicate conversation across splits")
        seen.update(dialogues)
        for uid, turns in dialogues.items():
            ordered = sorted(turns, key=lambda r: float(r["turnNumber"]))
            check(len(set(r["turnNumber"] for r in turns)), len(turns), "Duplicate turn")
            first = next((r for r in ordered if r["intent"] not in SOCIAL), None)
            if first is None:
                excluded["dialogue"]["no_request"] += 1
                continue
            add("dialogue", split, [uid, first["turnNumber"]], first["utterance"], first["intent"])
    check(len(seen), 2406, "Incomplete Finance conversation snapshot")
    ids = [r["id"] for rows in pools.values() for r in rows]
    check(len(ids), len(set(ids)), "Duplicate request ID")
    return pools, {s: dict(c) for s, c in excluded.items()}


def history():
    past = bank.history_texts()
    for s, (p, _) in bank.DSTC.items():
        for r in read_jsonl(p):
            if s == "finance_dialogue":
                past.update(norm(t["utterance"]) for t in r["turns"] if t["speaker_role"] == "Customer")
            else:
                past.add(norm(r["utterance"]))
    for split in bank.crowd.source_hash:
        p = bank.crowd.src / "redwood-independent" / f"naive_redwood_{split}.json"
        past.update(norm(r["text"]) for r in read(p))
    past.update(norm(r["state"]) for r in read_jsonl(bank.ART / "ablation_predictions.jsonl"))
    past.discard("")
    for name in bank.PANELS:
        check(all(norm(r["state"]) in past for r in read_jsonl(bank.path(name, "inputs"))), True, "History gap")
    return past


def freeze(verify=False):
    manifest = identity()
    pools, excluded = pool()
    print("Pre-screen", {s: len(rows) for s, rows in pools.items()}, flush=True)
    past = history()
    print("History", len(past), flush=True)
    kept, ledger = bank.screen(pools, past)

    def save(p, rows):
        if verify:
            check(read_jsonl(p), rows, f"Changed records: {p}")
        else:
            prev.old.frozen_rows(p, rows)
        return sha(p)

    plan = {"identity": manifest, "history": len(past), "excluded": excluded, "mapping": SCOPES,
            "ledger_sha256": save(art / "screening.jsonl", ledger), "panels": {}}
    for s, rows in kept.items():
        inputs = [{"id": r["id"], "state": r["state"]} for r in rows]
        labels = [{k: v for k, v in r.items() if k != "state"} for r in rows]
        counts = gate.cross.counts(rows)
        print(s, counts, flush=True)
        plan["panels"][s] = {
            **counts, "intents": dict(Counter(r["source_intent"] for r in rows)),
            "screening": dict(Counter(e["status"] for e in ledger if e["panel"] == s)),
            "inputs_sha256": save(path(s, "inputs"), inputs), "labels_sha256": save(path(s, "labels"), labels)}
    if verify:
        check(plan, read(plan_path), "Frozen plan mismatch")
    else:
        prev.cal.frozen_json(plan_path, plan)


if __name__ == "__main__":
    freeze()
