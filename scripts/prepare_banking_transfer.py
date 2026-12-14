"""Freeze external banking requests without using model scores or lexical scope filters."""

import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import run_rejection_coverage as gate
from laya_research.core import read_jsonl

data, crowd, study, old = gate.data, gate.crowd, gate.study, gate.old
check, sha, read, norm = gate.check, gate.sha, gate.read, data.norm
ROOT = data.ROOT
OUT = ROOT / "reports/banking_transfer"
ART = ROOT / "artifacts/banking_transfer"
PLAN = OUT / "plan.json"
BASE = data.DIALOGUES.parents[1]
PRIMARY = ("banking_short", "finance_short", "finance_dialogue", "redwood_bank")
PANELS = (*PRIMARY, "negative_balance", "dstc8_inside")
DSTC = {
    "banking_short": (BASE / "test-banking/test-utterances.jsonl",
                      "d324bd2b37f7311079125bc9f748d25da4a18d77ff733bf10b4cce3af617176f"),
    "finance_short": (BASE / "test-finance/test-utterances.jsonl",
                      "2c005a56bf6496558923d6a06870d10efc104f36209b63cbd5615bee4d995bf1"),
    "finance_dialogue": (BASE / "test-finance/dialogues.jsonl",
                         "fe81419515dabdf5cf68705d2c1a0a79a6a771c97a28b000d39d3c534542ed61"),
}
INSIDE = {
    "CheckAccountBalance": "balance", "InternalFundsTransfer": "transfer",
    "ExternalWireTransfer": "transfer", "MakeTransfer": "transfer",
    "ReportLostStolenCard": "report_lost_card", "GetTransactions": "transactions",
    "CheckTransactionHistory": "transactions", "ChangePin": "pin_change",
    "OrderCheck": "order_checks", "GetExchangeRate": "exchange_rate", "ApplyCreditCard": "new_card",
}
OUTSIDE = data.DIALOGUE_OOS | {
    "OpenAccount", "CloseAccount", "ApplyLoan", "ChangeStatementDelivery",
    "AddUserToAccount", "CancelCheck", "OnlineBankingInfo", "GetBankStatement",
}
REDWOOD_BANK = {"account_age", "new_account_documents", "fee_waiver_request", "mortgage_refinance"}
DSTC8 = {"CheckBalance": "balance", "TransferMoney": "transfer"}


def path(panel, role):
    return ART / f"{panel}_{role}.jsonl"


def identity():
    prior = gate.load_plan()
    check(sha(gate.POLICY), "2b9320f4a1f9b97f3025d2a29b72d03f17251bd99bf12cb623b961582c6f7e9d", "Gate changed")
    check(sha(gate.RESULT), "7a43db7bede21d37096103ccfe090142120f1f4f9c855b4867615ace49e4f147", "Reference changed")
    check(sha(data.PLAN), read(gate.POLICY)["plan_sha256"], "Wrong reference plan")
    check(sha(data.DIALOGUES), "3c69cb5a67783b4e1232cdf5731693a7116a533fa8cb3c704467a0d99f582901", "Banking changed")
    history_plan = read(crowd.plan_path)
    header = crowd.plan_header()
    check(header, {key: history_plan[key] for key in header}, "Prior experiment changed")
    files = [Path(__file__), ROOT / "docs/banking_transfer_protocol.md", data.DIALOGUES,
             gate.POLICY, gate.RESULT, data.PLAN, crowd.plan_path]
    for source, digest in DSTC.values():
        check(sha(source), digest, f"Wrong DSTC11 file: {source}")
        files.append(source)
    for split, digest in crowd.source_hash.items():
        source = crowd.src / "redwood-independent" / f"naive_redwood_{split}.json"
        check(sha(source), digest, "Wrong Redwood snapshot")
        files.append(source)
    for name, digest in data.BANK_SHA.items():
        source = data.BANK / f"{name}.json"
        check(sha(source), digest, "Outlier collection changed")
        files.append(source)
    check(set(INSIDE).isdisjoint(OUTSIDE), True, "Scope overlap")
    check(set(INSIDE.values()) <= set(read(study.CATALOGS[old.DOMAIN])), True, "Unknown intent")
    return {"files": {study.relative(f): sha(f) for f in files}, "model": prior["model"],
            "dstc11_revision": prior["dstc11_revision"], "redwood_revision": crowd.revision}


def collect():
    pools = {p: [] for p in PANELS}
    excluded = defaultdict(Counter)
    for panel, (source, _) in DSTC.items():
        for r in read_jsonl(source):
            if panel == "finance_dialogue":
                turn = next((t for t in r["turns"] if t["speaker_role"] == "Customer" and t["intents"]), None)
                if not turn or len(turn["intents"]) != 1:
                    excluded[panel]["multiple" if turn else "unlabelled"] += 1
                    continue
                uid = r["dialogue_id"] + "/" + turn["turn_id"]
                intent, q = turn["intents"][0], turn["utterance"]
            else:
                uid, intent, q = r["utterance_id"], r["intent"], r["utterance"]
            if intent not in INSIDE and intent not in OUTSIDE:
                excluded[panel][intent] += 1
                continue
            pools[panel].append(old.case(panel + ":" + uid, q, INSIDE.get(intent, "oos"), intent, panel))
    for split in crowd.source_hash:
        source = crowd.src / "redwood-independent" / f"naive_redwood_{split}.json"
        for idx, r in enumerate(read(source)):
            dataset = r.get("source dataset", r.get("source_dataset"))
            intent = r.get("source intent", r.get("source_intent"))
            if dataset == "new" and intent in REDWOOD_BANK:
                panel, label = "redwood_bank", "oos"
            elif dataset == "new" and intent == "negative_balance":
                panel, label = "negative_balance", "boundary"
            elif dataset == "dstc8" and intent in DSTC8:
                panel, label = "dstc8_inside", DSTC8[intent]
            else:
                excluded["redwood_other"][str(dataset)] += 1
                continue
            check(r["split"], split, "Wrong Redwood split")
            pools[panel].append(old.case(f"redwood:{split}:{idx}", r["text"], label, intent, split))
    ids = [r["id"] for rows in pools.values() for r in rows]
    check(len(set(ids)), len(ids), "Duplicate record ID")
    return pools, {k: dict(v) for k, v in excluded.items()}


def history_texts():
    history = set()
    for name, entry in read(crowd.plan_path)["history_files"].items():
        source = ROOT / name
        check(sha(source), entry["sha256"], "Changed history: " + name)
        history.update(norm(x) for x in crowd.historical_texts(source))
    history.update(norm(r["state"]) for r in crowd.raw_candidates())
    for name in data.BANK_SHA:
        history.update(norm(q) for q in read(data.BANK / f"{name}.json"))
    history.update(norm(t["utterance"]) for d in read_jsonl(data.DIALOGUES)
                   for t in d["turns"] if t["speaker_role"] == "Customer")
    history.discard("")
    for name in data.SOURCES:
        check(all(norm(r["state"]) in history for r in read_jsonl(gate.path(name, "inputs"))),
              True, "Prior requests missing from history")
    return history


def screen(pools, history):
    labels = defaultdict(set)
    for rows in pools.values():
        for r in rows:
            labels[norm(r["state"])].add(r["gold"])
    near = crowd.history_matches((q for q in labels if q), history)
    kept, ledger, retained = {p: [] for p in pools}, [], []
    for panel, pool in pools.items():
        for r in sorted(pool, key=lambda row: study.digest(["banking-transfer-v1", row["id"]])):
            q = norm(r["state"])
            status, match = "included", None
            if not q or len(labels[q]) != 1:
                status = "empty_or_conflict"
            elif q in history or q in near:
                status = "history_exact" if q in history else "history_near"
                match = hashlib.sha256(near.get(q, q).encode()).hexdigest()
            else:
                grams = crowd.trigrams(q)
                for uid, other in retained:
                    if 5 * min(len(grams), len(other)) < 4 * max(len(grams), len(other)):
                        continue
                    if 9 * len(grams & other) >= 4 * (len(grams) + len(other)):
                        status, match = "duplicate", uid
                        break
                else:
                    retained.append((r["id"], grams))
                    kept[panel].append(r)
            ledger.append({"id": r["id"], "panel": panel, "status": status, "match": match})
    return kept, ledger


def freeze(verify=False):
    info = identity()
    pools, excluded = collect()
    print("Candidates", {k: len(v) for k, v in pools.items()}, flush=True)
    history = history_texts()
    print("Checking against", len(history), "distinct history texts", flush=True)
    kept, ledger = screen(pools, history)

    def persist(dest, rows):
        if verify:
            check(read_jsonl(dest), rows, "Changed records: " + str(dest))
        else:
            old.frozen_rows(dest, rows)
        return sha(dest)

    plan = {"identity": info, "primary": list(PRIMARY), "excluded_before_screen": excluded,
            "history_unique": len(history), "screening_sha256": persist(ART / "screening.jsonl", ledger),
            "panels": {}}
    for panel, rows in kept.items():
        inputs = [{"id": r["id"], "state": r["state"]} for r in rows]
        truth = [{k: v for k, v in r.items() if k != "state"} for r in rows]
        check(bool(rows), True, f"Empty panel: {panel}")
        counts = {"boundary": len(rows)} if panel == "negative_balance" else data.cross.counts(rows)
        print(panel, counts, flush=True)
        plan["panels"][panel] = {
            **counts, "intents": dict(Counter(r["source_intent"] for r in rows)),
            "screening": dict(Counter(e["status"] for e in ledger if e["panel"] == panel)),
            "inputs_sha256": persist(path(panel, "inputs"), inputs),
            "labels_sha256": persist(path(panel, "labels"), truth),
        }
    if verify:
        check(read(PLAN), plan, "Panel plan differs")
    else:
        gate.cal.frozen_json(PLAN, plan)


if __name__ == "__main__":
    freeze()
