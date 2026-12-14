"""Post hoc token ablations only. Never used to choose a threshold or change primary labels."""

import argparse
import re
from pathlib import Path

import torch

import run_banking_transfer as run
from laya_research.core import read_jsonl

bank, gate, check, sha, read = run.bank, run.gate, run.check, run.sha, run.read
PATTERNS = {"call": r"\bcall(?:ing)?\b", "pin": r"\bpin\b"}
MISMATCH = "banking_short:banking_133"
CASES = bank.ART / "ablation_predictions.jsonl"
OUTPUT = bank.OUT / "diagnostics.json"


def sources():
    for name in (*bank.DSTC, "dstc11"):
        if name == "dstc11":
            path, result = gate.path, gate.RESULT
        else:
            path, result = bank.path, run.RESULT
        check(sha(path(name, "decisions")), read(result)["panels"][name]["decision_sha256"], "Wrong decisions")
        for x, d in zip(read_jsonl(path(name, "inputs")), read_jsonl(path(name, "decisions")), strict=True):
            check(x["id"], d["id"], "Problem aligning cases")
            yield name, x, d


def pairs(originals):
    for name, x, d in originals:
        for cue, pattern in PATTERNS.items():
            # Leave the original ID (and therefore candidate permutation seed) unchanged.
            changed, n = re.subn(pattern, "", x["state"], flags=re.I)
            if n:
                yield name, cue, {"id": x["id"], "state": changed}, d


def predict(items):
    model = read(bank.PLAN)["identity"]["model"]
    _, by_id, checksum = run.study.read_corpus()
    plan = read(run.cal.PLAN)
    check(checksum, plan["corpus_sha256"], "Wrong corpus")
    requests = run.bench.Requests(by_id, plan, (run.old.DOMAIN,))
    for k, v in read(run.bench.CLINC_MANIFEST)["index_info"].items():
        check(requests.index_stats[run.old.DOMAIN][k], v, "Changed retrieval index")
    agent = run.study.load_agent(bank.ROOT / model["checkpoint"])
    agent.model.eval()
    out = []
    with torch.inference_mode():
        for name, cue, x, _ in items:
            pred, _ = run.bench.predict(agent, requests, run.old.DOMAIN, x["state"], x["id"],
                                        model["relative_temperature"])
            out.append(dict(pred, panel=name, cue=cue, id=x["id"], state=x["state"]))
    return out


def changes(rows):
    before = [r["accepted"]["combined"] for r, _ in rows]
    after = [s["accepted"]["combined"] for _, s in rows]
    return {"n": len(rows), "before": sum(before), "after": sum(after),
            "lost": sum(a and not b for a, b in zip(before, after, strict=True)),
            "added": sum(b and not a for a, b in zip(before, after, strict=True)),
            "top_changed": sum(r["decision"] != s["decision"] for r, s in rows),
            "options_changed": sum(set(r["options"]) != set(s["options"]) for r, s in rows)}


def diagnose(stage):
    check(read(run.LOCK), run.validate(), "Changed protocol")
    check(read(run.RESULT)["lock_sha256"], sha(run.LOCK), "Wrong results")
    originals = list(sources())
    items = list(pairs(originals))
    if stage == "test":
        run.old.frozen_rows(CASES, predict(items))
    elif stage == "replay":
        check(read_jsonl(CASES), predict(items), "Ablation prediction mismatch")
    predictions = read_jsonl(CASES)
    fs = gate.features([x for _, _, x, _ in items], predictions, gate.train_verifier())
    policy = read(gate.POLICY)
    groups, decisions = {}, []
    for (name, cue, x, r), pred, f in zip(items, predictions, fs, strict=True):
        check((pred["panel"], pred["cue"], pred["state"]), (name, cue, x["state"]), "Mismatched edit")
        new = {**f, "options": pred["options"], "panel": name, "cue": cue, "gold": r["gold"],
               "accepted": gate.decisions(f, policy["original"], policy["svm_threshold"])}
        decisions.append(new)
        groups.setdefault((name, cue), []).append((r, new))
    dest = bank.ART / "ablation_decisions.jsonl"
    if stage == "test":
        run.old.frozen_rows(dest, decisions)
    else:
        check(read_jsonl(dest), decisions, "Changed decision")
    details = {}
    for (name, cue), g in groups.items():
        outside = [(r, s) for r, s in g if r["gold"] == "oos"]
        inside = [(r, s) for r, s in g if r["gold"] != "oos"]
        other = [r for p, x, r in originals if p == name and r["gold"] == "oos"
                 and not re.search(PATTERNS[cue], x["state"], re.I)]
        details.setdefault(name, {})[cue] = {
            "outside": changes(outside), "inside": changes(inside),
            "outside_without_token": run.risk(other),
            "correct_inside": [sum(pair[i]["accepted"]["combined"] and pair[i]["decision"] == pair[i]["gold"]
                                   for pair in inside) for i in (0, 1)]}
    rows = [r for p, _, r in originals if p == "banking_short" and r["gold"] == "oos"]
    check([(r["source_intent"], r["decision"]) for r in rows if r["id"] == MISMATCH],
          [("CloseBankAccount", "transfer")], "Unexpected sensitivity case")
    output = {"post_hoc": True, "script_sha256": sha(Path(__file__)), "results_sha256": sha(run.RESULT),
              "n_pairs": len(items), "prediction_sha256": sha(CASES), "decision_sha256": sha(dest),
              "token_ablation": details, "excluded_id_for_sensitivity": MISMATCH,
              "banking_short_excluding_one": run.risk([r for r in rows if r["id"] != MISMATCH])}
    if stage == "test":
        run.cal.frozen_json(OUTPUT, output)
    else:
        check(read(OUTPUT), output, "Changed diagnostic results")
    print(stage, len(items), "matched token ablations. Post hoc results only.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("test", "verify", "replay"))
    diagnose(cli.parse_args().stage)
