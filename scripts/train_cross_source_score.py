"""Freeze cross-source helpfulness panels and run matched prompt-mean continuations."""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from transformers import AutoTokenizer

import evaluate_helpsteer2 as helpful
import prepare_decision_corpus_v2 as v3
import prepare_hard_cross_source as ext
import prepare_helpsteer2 as hs
import run_final_model_calibration as final
import run_multitask_decisions as study
from laya_research.core import read_jsonl, write_jsonl
from run_multitask_replication import read_json

ROOT = study.ROOT
ART = ROOT / "artifacts/cross_source_score"
OUT = ROOT / "reports/cross_source_score"
PROTOCOL = ROOT / "docs/cross_source_score_protocol.md"
PLAN = OUT / "panels.json"
SEEDS = (20261223, 20261224, 20261225)
ARMS = {"ce": 0.0, "ce_mean": 0.25}
FEEDBACK = ROOT / "data/source/feedbackqa/feedback_test.json"
FEEDBACK_SHA = "50c4a21dc778cf064f731161e2213f21d2951cabd9331a1c524f791055040d02"


def score_row(key, group, state, gold, split):
    return {"id": key, "group_id": group, "state": state, "type": "score", "split": split,
            "instructions": hs.QUESTION["instructions"], "options": hs.QUESTION["criteria"], "gold": gold}


def panel_digest(rows):
    fields = ("id", "group_id", "state", "type", "split", "instructions", "options", "gold", "ranking_context")
    if any(set(r) - set(fields) for r in rows):
        raise ValueError("Unregistered scoring field")
    return study.digest([{key:r[key] for key in fields if key in r} for r in rows])


def clean_panel(rows, tokenizer, room, audit):
    unique = defaultdict(list)
    for row in rows:
        unique[row["group_id"], hs.normalized(row["state"])].append(row)
    clean = []
    for group in unique.values():
        if len({r["gold"] for r in group}) > 1:
            audit["conflicting_duplicate"] += len(group)
            continue
        audit["duplicate"] += len(group) - 1
        clean.append(group[0])
    retained = []
    for start in range(0, len(clean), 128):
        batch = clean[start:start+128]
        tokens = tokenizer([r["state"] for r in batch], add_special_tokens=False, verbose=False)["input_ids"]
        for row, ids in zip(batch, tokens, strict=True):
            if len(ids) > room or tokenizer.mask_token in row["state"]:
                audit["context_or_mask"] += 1
            else:
                retained.append(row)
    return retained


def split_panel(name, rows):
    groups = sorted({r["group_id"] for r in rows}, key=lambda g: study.digest(["cross-score-split", name, g]))
    if len(groups) < 10:
        raise ValueError(f"Too few independent groups for {name}")
    calibration = set(groups[:len(groups)//5])
    return {name+"_"+role: [dict(r, split=role) for r in rows if (r["group_id"] in calibration) == (role=="calibration")]
            for role in ("calibration", "test")}


def prepare():
    train, manifest = helpful.read_frozen("train")
    challenge, _ = helpful.read_frozen("test")
    historical = read_json(ext.MANIFEST)["helpsteer1"]
    if study.sha256_file(ext.HELPSTEER_OUTPUT) != historical["sha256"] or study.sha256_file(FEEDBACK) != FEEDBACK_SHA:
        raise ValueError("External source file has changed")
    parent, parent_id = helpful.model_identity("sft")
    base, base_id = helpful.model_identity("base")
    tok = AutoTokenizer.from_pretrained(Path(base)/"tokenizer", local_files_only=True)
    room = v3.state_room(tok, read_json(Path(base)/"rl_agent_config.json"),
                         {"t":"score", "ins":hs.QUESTION["instructions"], "crit":hs.QUESTION["criteria"]}, 5)
    prior_prompts = {hs.normalized(r["prompt"]) for f in (hs.SOURCE/"train.jsonl.gz", hs.SOURCE/"validation.jsonl.gz",
                     ext.SOURCE/"helpsteer_validation.jsonl.gz") for r in ext.raw_helpsteer(f)}
    prior_hashes = {study.digest(p) for p in prior_prompts}
    with v3.OUTPUT.open(encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            if row["dataset"].startswith("helpsteer3"):
                prior_hashes.add(row["prompt_identity"])
    v3_audit = Counter()
    v3_rows = []
    v3_prompts = set()
    for _, i, item, domain, prompt, last in v3.source_contexts(
            v3.SOURCE, {"validation":v3.SOURCE_SHA["validation"]}, prior_prompts, v3_audit):
        if domain not in ("general","stem") or study.digest(last) in prior_hashes or study.digest(hs.normalized(prompt)) in prior_hashes:
            v3_audit["domain_or_previously_used_prompt"] += 1
            continue
        v3_prompts.update([last, hs.normalized(prompt)])
        # Group on final user request, including variants that differ in earlier conversation turns.
        for side in (1,2):
            votes = v3.extract_ratings(item[f"feedback{side}"])
            answer = item[f"response{side}"]
            if votes is None or not isinstance(answer, str) or not answer.strip():
                v3_audit["missing_response_or_three_votes"] += 1
                continue
            state = hs.full_state({"prompt":prompt,"response":answer})
            v3_rows.append(score_row(f"hs3-val:{i}:{side}", hs.prompt_group_id(last), state, int(median(votes)), "test"))
    v3_panel = clean_panel(v3_rows,tok,room,v3_audit)
    # Ranking compares answers only when the entire scoring prompt also matches.
    for row in v3_panel:
        source_index = int(row["id"].split(":")[1])
        row["ranking_context"] = source_index
    feedback_audit = Counter()
    feedback_rows = []
    ratings = ["Bad", "Could be Improved", "Acceptable", "Excellent"]
    for i, row in enumerate(read_json(FEEDBACK)):
        q = hs.normalized(row["question"])
        if not q or q in v3_prompts or study.digest(q) in prior_hashes:
            feedback_audit["prompt_overlap_or_empty"] += 1
            continue
        ref = row["passage"]["reference"]
        answer = "\n".join(t for t in [ref["page_title"], *(ref["section_headers"] or []), ref["section_content"]] if t)
        if not answer.strip() or not row["rating"]:
            feedback_audit["missing_response_or_rating"] += 1
            continue
        target = 4 * sum(ratings.index(v) for v in row["rating"]) / (3*len(row["rating"]))
        state = hs.full_state({"prompt":row["question"],"response":answer})
        feedback_rows.append(score_row(f"feedbackqa-test:{i}", hs.prompt_group_id(q), state, target, "test"))
    feedback_panel = clean_panel(feedback_rows,tok,room,feedback_audit)
    cells = {**split_panel("helpsteer3",v3_panel), **split_panel("feedbackqa", feedback_panel),
             "helpsteer2": [score_row(r["id"],r["prompt_group_id"],r["state"],r["target_score"],"test") for r in challenge],
             "helpsteer1": [score_row(r["id"],r["group_id"],r["state"],r["gold"],"test") for r in read_jsonl(ext.HELPSTEER_OUTPUT)]}
    pool = defaultdict(list)
    for row in train:
        pool[row["prompt_group_id"]].append(row)
    group_ids = sorted((g for g,rs in pool.items() if len(rs)==2), key=lambda g: study.digest(["cross-score-pairs",g]))[:1024]
    if len(group_ids)!=1024 or len(cells["helpsteer1"])!=484 or len(cells["helpsteer2"])!=498:
        raise ValueError("Unexpected number of training pairs or historical cases")
    training = {r["id"]:score_row(r["id"],g,r["state"],r["target_score"],"train") for g in group_ids for r in pool[g]}
    identities = {c:{"ids":[r["id"] for r in rs],"groups":len({r["group_id"] for r in rs}),"data_sha256":panel_digest(rs)}
                  for c,rs in cells.items()}
    plan = {"protocol_sha256":study.sha256_file(PROTOCOL),"source_data_sha256":manifest["data_sha256"],
            "source_manifest_sha256":study.sha256_file(helpful.MANIFEST),"helpsteer3_raw_sha256":v3.SOURCE_SHA["validation"],
            "helpsteer3_prior_corpus_sha256":study.sha256_file(v3.OUTPUT),"feedbackqa_sha256":FEEDBACK_SHA,
            "feedbackqa_revision":"0e37bee3c27aaf9269bf9c2946be0426e07c64fe","helpsteer1_sha256":historical["sha256"],
            "base":base_id,"parent":parent_id,"constant":float(median([r["target_score"] for r in train])),
            "cells":identities,"room":room,"training_groups":group_ids,
            "filter_counts":{"helpsteer3":dict(v3_audit),"feedbackqa":dict(feedback_audit)}}
    final.frozen_json(PLAN, plan)
    for name, rows in cells.items():
        path = ART / "panels" / (name+".jsonl")
        if path.exists():
            if read_jsonl(path)!=rows:
                raise ValueError(f"Frozen panel changed: {name}")
        else:
            write_jsonl(path,rows)
    plans = {}
    for seed in SEEDS:
        order = list(group_ids)
        random.Random(seed).shuffle(order)
        ids = [r["id"] for g in order for r in pool[g]]
        p = {"panels_sha256":study.sha256_file(PLAN),"seed":seed,"optimizer_updates":64,"score_pair_mean_weights":ARMS,
             "base_model":{"model_sha256":parent_id["model_sha256"]},"learning_rates":[1e-5,4e-5],
             "train_ids":{a:ids for a in ARMS},"train_counts":{a:{"helpsteer2":len(ids)} for a in ARMS}}
        path = OUT / f"seed_{seed}_plan.json"
        final.frozen_json(path,p)
        plans[seed] = (p,path)
    return parent,training,plans


def main():
    parent, training, plans = prepare()
    for seed,(plan,path) in plans.items():
        records = []
        for arm in ARMS:
            print(f"Training {seed} {arm}",flush=True)
            run = ART/f"seed_{seed}"
            study.train_arm(parent,arm,plan,training,run=run,plan_path=path,learning_rates=plan["learning_rates"])
            records.append(study.check_completed(arm,plan,run=run,plan_path=path))
            study.cleanup_cuda()
        for key in ("actual_order_sha256","optimizer_updates","non_padding_tokens","tokens_with_padding"):
            if records[0][key]!=records[1][key]:
                raise ValueError(f"Training budgets differ: {key}")


if __name__ == "__main__":
    main()
