"""Freeze paired-answer panels, question-level splits and nested target-label budgets."""

import gzip
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

import prepare_helpsteer2 as hs
import run_final_model_calibration as final
import train_cross_source_score as prior
from run_multitask_replication import read_json
from laya_research.core import read_jsonl, write_jsonl

study = prior.study
ROOT = study.ROOT
OUT = ROOT / "reports/score_calibration_budget"
ART = ROOT / "artifacts/score_calibration_budget"
PROTOCOL = ROOT / "docs/score_calibration_budget_protocol.md"
PLAN = OUT / "plan.json"
SOURCES = {
    "prism": ("data/source/prism-alignment/utterances.jsonl", "7829679350031d6678fa42b8106b2d05051bf9feea348a294400347af4a6deb4",
              "18ab5cfb37456f4ec8cbc00212ce54cf7b1239f6"),
    "oasst1": ("data/source/oasst1/2023-04-12_oasst_ready.messages.jsonl.gz", "286a6e9a5a413b3272ae9c0b5a20d327983dea1c24342ae28cb244a6da65185c",
               "fdf72ae0827c1cda404aff25b6603abec9e3399b"),
}
MODELS = ("base", "score_sft", "final_mixed")
BUDGETS = (0, 10, 25, 50, 100)
DRAWS = 500


def normalize(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def prior_questions():
    blocked = set()
    for path in [hs.SOURCE / "train.jsonl.gz", hs.SOURCE / "validation.jsonl.gz",
                 prior.ext.SOURCE / "helpsteer_validation.jsonl.gz"]:
        blocked.update(normalize(r["prompt"]) for r in prior.ext.raw_helpsteer(path))
    blocked.update(normalize(r["question"]) for r in read_json(prior.FEEDBACK))
    def add_states(rows):
        for r in rows:
            state = r["state"]
            if state.startswith("User prompt:\n") and "\n\nAssistant response:\n" in state:
                prompt = state[len("User prompt:\n"):].split("\n\nAssistant response:\n", 1)[0]
                blocked.add(normalize(prompt))
    for path in (prior.ART / "panels").glob("*.jsonl"):
        add_states(read_jsonl(path))
    with prior.v3.OUTPUT.open(encoding="utf8") as f:
        ids = set()
        for line in f:
            r = json.loads(line)
            if r.get("prompt_identity"):
                ids.add(r["prompt_identity"])
            add_states([r])
    return blocked, ids


def models():
    base, b = prior.helpful.model_identity("base")
    specialist, s = prior.helpful.model_identity("sft")
    previous = read_json(prior.PLAN)
    if b != previous["base"] or s != previous["parent"]:
        raise ValueError("Previous scoring references changed")
    selected = read_json(final.SELECTION)["selected_model"]
    mixed = ROOT / selected["checkpoint"]
    temp = read_json(final.TEMPERATURES)
    if (study.model_hashes(mixed) != selected["checkpoint_hashes"] or temp["checkpoint_sha256"] != selected["checkpoint_hashes"]
            or temp["selection_sha256"] != study.sha256_file(final.SELECTION)):
        raise ValueError("Final delivery weights or temperature changed")
    paths = dict(zip(MODELS, (Path(base), Path(specialist), mixed), strict=True))
    identity = {k: {"hashes": study.model_hashes(v), "relative_temperature": 1.0} for k, v in paths.items()}
    identity["final_mixed"]["relative_temperature"] = temp["by_domain"]["helpsteer2"]["relative_temperature"]
    return paths, identity


def prism(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            if r["turn"] == 0 and 1 <= r["score"] <= 100:
                yield (r["conversation_id"], r["user_id"], r["user_prompt"], r["utterance_id"],
                       r["model_response"], 4*(r["score"]-1)/99)


def oasst(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        rows = [r for r in map(json.loads, f) if r.get("lang") == "en" and r.get("review_result") is True
                and not r.get("deleted") and not r.get("synthetic") and r.get("text")]
    prompts = {r["message_id"]: r["text"] for r in rows if r["role"] == "prompter" and not r.get("parent_id")}
    for r in rows:
        parent = r.get("parent_id")
        rating = (r.get("labels") or {}).get("helpfulness") or {}
        if parent in prompts and r["role"] == "assistant" and rating.get("count", 0) > 0 and 0 <= rating["value"] <= 1:
            yield parent, None, prompts[parent], r["message_id"], r["text"], 4*rating["value"]


def candidates(source, blocked, prior_ids, tokenizer, room):
    path, expected, _ = SOURCES[source]
    if study.sha256_file(ROOT / path) != expected:
        raise ValueError(f"Unexpected public file for {source}")
    records = list((prism if source == "prism" else oasst)(ROOT / path))
    roots = defaultdict(set)
    for group, _, prompt, *_ in records:
        roots[normalize(prompt)].add(group)
    answers = defaultdict(list)
    audit = Counter()
    for start in range(0, len(records), 256):
        batch = records[start:start+256]
        states = [hs.full_state({"prompt": r[2], "response": r[4]}) for r in batch]
        tokenized = tokenizer(states, add_special_tokens=False, verbose=False)["input_ids"]
        for (group, author, prompt, row_id, response, target), state, tokens in zip(batch, states, tokenized, strict=True):
            q = normalize(prompt)
            if not q or not normalize(response) or len(roots[q]) != 1:
                audit["empty_or_multiple_roots"] += 1
            elif q in blocked or study.digest(hs.normalized(prompt)) in prior_ids:
                audit["prior_question"] += 1
            elif len(tokens) > room or tokenizer.mask_token in state:
                audit["length_or_mask"] += 1
            else:
                answers[q].append((normalize(response), row_id, target, state, author))
    kept = {}
    for q, records in answers.items():
        distinct = defaultdict(list)
        for r in records:
            distinct[r[0]].append(r)
        pool = [min(rs, key=lambda x: x[1]) for rs in distinct.values() if len({r[2] for r in rs}) == 1]
        if len(pool) < 2:
            audit["questions_with_fewer_than_two_distinct_answers"] += 1
            continue
        selected = sorted(pool, key=lambda r: study.digest(["budget-answers-v1", source, r[1]]))[:2]
        group = study.digest([source, q])
        kept[q] = (selected[0][4], [prior.score_row(f"{source}:{r[1]}", group, r[3], r[2], "test") for r in selected])
    return kept, set(roots), dict(audit)


def freeze_rows(path, rows):
    if path.exists():
        if read_jsonl(path) != rows:
            raise ValueError(f"Frozen input changed: {path}")
    else:
        write_jsonl(path, rows)


def main():
    paths, identity = models()
    tokenizer = AutoTokenizer.from_pretrained(paths["base"] / "tokenizer", local_files_only=True)
    question = {"t": "score", "ins": hs.QUESTION["instructions"], "crit": hs.QUESTION["criteria"]}
    room = prior.v3.state_room(tokenizer, read_json(paths["base"] / "rl_agent_config.json"), question, 5)
    blocked, prior_ids = prior_questions()
    panels = {s: candidates(s, blocked, prior_ids, tokenizer, room) for s in SOURCES}
    entries = {}
    for index, (s, (rows_by_question, _, audit)) in enumerate(panels.items()):
        other = "prism" if s == "oasst1" else "oasst1"
        eligible, seen_authors = [], set()
        for q in sorted(rows_by_question, key=lambda q: study.digest(["budget-split-v1", s, q])):
            author, rows = rows_by_question[q]
            if q in panels[other][1] or (author is not None and author in seen_authors):
                continue
            seen_authors.add(author)
            eligible.append(rows)
        ncal = min(300, max(150, len(eligible)//3))
        roles = {"calibration": eligible[:ncal], "test": eligible[ncal:ncal+600]}
        if min(map(len, roles.values())) < 100:
            raise ValueError(f"Insufficient paired questions for {s}: {len(eligible)}")
        cells = {}
        for role, groups in roles.items():
            rows = [dict(r, split=role) for g in groups for r in g]
            path = ART / "panels" / f"{s}_{role}.jsonl"
            freeze_rows(path, rows)
            cells[role] = {"sha256": study.sha256_file(path), "questions": len(groups), "answers": len(rows)}
        rng = np.random.default_rng(20261210 + index)
        draws = [rng.permutation(ncal)[:100].tolist() for _ in range(DRAWS)]
        target = OUT / f"{s}_draws.json"
        final.frozen_json(target, {"indices_are_zero_based_question_positions": True, "nested_draws": draws})
        entries[s] = {"eligible_questions": len(eligible), "cells": cells, "draws_sha256": study.sha256_file(target),
                      "raw_sha256": SOURCES[s][1], "source_revision": SOURCES[s][2], "filter_counts": audit}
    final.frozen_json(PLAN, {"protocol_sha256": study.sha256_file(PROTOCOL), "sources": entries, "model_identity": identity,
                             "budgets": list(BUDGETS), "draws": DRAWS, "state_token_budget": room})
    print(entries, flush=True)


if __name__ == "__main__":
    main()
