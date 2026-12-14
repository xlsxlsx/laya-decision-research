"""Add independently human-rated hard test cases to the frozen 100K corpus."""

from __future__ import annotations

import gzip
import json
import re
from collections import Counter
from pathlib import Path

from laya.common import build_sequence
from transformers import AutoTokenizer

import run_final_model_calibration as final
import run_multitask_decisions as study
from laya_research.core import read_jsonl, write_jsonl
from prepare_goemotions_noul import normalized
from prepare_hard_cross_source import raw_helpsteer
from prepare_helpsteer2 import QUESTION, SOURCE as HELPSTEER2, full_state
from run_multitask_replication import read_json

PROTOCOL = study.ROOT / "docs/hard_test_quota_and_scale_protocol.md"
SOURCE = study.ROOT / "data/source/helpsteer3_feedback"
PREFERENCE_SOURCE = study.ROOT / "data/source/helpsteer3_preference"
OUTPUT = study.ROOT / "data/processed/expanded_decision_corpus_v2.jsonl"
MANIFEST = study.ROOT / "reports/expanded_decision_corpus_v2_manifest.json"
REVISION = "f6d145777bcbde96137596340fab89793acd1031"
SOURCE_SHA = {"train": "6f51cf5b7224436b0c5a4c80b280eddc566f7d2b589f5a4be0ba7a3637f0519c",
              "validation": "b86f71581a83f610ec5416029422f84ff1fc005e77b56c7634486ef9f6f12ceb"}
PREFERENCE_SHA = {"train": "32b52e1d378f8dab1e4c9ae549da49a5d6fc0875aeafe3f9139e6053beb906bb",
                  "validation": "cd0d8b6efd7869a44c1b5ff91701232062555829b3c838abfd770d7dab6c7861"}
PHRASES = ("not", "slightly", "partially", "mostly", "perfectly")
OPTIONS = [f"{word.capitalize()} helpful" for word in PHRASES]
PREFERENCE_OPTIONS = [{"label": "Answer A", "description": "The answer under the Answer A heading"},
                      {"label": "Answer B", "description": "The answer under the Answer B heading"}]
PREFERENCE_INSTRUCTIONS = "Select the answer that is more helpful for the user's request in the conversation."
RATING_PREFIX = re.compile(r"\s*(?:the|this) (?:response|answer) is (not|slightly|partially|mostly|perfectly) helpful\b", re.IGNORECASE)
TARGET_ADDITIONS = 4000
SAMPLE_SEED = 20261217


def extract_ratings(feedback):
    if not isinstance(feedback, list) or len(feedback) != 3:
        return None
    values = []
    for item in feedback:
        found = RATING_PREFIX.match(item) if isinstance(item, str) else None
        if found is None:
            return None
        values.append(PHRASES.index(found.group(1).lower()))
    return values


def protected_ids(data):
    used = {row["id"] for row in data if row.get("train_pool") == "sft"}
    for path in (study.PLAN, study.ROOT / "reports/final_hard_continuation_plan.json"):
        for ids in read_json(path)["train_ids"].values():
            used.update(ids)
    old = read_json(study.ROOT / "reports/goemotions_noul_continuation_plan.json")
    for relative in old["paths"].values():
        used.update(row["id"] for row in read_jsonl(study.ROOT / relative))
    return used


def tokenize_filter(candidates, tokenizer, room, counts):
    retained = []
    for start in range(0, len(candidates), 512):
        batch = candidates[start:start+512]
        token_ids = tokenizer([row["state"] for row in batch], add_special_tokens=False, verbose=False)["input_ids"]
        for row, ids in zip(batch, token_ids, strict=True):
            if len(ids) > room or tokenizer.mask_token in row["state"]:
                counts["responses_too_long_or_masked"] += 1
            else:
                retained.append(row)
    return retained


def source_contexts(directory, hashes, prior_prompts, counts):
    for split, checksum in hashes.items():
        path = directory / f"{split}.jsonl.gz"
        if study.sha256_file(path) != checksum:
            raise ValueError(f"Wrong upstream HelpSteer3 file: {split}")
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for i, line in enumerate(stream):
                item = json.loads(line)
                counts[f"raw_{split}_contexts"] += 1
                domain = item["domain"].casefold()
                if domain != "code" and (domain not in ("general", "stem") or item["language"].casefold() != "english"):
                    counts["contexts_outside_english_scope"] += 1
                    continue
                context = item["context"]
                if not context or context[-1].get("role") != "user" or any(not isinstance(x.get("content"), str) for x in context):
                    counts["contexts_missing_user_or_text"] += 1
                    continue
                last_prompt = normalized(context[-1]["content"])
                if not last_prompt or last_prompt in prior_prompts:
                    counts["contexts_empty_or_previous_prompt_overlap"] += 1
                    continue
                prompt = (context[0]["content"] if len(context) == 1 else
                          "\n\n".join(f"{x['role'].capitalize()}:\n{x['content']}" for x in context))
                yield split, i, item, domain, prompt, last_prompt


def unique_prompts(candidates, counts, prior_rows=()):
    # Drop complete-input duplicates with conflicting majority grades before selecting prompt groups.
    labels_by_state = {}
    conflict = set()
    for row in candidates:
        key = normalized(row["state"])
        if labels_by_state.setdefault(key, row["gold"]) != row["gold"]:
            conflict.add(key)
    groups = {row["group_id"] for row in prior_rows}
    prompts = {row["prompt_identity"] for row in prior_rows}
    texts = {normalized(row["state"]) for row in prior_rows}
    eligible = []
    for row in sorted(candidates, key=lambda x: (x.get("difficulty_basis") == "unanimous_slight_preference",
                                                study.digest([SAMPLE_SEED, "hard-test", x["id"]]))):
        key = normalized(row["state"])
        if key in conflict:
            counts["responses_with_conflicting_duplicate_label"] += 1
        elif row["group_id"] in groups or row["prompt_identity"] in prompts or key in texts:
            counts["responses_repeating_test_prompt"] += 1
        else:
            groups.add(row["group_id"])
            prompts.add(row["prompt_identity"])
            texts.add(key)
            eligible.append(row)
    return eligible


def state_room(tokenizer, config, question, count):
    prefix, markers = build_sequence(tokenizer, "", question, config["max_len"], config["head_max_len"], state_ids=[])
    if len(markers) != count:
        raise ValueError(f"Hard-test question lost option markers: {question['t']}")
    return config["max_len"] - len(prefix)


def second_scored_responses(qualified_score_rows, selected, excluded):
    primary = {row["id"].rsplit(":", 1)[0]: row for row in selected if row["type"] == "score"}
    labels = {}
    conflicts = set()
    for row in qualified_score_rows:
        text = normalized(row["state"])
        if labels.setdefault(text, row["gold"]) != row["gold"]:
            conflicts.add(text)
    seen = {normalized(row["state"]) for row in selected}
    supplemental = []
    for row in sorted(qualified_score_rows, key=lambda row: study.digest([SAMPLE_SEED, "second-response", row["id"]])):
        key = row["id"].rsplit(":", 1)[0]
        first = primary.get(key)
        if first is None or first["id"] == row["id"]:
            continue
        text = normalized(row["state"])
        if row["group_id"] != first["group_id"] or text in seen or text in conflicts:
            excluded["second_responses_with_duplicate_or_conflict"] += 1
            continue
        seen.add(text)
        supplemental.append(dict(row, second_independently_rated_response=True))
        del primary[key]
    return supplemental


def candidates_for_release(data):
    base_path = Path(study.model_identity("base")[0])
    tokenizer = AutoTokenizer.from_pretrained(base_path / "tokenizer", local_files_only=True)
    config = read_json(base_path / "rl_agent_config.json")
    score_room = state_room(tokenizer, config, {"t": "score", "ins": QUESTION["instructions"], "crit": OPTIONS}, 5)
    choice_room = state_room(tokenizer, config, {"t": "choice", "ins": PREFERENCE_INSTRUCTIONS,
                             "crit": {x["label"]: x["description"] for x in PREFERENCE_OPTIONS}}, 2)
    prompt_sources = [HELPSTEER2 / "train.jsonl.gz", HELPSTEER2 / "validation.jsonl.gz",
                      study.ROOT / "data/source/cross_source_validation/helpsteer_validation.jsonl.gz"]
    prior_prompts = {normalized(row["prompt"]) for path in prompt_sources for row in raw_helpsteer(path)}
    prior_states = {normalized(row["state"]) for row in data}
    score_audit, choice_audit = Counter(), Counter()
    score, choice = [], []
    for split, i, item, domain, prompt, last_prompt in source_contexts(SOURCE, SOURCE_SHA, prior_prompts, score_audit):
        for side in (1, 2):
            votes = extract_ratings(item[f"feedback{side}"])
            if votes is None:
                score_audit["responses_without_three_parseable_votes"] += 1
                continue
            gold, count = Counter(votes).most_common(1)[0]
            if count != 2:
                score_audit["responses_without_2_to_1_majority"] += 1
                continue
            response = item[f"response{side}"]
            if not isinstance(response, str) or not response.strip():
                score_audit["responses_empty"] += 1
                continue
            state = full_state({"prompt": prompt, "response": response})
            if normalized(state) in prior_states:
                score_audit["responses_with_prior_text_overlap"] += 1
                continue
            row_id = f"helpsteer3-feedback:{split}:{i:05d}:{side}"
            score.append({"id": row_id, "source_id": row_id, "dataset": "helpsteer3_feedback",
                          "group_id": "helpsteer3:" + study.digest(normalized(prompt)),
                          "prompt_identity": study.digest(last_prompt), "task": "helpsteer3_helpfulness", "type": "score",
                          "split": "test", "source_split": split, "category": "difficult", "source_domain": domain,
                          "state": state, "instructions": QUESTION["instructions"], "options": OPTIONS, "gold": gold,
                          "human_ratings": votes})
    context_qualified_score = tokenize_filter(score, tokenizer, score_room, score_audit)
    score_rows = unique_prompts(context_qualified_score, score_audit)

    for split, i, item, domain, prompt, last_prompt in source_contexts(PREFERENCE_SOURCE, PREFERENCE_SHA, prior_prompts, choice_audit):
        raw_votes = [entry["score"] for entry in item["individual_preference"]]
        if len(raw_votes) != 3 or any(type(v) is not int or not -3 <= v <= 3 for v in raw_votes):
            choice_audit["responses_without_three_parseable_votes"] += 1
            continue
        winner, count = Counter((v > 0) - (v < 0) for v in raw_votes).most_common(1)[0]
        close = count == 3 and sum(abs(v) == 1 for v in raw_votes) >= 2
        if winner == 0 or (count != 2 and not close):
            choice_audit["responses_without_disagreement_or_slight_preference"] += 1
            continue
        answers = [item["response1"], item["response2"]]
        if any(not isinstance(answer, str) or not answer.strip() for answer in answers) or normalized(answers[0]) == normalized(answers[1]):
            choice_audit["responses_empty_or_identical"] += 1
            continue
        row_id = f"helpsteer3-preference:{split}:{i:05d}"
        swap = int(study.digest([SAMPLE_SEED, "answer-order", row_id]), 16) % 2
        if swap:
            answers.reverse()
        label_index = int(winner > 0) ^ swap
        state = f"User prompt:\n{prompt}\n\nAnswer A:\n{answers[0]}\n\nAnswer B:\n{answers[1]}"
        if normalized(state) in prior_states:
            choice_audit["responses_with_prior_text_overlap"] += 1
            continue
        choice.append({"id": row_id, "source_id": row_id, "dataset": "helpsteer3_preference",
                       "group_id": "helpsteer3:" + study.digest(normalized(prompt)), "prompt_identity": study.digest(last_prompt),
                       "task": "helpsteer3_preference", "type": "choice", "split": "test", "source_split": split,
                       "source_domain": domain, "category": "difficult", "state": state, "instructions": PREFERENCE_INSTRUCTIONS,
                       "options": PREFERENCE_OPTIONS, "gold": PREFERENCE_OPTIONS[label_index]["label"],
                       "human_preference_scores": raw_votes, "answers_swapped": bool(swap), "candidate_contains_gold": True,
                       "difficulty_basis": "unanimous_slight_preference" if close else "2_to_1_preference"})
    choice_rows = unique_prompts(tokenize_filter(choice, tokenizer, choice_room, choice_audit), choice_audit, score_rows)
    primary = score_rows + choice_rows
    second = second_scored_responses(context_qualified_score, primary, score_audit) if len(primary) < TARGET_ADDITIONS else []
    eligibility = {"feedback_unique": len(score_rows), "preference": len(choice_rows), "feedback_second_response": len(second)}
    exclusions = {"feedback": dict(score_audit), "preference": dict(choice_audit)}
    return primary + second, eligibility, exclusions, prompt_sources


def prepare():
    data, _, before_sha = study.read_corpus()
    heldout_before = sum(row["split"] == "test" and row.get("category") == "difficult" for row in data)
    eligible, counts, exclusions, references = candidates_for_release(data)
    added = eligible[:TARGET_ADDITIONS]
    used = protected_ids(data)
    reserve = sorted((row for row in data if row.get("train_pool") == "continuation" and row["split"] == "train"),
                     key=lambda r: (r["id"] in used, study.digest([SAMPLE_SEED, "retire", r["id"]])))
    removed = {row["id"] for row in reserve[:len(added)]}
    rows = [row for row in data if row["id"] not in removed] + added
    difficulty = sum(row["split"] == "test" and row.get("category") == "difficult" for row in rows)
    ratio = difficulty / len(rows)
    if not 0.10 <= ratio <= 0.20 or len(rows) != 100_000 or difficulty != heldout_before + len(added):
        raise ValueError(f"Not enough research-grade hard additions for release: {len(added)}; ratio={ratio:.5f}")
    ids = {row["id"] for row in rows}
    source_ids = {row["source_id"] for row in rows}
    states = {normalized(row["state"]) for row in rows}
    partitions = {}
    for row in rows:
        if partitions.setdefault(row["group_id"], row["split"]) != row["split"]:
            raise ValueError(f"Corpus v2 group crossed splits: {row['group_id']}")
    if len(ids) != len(rows) or len(source_ids) != len(rows) or len(states) != len(rows):
        raise ValueError("Corpus v2 duplicates after applying hard-test quota")
    if OUTPUT.exists():
        if read_jsonl(OUTPUT) != rows:
            raise ValueError("Existing frozen v2 corpus differs")
    else:
        write_jsonl(OUTPUT, rows)
    manifest = {"corpus": study.relative(OUTPUT), "corpus_sha256": study.sha256_file(OUTPUT), "decisions": len(rows),
                "parent_corpus_sha256": before_sha, "protocol_sha256": study.sha256_file(PROTOCOL),
                "source": {"dataset": "nvidia/HelpSteer3 feedback and preference", "revision": REVISION,
                           "license": "CC-BY-4.0", "source_files_sha256": {"feedback": SOURCE_SHA, "preference": PREFERENCE_SHA}},
                "prior_prompt_sources_sha256": {study.relative(p): study.sha256_file(p) for p in references},
                "counts_by_split": dict(Counter(r["split"] for r in rows)), "counts_by_type": dict(Counter(r["type"] for r in rows)),
                "counts_by_dataset_and_split": dict(sorted(Counter(f'{r["dataset"]}/{r["split"]}' for r in rows).items())),
                "previous_hard_test_count": heldout_before, "hard_test_count": difficulty, "hard_test_ratio_of_corpus": ratio,
                "eligible_new_helpsteer3_count": counts, "hard_test_ids_added": [r["id"] for r in added],
                "added_gold_counts": dict(Counter(f"{r['type']}/{r['gold']}" for r in added)),
                "added_difficulty_counts": dict(Counter(r.get("difficulty_basis", "2_to_1_score") for r in added)),
                "added_independent_prompt_groups": len({r["group_id"] for r in added}),
                "added_second_responses": sum(bool(r.get("second_independently_rated_response")) for r in added),
                "added_domains": dict(Counter(r["source_domain"] for r in added)), "source_filter_audit": exclusions,
                "train_ids_removed": sorted(removed), "historically_trained_ids_removed": len(removed & used)}
    final.frozen_json(MANIFEST, manifest)
    print(f"100K v2: {len(added)} new human-rated hard rows; {difficulty}/{len(rows)} hard test ({ratio:.2%}); "
          f"{manifest['counts_by_split']['train']} train", flush=True)


if __name__ == "__main__":
    prepare()
