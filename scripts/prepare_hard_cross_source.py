"""Freeze independent HelpSteer and EmotionLines evaluation inputs locally."""

from __future__ import annotations

import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from laya.common import build_sequence
from transformers import AutoTokenizer

import run_final_hard_continuation as hard
import run_final_model_calibration as final
import run_multitask_decisions as study
from laya_research.core import read_jsonl, write_jsonl
from prepare_goemotions_noul import AMBIGUOUS, DATA as GOEMOTIONS, INSTRUCTIONS as NEUTRAL_QUESTION, normalized
from prepare_helpsteer2 import QUESTION as SCORE_QUESTION, SOURCE as HELPSTEER2, full_state
from run_multitask_replication import read_json

SOURCE = study.ROOT / "data/source/cross_source_validation"
INPUTS = {
    "helpsteer_validation.jsonl.gz": "5dd705a443e4973a37d4e384271dc325e329f34966ddc3dbd06cd459ebad947e",
    "2018_EmotionX.zip": "427e7c43d73948cc94e89589ae168f292fe691037421b945c8816fbaac2661fd",
}
MANIFEST = study.ROOT / "reports/hard_cross_source_data_manifest.json"
HELPSTEER_OUTPUT = study.ROOT / "data/processed/helpsteer1_external_test.jsonl"
EMOTION_DOMAINS = ("friends", "emotionpush")


def raw_helpsteer(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def helpsteer_rows(tokenizer, config):
    existing_prompts = {normalized(row["prompt"]) for split in ("train", "validation")
                        for row in raw_helpsteer(HELPSTEER2 / f"{split}.jsonl.gz")}
    raw = raw_helpsteer(SOURCE / "helpsteer_validation.jsonl.gz")
    candidates = defaultdict(list)
    counts = Counter()
    prefix, markers = build_sequence(tokenizer, "", {"t": "score", "ins": SCORE_QUESTION["instructions"],
                                  "crit": SCORE_QUESTION["criteria"]}, config["max_len"], config["head_max_len"], state_ids=[])
    if len(markers) != 5:
        raise ValueError("Frozen helpfulness question needs five grade markers")
    for i, row in enumerate(raw):
        prompt = normalized(row["prompt"])
        response = normalized(row["response"])
        if prompt in existing_prompts:
            counts["helpsteer2_prompt_overlap"] += 1
            continue
        if not prompt or not response:
            counts["empty_input"] += 1
            continue
        if type(row["helpfulness"]) is not int or not 0 <= row["helpfulness"] <= 4:
            raise ValueError(f"Missing ordinal grade for external row {i}")
        state = full_state(row)
        ids = tokenizer(state, add_special_tokens=False, verbose=False)["input_ids"]
        if tokenizer.mask_token in state or len(prefix) + len(ids) > config["max_len"]:
            counts["context_or_mask"] += 1
            continue
        candidates[prompt, response].append({"id": f"helpsteer1:validation:{i:05d}", "dataset": "helpsteer1",
              "group_id": study.digest(["helpsteer1-prompt", prompt]), "state": state, "type": "score",
              "instructions": SCORE_QUESTION["instructions"], "options": SCORE_QUESTION["criteria"],
              "gold": row["helpfulness"], "split": "test", "source_split": "validation"})
    retained = []
    for group in candidates.values():
        if len({row["gold"] for row in group}) > 1:
            counts["duplicate_label_conflict"] += len(group)
        else:
            retained.append(group[0])
            counts["duplicate_within_source"] += len(group) - 1
    if len(retained) + sum(counts.values()) != len(raw):
        raise ValueError("HelpSteer v1 filters do not account for all rows")
    return retained, {"source_rows": len(raw), "exclusions": dict(counts), "retained": len(retained),
                      "prompt_groups": len({r["group_id"] for r in retained}),
                      "grade_counts": {str(k): n for k, n in sorted(Counter(r["gold"] for r in retained).items())}}


def emotion_rows(data, tokenizer, config):
    existing = {normalized(row["state"]) for row in data}
    for path in (GOEMOTIONS, AMBIGUOUS):
        existing.update(normalized(row["state"]) for row in read_jsonl(path))
    candidates = defaultdict(list)
    counts = {domain: Counter() for domain in EMOTION_DOMAINS}
    sources = {domain: Counter() for domain in EMOTION_DOMAINS}
    with ZipFile(SOURCE / "2018_EmotionX.zip") as archive:
        for domain in EMOTION_DOMAINS:
            # Give the original official-test cases priority if exact repetitions share a label.
            for split in ("test", "dev", "train"):
                dialogues = json.loads(archive.read(f"{domain}.{split}.json"))
                for d_id, dialogue in enumerate(dialogues):
                    for u_id, utterance in enumerate(dialogue):
                        sources[domain][split] += 1
                        state = utterance["utterance"]
                        text = normalized(state)
                        if not text or tokenizer.mask_token in state:
                            counts[domain]["empty_or_mask"] += 1
                            continue
                        if text in existing:
                            counts[domain]["original_project_text_overlap"] += 1
                            continue
                        annotation = utterance["annotation"]
                        if len(annotation) != 7 or not annotation.isascii() or not annotation.isdigit() or sum(map(int, annotation)) != 5:
                            raise ValueError(f"Malformed EmotionLines votes: {domain}/{split}/{d_id}/{u_id}")
                        votes = int(annotation[0])
                        prefix = f"emotionlines:{domain}:{split}:{d_id:04d}"
                        candidates[text].append({"id": f"{prefix}:{u_id:03d}", "dataset": domain,
                              "group_id": prefix, "state": state, "type": "noul", "instructions": NEUTRAL_QUESTION,
                              "gold": votes >= 3, "options": [False, True], "neutral_votes": votes,
                              "category": "difficult" if 0 < votes < 5 else "normal", "split": "test", "source_split": split})

    retained = {domain: [] for domain in EMOTION_DOMAINS}
    prefix, markers = build_sequence(tokenizer, "", {"t": "noul", "ins": NEUTRAL_QUESTION}, config["max_len"],
                                     config["head_max_len"], state_ids=[])
    if len(markers) != 2:
        raise ValueError("Frozen neutral question needs two markers")
    for group in candidates.values():
        # Preserve a unique input and discard a group entirely if its binary labels disagree.
        if len({row["gold"] for row in group}) > 1:
            for row in group:
                counts[row["dataset"]]["duplicate_label_conflict"] += 1
            continue
        group.sort(key=lambda row: (row["source_split"] != "test", row["id"]))
        row = group[0]
        for duplicate in group[1:]:
            counts[duplicate["dataset"]]["duplicate_within_emotionlines"] += 1
        if len(prefix) + len(tokenizer(row["state"], add_special_tokens=False, verbose=False)["input_ids"]) > config["max_len"]:
            counts[row["dataset"]]["too_long"] += 1
            continue
        retained[row["dataset"]].append(row)

    metadata = {}
    for domain, rows in retained.items():
        if len(rows) + sum(counts[domain].values()) != sum(sources[domain].values()):
            raise ValueError(f"EmotionLines filters do not account for {domain} rows")
        metadata[domain] = {"source_role_counts": dict(sources[domain]), "exclusions": dict(counts[domain]),
                            "unique_rows": len(rows), "all_disagreement": sum(row["category"] == "difficult" for row in rows),
                            "test_ids": [row["id"] for row in rows if row["source_split"] == "test"],
                            "other_roles_difficult_ids": [row["id"] for row in rows if row["source_split"] != "test" and row["category"] == "difficult"],
                            "content_digest": study.digest(rows)}
    return retained, metadata


def prepare(data, corpus_hash):
    for name, expected in INPUTS.items():
        if study.sha256_file(SOURCE / name) != expected:
            raise ValueError(f"Source input hash changed: {name}")
    base = Path(study.model_identity("base")[0])
    tokenizer = AutoTokenizer.from_pretrained(base / "tokenizer", local_files_only=True)
    config = read_json(base / "rl_agent_config.json")
    helpsteer, helps = helpsteer_rows(tokenizer, config)
    emotions, ems = emotion_rows(data, tokenizer, config)
    if HELPSTEER_OUTPUT.exists():
        if helpsteer != read_jsonl(HELPSTEER_OUTPUT):
            raise ValueError("External HelpSteer freeze differs")
    else:
        write_jsonl(HELPSTEER_OUTPUT, helpsteer)
    manifest = {"protocol_sha256": study.sha256_file(hard.PROTOCOL), "corpus_sha256": corpus_hash,
                "source_sha256": INPUTS,
                "source_urls": {"helpsteer": "https://huggingface.co/datasets/nvidia/HelpSteer/tree/3ca5d59c1bc1080af195b4254e7407db60b6f450",
                                "emotionlines": "https://github.com/bshmueli/EmotionX-2019"},
                "helpsteer2_source_sha256": {split: study.sha256_file(HELPSTEER2 / f"{split}.jsonl.gz") for split in ("train", "validation")},
                "goemotions_reference_sha256": {study.relative(path): study.sha256_file(path) for path in (GOEMOTIONS, AMBIGUOUS)},
                "helpsteer1": {**helps, "path": study.relative(HELPSTEER_OUTPUT), "sha256": study.sha256_file(HELPSTEER_OUTPUT)},
                "emotionlines": ems}
    final.frozen_json(MANIFEST, manifest)
    return {"helpsteer1": helpsteer, **{domain: [r for r in rows if r["source_split"] == "test"]
                                      for domain, rows in emotions.items()}}


if __name__ == "__main__":
    data, _, digest = study.read_corpus()
    print({domain: len(rows) for domain, rows in prepare(data, digest).items()})
