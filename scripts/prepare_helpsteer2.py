"""Freeze human helpfulness score rows that fit Laya without context truncation."""

from __future__ import annotations

import gzip
import hashlib
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from laya.common import build_sequence, render_options
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/source/helpsteer2"
DATA = ROOT / "data/processed/helpsteer2_helpfulness.jsonl"
MANIFEST = ROOT / "reports/helpsteer2_manifest.json"
PROTOCOL = ROOT / "docs/helpsteer2_experiment_protocol.md"
SOURCE_REVISION = "990b2711a36180dd19d9c94b8627844866f8982a"
MODEL_ID = "convaiinnovations/laya"
MODEL_REVISION = "55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851"
SEED = 20261116
ATTRIBUTES = ("helpfulness", "correctness", "coherence", "complexity", "verbosity")
QUESTION = {
    "type": "score",
    "instructions": "Rate the overall helpfulness of the assistant response to the user prompt. Consider whether it meets the request.",
    "criteria": ["Not helpful at all", "Slightly helpful", "Moderately helpful", "Mostly helpful", "Fully helpful"],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def prompt_group_id(prompt: str) -> str:
    return hashlib.sha256(normalized(prompt).encode("utf-8")).hexdigest()


def full_state(row: dict) -> str:
    return "User prompt:\n" + row["prompt"] + "\n\nAssistant response:\n" + row["response"]


def freeze_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != value:
        raise ValueError(f"Frozen artifact differs: {path}")
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    if not PROTOCOL.exists():
        raise ValueError("Freeze HelpSteer2 protocol before deriving data")
    source = {}
    for split, expected in (("train", 20324), ("validation", 1038)):
        with gzip.open(SOURCE / f"{split}.jsonl.gz", "rt", encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        if len(rows) != expected or any(
                not isinstance(row["prompt"], str) or not isinstance(row["response"], str) or
                any(not isinstance(row[k], int) or not 0 <= row[k] <= 4 for k in ATTRIBUTES)
                for row in rows):
            raise ValueError("Unexpected main HelpSteer2 schema or rounded score grid")
        source[split] = [dict(row, source_split=split, source_index=i,
                              source_id=f"helpsteer2:{split}:{i:05d}",
                              prompt_group_id=prompt_group_id(row["prompt"]))
                         for i, row in enumerate(rows)]
    model_dir = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True,
                                      allow_patterns=["rl_agent_config.json", "tokenizer/*"]))
    cfg = json.loads((model_dir / "rl_agent_config.json").read_text(encoding="utf-8"))
    if cfg["max_len"] != 512 or cfg["head_max_len"] != 192:
        raise ValueError("Frozen Laya context settings changed")
    tok = AutoTokenizer.from_pretrained(str(model_dir / "tokenizer"), local_files_only=True)
    internal = {"t": "score", "ins": QUESTION["instructions"], "crit": QUESTION["criteria"]}
    prefix, markers = build_sequence(tok, "", internal, 512, 192, state_ids=[])
    room = 512 - len(prefix)
    if len(prefix) != 65 or len(markers) != 5 or len(render_options(internal)) != 5:
        raise ValueError("Unexpected rubric token budget")
    if tok.decode(prefix).count(QUESTION["instructions"]) != 1:
        raise ValueError("Scoring instructions were truncated")
    exclusions = []
    validation_prompts = {row["prompt_group_id"] for row in source["validation"]}
    overlap_prompts = validation_prompts & {row["prompt_group_id"] for row in source["train"]}
    cleaned = {}
    for split, rows in source.items():
        by_pair = defaultdict(list)
        for row in rows:
            if split == "train" and row["prompt_group_id"] in overlap_prompts:
                exclusions.append({"source_id": row["source_id"], "reason": "prompt_overlap_official_validation"})
            else:
                by_pair[(row["prompt_group_id"], normalized(row["response"]))].append(row)
        cleaned[split] = []
        for pair in by_pair.values():
            if len({row["helpfulness"] for row in pair}) > 1:
                exclusions.extend({"source_id": row["source_id"], "reason": "conflicting_duplicate_pair"}
                                  for row in pair)
            else:
                cleaned[split].append(pair[0])
                exclusions.extend({"source_id": row["source_id"], "reason": "duplicate_prompt_response_pair"}
                                  for row in pair[1:])
        cleaned[split].sort(key=lambda row: row["source_index"])
    lengths = {}
    eligible = {}
    for split, rows in cleaned.items():
        states = [full_state(row) for row in rows]
        tokenized = tok(states, add_special_tokens=False, truncation=False,
                        return_attention_mask=False, return_token_type_ids=False,
                        verbose=False)["input_ids"]
        lengths[split] = [len(ids) for ids in tokenized]
        eligible[split] = []
        for row, state, ids in zip(rows, states, tokenized):
            reason = ("literal_mask_token" if tok.mask_token in state else
                      "full_context_exceeds_token_budget" if len(ids) > room else None)
            if reason:
                exclusions.append({"source_id": row["source_id"], "reason": reason,
                                   "full_state_tokens": len(ids)})
                continue
            sequence, row_markers = build_sequence(tok, state, internal, 512, 192, state_ids=ids)
            if sequence != prefix[:-1] + ids + [tok.sep_token_id] or row_markers != markers:
                raise AssertionError("Eligible state or rubric was truncated/altered")
            eligible[split].append(dict(row, state=state, full_state_tokens=len(ids),
                                        sequence_tokens=len(sequence)))
    groups = sorted({row["prompt_group_id"] for row in eligible["train"]})
    random.Random(SEED).shuffle(groups)
    n_train, n_val = int(0.8 * len(groups)), int(0.1 * len(groups))
    assignments = {group: name for name, subset in (
        ("train", groups[:n_train]), ("validation", groups[n_train:n_train+n_val]),
        ("calibration", groups[n_train+n_val:])) for group in subset}
    derived = []
    for original_split, rows in eligible.items():
        for row in rows:
            split = "test" if original_split == "validation" else assignments[row["prompt_group_id"]]
            target = row["helpfulness"]
            derived.append({
                "id": row["source_id"] + ":helpfulness", "source_id": row["source_id"],
                "source_split": original_split, "source_index": row["source_index"],
                "prompt_group_id": row["prompt_group_id"], "split": split,
                "state": row["state"], "question": QUESTION,
                "target_score": target, "target_probabilities": [float(i == target) for i in range(5)],
                "other_scores": {k: row[k] for k in ATTRIBUTES if k != "helpfulness"},
                "full_state_tokens": row["full_state_tokens"], "sequence_tokens": row["sequence_tokens"],
            })
    order = {name: i for i, name in enumerate(("train", "validation", "calibration", "test"))}
    derived.sort(key=lambda row: (order[row["split"]], row["source_id"]))
    split_groups = {name: {row["prompt_group_id"] for row in derived if row["split"] == name}
                    for name in order}
    if any(split_groups[a] & split_groups[b] for a in order for b in order if a < b):
        raise AssertionError("Prompt group leaks across split boundaries")
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in derived)
    DATA.parent.mkdir(parents=True, exist_ok=True)
    if DATA.exists() and DATA.read_text(encoding="utf-8") != text:
        raise ValueError("Frozen derived score data changed")
    DATA.write_text(text, encoding="utf-8", newline="\n")
    counts = {name: sum(row["split"] == name for row in derived) for name in order}
    def length_stats(values):
        return {"count": len(values), "mean": statistics.mean(values),
                "p50": float(np.quantile(values, 0.5)), "p95": float(np.quantile(values, 0.95)),
                "max": max(values)}
    manifest = {
        "dataset": "NVIDIA HelpSteer2 main helpfulness short-context score pilot",
        "source": "https://huggingface.co/datasets/nvidia/HelpSteer2",
        "source_revision": SOURCE_REVISION, "license": "CC BY 4.0",
        "source_sha256": {name: sha256_file(SOURCE / name)
                          for name in ("README.md", "train.jsonl.gz", "validation.jsonl.gz")},
        "source_model": MODEL_ID, "source_model_revision": MODEL_REVISION,
        "source_model_config_sha256": sha256_file(model_dir / "rl_agent_config.json"),
        "protocol_path": str(PROTOCOL.relative_to(ROOT)).replace("\\", "/"),
        "protocol_sha256": sha256_file(PROTOCOL),
        "data_path": str(DATA.relative_to(ROOT)).replace("\\", "/"),
        "data_sha256": sha256_file(DATA), "derived_data_sha256": sha256_file(DATA),
        "seed": SEED, "split_method": "80/10/remaining percent of sorted shuffled eligible normalized prompt groups; official validation is test",
        "count_by_split": counts, "split_counts": counts,
        "prompt_groups_by_split": {name: len(values) for name, values in split_groups.items()},
        "original_row_counts": {name: len(values) for name, values in source.items()},
        "cleaned_row_counts_before_length_filter": {name: len(values) for name, values in cleaned.items()},
        "eligible_row_counts_by_source": {name: len(values) for name, values in eligible.items()},
        "eligible_fraction_by_source": {name: len(eligible[name]) / len(values) for name, values in source.items()},
        "full_state_tokens_before_length_filter": {name: length_stats(values) for name, values in lengths.items()},
        "max_len": 512, "head_max_len": 192, "empty_state_sequence_tokens": len(prefix),
        "available_state_tokens": room, "question": QUESTION,
        "target_definition": "rounded human-consensus integer helpfulness; one-hot training target, not individual annotator distribution",
        "helpfulness_label_counts_by_split": {
            name: dict(sorted(Counter(str(row["target_score"]) for row in derived if row["split"] == name).items()))
            for name in order},
        "training_median_constant": statistics.median(row["target_score"] for row in derived if row["split"] == "train"),
        "training_mean_constant": statistics.mean(row["target_score"] for row in derived if row["split"] == "train"),
        "cross_official_split_prompt_overlap_groups": len(overlap_prompts),
        "exclusion_reason_counts": dict(Counter(row["reason"] for row in exclusions)),
        "exclusions": exclusions,
        "scope_limitation": "Only full prompt+response fitting512-token configuration; row-level filtering may retain only one response of a prompt pair; no preference-pair claims",
    }
    freeze_json(MANIFEST, manifest)
    print(json.dumps({"counts": counts, "groups": manifest["prompt_groups_by_split"],
                      "eligible_fractions": manifest["eligible_fraction_by_source"],
                      "exclusions": manifest["exclusion_reason_counts"],
                      "training_median": manifest["training_median_constant"],
                      "data_sha256": manifest["data_sha256"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
