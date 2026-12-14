"""Freeze comment-level neutral labels and thread-grouped GoEmotions splits."""

from __future__ import annotations

import csv
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from laya.common import build_sequence
from transformers import AutoTokenizer

from evaluate_helpsteer2 import model_identity, sha256_file
from laya_research.core import read_jsonl, write_json, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/source/goemotions"
PROTOCOL = ROOT / "docs/goemotions_noul_protocol.md"
MANIFEST = ROOT / "reports/goemotions_noul_manifest.json"
DATA = ROOT / "data/processed/goemotions_noul.jsonl"
AMBIGUOUS = ROOT / "data/processed/goemotions_noul_ambiguous.jsonl"
HARD_TEST = ROOT / "data/processed/goemotions_noul_human_hard_test.jsonl"
TASK = "goemotions_neutral"
INSTRUCTIONS = "Is the author's comment emotionally neutral, without expressing a discernible emotion?"
QUESTION = {"t": "noul", "ins": INSTRUCTIONS}
SFT_COUNT = 10_240
SOURCE_HASHES = {
    "goemotions_1.csv": "cac049036bad5d68d1081f72b65f2cc51e4df82af05e3e22cfa747051cac1af3",
    "goemotions_2.csv": "f699ecc5aa425c1720c1d02475f1e41815244b680bd75b282eb770d2c76cd84d",
    "goemotions_3.csv": "467f1e7191af00f2e76cc7f425885c2dc304bea8aff284b10e8c460d22f2e1af",
}


def relative(path):
    return path.relative_to(ROOT).as_posix()


def stable_key(namespace, value):
    return hashlib.sha256(f"{namespace}:20261207:{value}".encode("utf-8")).hexdigest()


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def thread_split(thread):
    point = int(stable_key("split", thread)[:16], 16) / 2**64
    if point < 0.65:
        return "train"
    if point < 0.71:
        return "validation"
    if point < 0.75:
        return "calibration"
    return "test"


def aggregate():
    comments = {}
    for name, expected in SOURCE_HASHES.items():
        path = SOURCE / name
        if sha256_file(path) != expected:
            raise ValueError(f"Unexpected source SHA-256: {name}")
        with path.open(encoding="utf-8", newline="") as stream:
            for raw in csv.DictReader(stream):
                source_id = raw["id"]
                state = raw["text"]
                thread = raw["link_id"]
                if not source_id or not thread or not normalized(state):
                    raise ValueError("Source comment lacks text or grouping identity")
                comment = comments.setdefault(source_id, {"state": state, "thread": thread, "votes": {}})
                if state != comment["state"] or thread != comment["thread"]:
                    raise ValueError(f"Inconsistent source identity: {source_id}")
                unclear = raw["example_very_unclear"]
                neutral = raw["neutral"]
                if unclear not in ("True", "False") or neutral not in ("0", "1"):
                    raise ValueError(f"Invalid source vote: {source_id}")
                rater = raw["rater_id"]
                if rater in comment["votes"]:
                    raise ValueError(f"Repeated rater: {source_id}")
                comment["votes"][rater] = None if unclear == "True" else int(neutral)
    return comments


def make_rows(comments, tokenizer, config):
    prefix, markers = build_sequence(tokenizer, "", QUESTION, config["max_len"],
                                     config["head_max_len"], state_ids=[])
    if len(markers) != 2:
        raise ValueError("Expected two native noul markers")
    room = config["max_len"] - len(prefix)
    duplicates = defaultdict(list)
    for comment_id, comment in sorted(comments.items()):
        votes = Counter(comment["votes"].values())
        gold = None
        if votes[0] + votes[1] >= 2 and votes[0] != votes[1]:
            gold = votes[1] > votes[0]
        duplicates[normalized(comment["state"])].append({
            "id": f"goemotions:{comment_id}", "source_id": f"goemotions:{comment_id}",
            "thread_id": comment["thread"], "state": comment["state"],
            "task": TASK, "type": "noul", "instructions": INSTRUCTIONS, "gold": gold,
            "split": thread_split(comment["thread"]),
            "category": "ambiguous" if gold is None else "difficult" if votes[0] and votes[1] else "normal",
            "human_votes": {"false": votes[0], "true": votes[1], "unclear": votes[None]},
        })

    kept = []
    dropped = Counter()
    for group in duplicates.values():
        labels = {row["gold"] for row in group if row["gold"] is not None}
        if len(labels) > 1:
            dropped["conflicting_duplicate"] += len(group)
            continue
        # Prefer a row with a strict majority when the alternatives have no gold.
        kept.append(next((row for row in group if row["gold"] is not None), group[0]))
        dropped["duplicate"] += len(group) - 1

    rows, ambiguous = [], []
    for start in range(0, len(kept), 512):
        batch = kept[start:start + 512]
        text = [row["state"] for row in batch]
        encoded = tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]
        for row, tokens in zip(batch, encoded, strict=True):
            if len(tokens) > room or tokenizer.mask_token in row["state"]:
                dropped["context_or_mask"] += 1
                continue
            row["state_tokens"] = len(tokens)
            (ambiguous if row["gold"] is None else rows).append(row)

    train = sorted((row for row in rows if row["split"] == "train"),
                   key=lambda row: stable_key("sft", row["id"]))
    if len(train) <= SFT_COUNT:
        raise ValueError("Cannot make independent initial and continuation training pools")
    sft_ids = {row["id"] for row in train[:SFT_COUNT]}
    for row in train:
        row["train_pool"] = "sft" if row["id"] in sft_ids else "continuation"
    return rows, ambiguous, dropped


def main():
    base, identity = model_identity("base")
    model = Path(base)
    config = json.loads((model / "rl_agent_config.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(model / "tokenizer", local_files_only=True)
    comments = aggregate()
    rows, ambiguous, dropped = make_rows(comments, tokenizer, config)
    groups = defaultdict(set)
    for row in rows + ambiguous:
        groups[row["thread_id"]].add(row["split"])
    if any(len(splits) != 1 for splits in groups.values()):
        raise ValueError("Cross-split comment thread")
    if len({normalized(row["state"]) for row in rows + ambiguous}) != len(rows) + len(ambiguous):
        raise ValueError("Duplicate comment after freeze")
    for path, entries in ((DATA, rows), (AMBIGUOUS, ambiguous)):
        if MANIFEST.exists():
            old = json.loads(MANIFEST.read_text(encoding="utf-8"))
            if sha256_file(path) != old["files"][relative(path)] or old["protocol_sha256"] != sha256_file(PROTOCOL):
                raise ValueError("Existing frozen experiment changed")
        else:
            write_jsonl(path, entries)
    manifest = {
        "dataset": "Google Research GoEmotions, full human annotations",
        "source_url": "https://github.com/google-research/google-research/tree/master/goemotions/data/full_dataset",
        "source_sha256": SOURCE_HASHES, "source_comments": len(comments),
        "source_ratings": sum(len(row["votes"]) for row in comments.values()),
        "protocol_sha256": sha256_file(PROTOCOL), "base_model": identity,
        "files": {relative(path): sha256_file(path) for path in (DATA, AMBIGUOUS)},
        "split_counts": dict(Counter(row["split"] for row in rows)),
        "slice_counts": dict(Counter(f'{row["split"]}/{row["category"]}' for row in rows)),
        "positive_counts": dict(Counter(row["split"] for row in rows if row["gold"])),
        "train_pool_counts": dict(Counter(row["train_pool"] for row in rows if row["split"] == "train")),
        "ambiguous_counts": dict(Counter(row["split"] for row in ambiguous)),
        "threads": len(groups), "dropped": dict(dropped),
    }
    if MANIFEST.exists():
        if manifest != old:
            raise ValueError("Recomputed data freeze differs from existing manifest")
    else:
        write_json(MANIFEST, manifest)
    hard_test = [row for row in rows if row["split"] == "test" and row["category"] == "difficult"]
    if HARD_TEST.exists():
        if read_jsonl(HARD_TEST) != hard_test:
            raise ValueError("Exported human-disagreement test slice differs from the freeze")
    else:
        write_jsonl(HARD_TEST, hard_test)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
