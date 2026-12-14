"""Freeze a new prompt-group confirmation holdout for the ordinal-loss study."""

from __future__ import annotations

import json
import random
from pathlib import Path

from evaluate_helpsteer2 import (MANIFEST as ORIGINAL_MANIFEST, ROOT, model_identity,
                                 read_frozen, read_jsonl, sha256_file)

PROTOCOL = ROOT / "docs/helpsteer2_ordinal_protocol.md"
MANIFEST = ROOT / "reports/helpsteer2_ordinal_manifest.json"
CE_SUMMARY = ROOT / "reports/helpsteer2_sft_training.json"
SEED = 20261117
GROUPS_PER_ROLE = 323
FILES = {
    "confirmation": ROOT / "data/processed/helpsteer2_ordinal_confirmation.jsonl",
    "retained_calibration": ROOT / "data/processed/helpsteer2_ordinal_calibration_retained.jsonl",
}
SPLIT_SOURCE = {"train": "train", "validation": "validation", "challenge": "test",
                "confirmation": "calibration", "retained_calibration": "calibration"}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def relative(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


def freeze_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and read_jsonl(path) != rows:
        raise ValueError(f"Existing frozen study rows differ: {path}")
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def assign_roles(calibration: list[dict]) -> dict[str, list[dict]]:
    if len(calibration) != 1051 or any(row["split"] != "calibration" for row in calibration):
        raise ValueError("Expected the original 1051-row calibration pool")
    groups = sorted({row["prompt_group_id"] for row in calibration})
    if len(groups) != 2 * GROUPS_PER_ROLE:
        raise ValueError("Expected 646 original calibration prompt groups")
    random.Random(SEED).shuffle(groups)
    confirmation = set(groups[:GROUPS_PER_ROLE])
    result = {name: [] for name in FILES}
    for row in calibration:
        name = "confirmation" if row["prompt_group_id"] in confirmation else "retained_calibration"
        result[name].append({**row, "study_split": name})
    return result


def prior_prediction_audit(calibration_ids: set[str], frozen_files: list[dict] | None) -> dict:
    if frozen_files is None:
        # Capture the existing workspace prediction files once, before this study
        # can write confirmation predictions. Later reruns recheck this snapshot.
        paths = sorted((ROOT / "artifacts/helpsteer2").rglob("*.jsonl"))
    else:
        paths = [ROOT / entry["path"] for entry in frozen_files]
    entries = []
    for path in paths:
        rows = read_jsonl(path)
        overlap = calibration_ids & {row["id"] for row in rows}
        if overlap:
            raise ValueError(f"Original calibration cases already have recorded predictions: {path}")
        entries.append({"path": relative(path), "sha256": sha256_file(path), "rows": len(rows)})
    if frozen_files is not None and entries != frozen_files:
        raise ValueError("Legacy prediction snapshot changed")
    return {"files": entries, "calibration_prediction_overlap_count": 0,
            "scope": "recorded workspace prediction JSONLs captured before study freeze; does not prove absence from original pretraining"}


def prepare() -> dict:
    if not PROTOCOL.exists():
        raise FileNotFoundError("Write and freeze the ordinal experiment protocol first")
    original = read_json(ORIGINAL_MANIFEST)
    calibration, checked = read_frozen("calibration")
    if original != checked:
        raise ValueError("Original manifest changed while reading")
    previous = read_json(MANIFEST) if MANIFEST.exists() else None
    frozen_files = previous["prior_prediction_audit"]["files"] if previous else None
    audit = prior_prediction_audit({row["id"] for row in calibration}, frozen_files)
    roles = assign_roles(calibration)
    files = {}
    split_groups = {}
    split_ids = {}
    for name, rows in roles.items():
        freeze_jsonl(FILES[name], rows)
        split_groups[name] = sorted({row["prompt_group_id"] for row in rows})
        split_ids[name] = [row["source_id"] for row in rows]
        files[name] = {"path": relative(FILES[name]), "sha256": sha256_file(FILES[name]),
                       "count": len(rows), "prompt_groups": len(split_groups[name]),
                       "source_split": "calibration"}
    for name in ("train", "validation", "challenge"):
        source_split = SPLIT_SOURCE[name]
        rows, _ = read_frozen(source_split)
        files[name] = {"path": original["data_path"], "sha256": original["data_sha256"],
                       "count": len(rows), "prompt_groups": len({row["prompt_group_id"] for row in rows}),
                       "source_split": source_split}
    ce = read_json(CE_SUMMARY)
    _, base = model_identity("base")
    ce_path = ROOT / ce["checkpoint"]
    if ce["source_model"] != base or sha256_file(ce_path / "model.safetensors") != ce["selected_model_sha256"]:
        raise ValueError("Existing CE control is not the frozen original-model descendant")
    output = {
        "study": "HelpSteer2 same-budget ordinal RPS versus existing CE",
        "seed": SEED, "training_seed": 20261116,
        "original_manifest_path": relative(ORIGINAL_MANIFEST),
        "original_manifest_sha256": sha256_file(ORIGINAL_MANIFEST),
        "original_data_sha256": original["data_sha256"],
        "original_protocol_sha256": original["protocol_sha256"],
        "protocol_path": relative(PROTOCOL), "protocol_sha256": sha256_file(PROTOCOL),
        "split_source": SPLIT_SOURCE, "files": files,
        "split_groups": split_groups, "split_source_ids": split_ids,
        "anchors": {"ce_summary_path": relative(CE_SUMMARY),
                    "ce_summary_sha256": sha256_file(CE_SUMMARY),
                    "ce_model_sha256": ce["selected_model_sha256"],
                    "ce_config_sha256": sha256_file(ce_path / "rl_agent_config.json"),
                    "base_model_sha256": base["model_sha256"],
                    "base_config_sha256": base["config_sha256"]},
        "primary_endpoint": "confirmation expected-score MAE: RPS minus CE",
        "resampling": "5000 prompt-group paired bootstrap draws, retaining all responses and row-weighting MAE",
        "success_rule": "negative point difference and 95-percent bootstrap upper bound below zero; single-seed within-source evidence only",
        "confirmation_source": "original official train; new held-out prompt groups, not an external source",
        "challenge_status": "498-row original official-validation-source test already viewed; secondary source-shift challenge",
        "retained_calibration_prediction_allowed": False,
        "prior_prediction_audit": audit,
    }
    if previous is not None and output != previous:
        raise ValueError("Existing ordinal experiment manifest differs")
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8")
    return output


def read_study_split(name: str) -> tuple[list[dict], dict]:
    if name not in SPLIT_SOURCE:
        raise ValueError("Unknown ordinal study split")
    manifest = read_json(MANIFEST)
    if sha256_file(PROTOCOL) != manifest["protocol_sha256"] or \
            sha256_file(ORIGINAL_MANIFEST) != manifest["original_manifest_sha256"] or \
            sha256_file(CE_SUMMARY) != manifest["anchors"]["ce_summary_sha256"]:
        raise ValueError("Frozen study protocol, original manifest or CE anchor changed")
    source, original = read_frozen(SPLIT_SOURCE[name])
    if original["data_sha256"] != manifest["original_data_sha256"] or \
            original["protocol_sha256"] != manifest["original_protocol_sha256"]:
        raise ValueError("Original data or protocol changed")
    entry = manifest["files"][name]
    if sha256_file(ROOT / entry["path"]) != entry["sha256"]:
        raise ValueError("Study split file changed")
    if name in FILES:
        rows = read_jsonl(ROOT / entry["path"])
        by_id = {row["id"]: row for row in source}
        expected_groups = set(manifest["split_groups"][name])
        if any(row.get("study_split") != name or
               {key: value for key, value in row.items() if key != "study_split"} != by_id.get(row["id"])
               for row in rows):
            raise ValueError("Study rows differ from the original calibration cases")
        expected = [row["id"] for row in source if row["prompt_group_id"] in expected_groups]
        if [row["id"] for row in rows] != expected or \
                sorted({row["prompt_group_id"] for row in rows}) != sorted(expected_groups):
            raise ValueError("Study split drops or mixes responses within a prompt group")
    else:
        rows = source
    if len(rows) != entry["count"] or len({row["prompt_group_id"] for row in rows}) != entry["prompt_groups"]:
        raise ValueError("Study split row or group count changed")
    return rows, manifest


def main() -> None:
    manifest = prepare()
    print(json.dumps({"manifest": relative(MANIFEST),
                      "splits": {name: {key: entry[key] for key in ("count", "prompt_groups")}
                                 for name, entry in manifest["files"].items()},
                      "confirmation_source": manifest["confirmation_source"],
                      "prior_calibration_prediction_count": manifest["prior_prediction_audit"]["calibration_prediction_overlap_count"]},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
