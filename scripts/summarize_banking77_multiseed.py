"""Audit four paired seeds and summarize BANKING77 hard-candidate replication."""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

from prepare_banking77_multiseed import SEEDS
from train_banking77_continuation import ROOT, sha256_file

REPORT_DIR = ROOT / "reports" / "banking77_multiseed"
OUTPUT = REPORT_DIR / "summary.json"
METRICS = ("end_to_end_accuracy", "conditional_accuracy_on_hits",
           "macro_f1_77_end_to_end", "ece_15_end_to_end", "brier_77_end_to_end")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def summarize(values: list[float]) -> dict:
    return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values),
            "min": min(values), "max": max(values), "values": values}


def main() -> None:
    results = []
    parent_shas = []
    for seed in SEEDS:
        data_manifest = read_json(REPORT_DIR / f"seed_{seed}_data.json")
        training = {arm: read_json(REPORT_DIR / f"seed_{seed}_{arm}_training.json")
                    for arm in ("control", "hard")}
        if data_manifest["seed"] != seed or training["control"]["seed"] != seed or \
                training["hard"]["seed"] != seed:
            raise ValueError("Seed mismatch")
        if training["control"]["starting_checkpoint_sha256"] != \
                training["hard"]["starting_checkpoint_sha256"]:
            raise ValueError("Arms started from different weights")
        parent_shas.append(training["control"]["starting_checkpoint_sha256"])
        for arm in ("control", "hard"):
            entry = training[arm]
            if (entry["training_data_manifest_sha256"] !=
                    sha256_file(REPORT_DIR / f"seed_{seed}_data.json") or
                    entry["training_data_sha256"] != data_manifest[arm]["sha256"] or
                    not entry["multiseed_position_aligned"] or
                    entry["training_cases"] != 6993 or
                    entry["optimizer_updates"] != 219):
                raise ValueError(f"Training contract mismatch for {seed}/{arm}")
            if sha256_file(ROOT / entry["checkpoint"] / "model.safetensors") != \
                    entry["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint changed for {seed}/{arm}")
        for key in ("epochs", "micro_batch", "gradient_accumulation",
                    "lr_encoder", "lr_head", "weight_decay", "scheduler", "loss"):
            if training["control"][key] != training["hard"][key]:
                raise ValueError(f"Unmatched training setting: {key}")
        splits = {}
        for split in ("validation", "test"):
            reports = {arm: read_json(REPORT_DIR / f"seed_{seed}_{arm}_{split}.json")
                       for arm in ("control", "hard")}
            a, b = reports["control"], reports["hard"]
            if a["candidate_data_sha256"] != b["candidate_data_sha256"] or \
                    a["retriever_selection_sha256"] != b["retriever_selection_sha256"]:
                raise ValueError(f"Unpaired candidates for {seed}/{split}")
            rows = {arm: read_jsonl(ROOT / reports[arm]["predictions_path"])
                    for arm in ("control", "hard")}
            if len(rows["control"]) != (1997 if split == "validation" else 3080) or \
                    len(rows["control"]) != len(rows["hard"]):
                raise ValueError(f"Wrong row count for {seed}/{split}")
            outcomes = []
            for old, new in zip(rows["control"], rows["hard"]):
                for key in ("id", "gold_intent", "candidate_intents", "retrieval_hit"):
                    if old[key] != new[key]:
                        raise ValueError(f"Unpaired {key} for {seed}/{split}")
                outcomes.append((old["prediction_intent"] == old["gold_intent"],
                                 new["prediction_intent"] == new["gold_intent"]))
            counts = Counter(outcomes)
            splits[split] = {
                "candidate_data_sha256": a["candidate_data_sha256"],
                "predictions": {arm: reports[arm]["predictions_path"]
                                for arm in ("control", "hard")},
                "control": {metric: a["metrics"][metric] for metric in METRICS},
                "hard": {metric: b["metrics"][metric] for metric in METRICS},
                "paired_accuracy_gain": (counts[(False, True)] - counts[(True, False)]) /
                                        len(outcomes),
                "paired_outcomes": {
                    "both_correct": counts[(True, True)],
                    "control_only_correct": counts[(True, False)],
                    "hard_only_correct": counts[(False, True)],
                    "both_wrong": counts[(False, False)],
                },
            }
        results.append({"seed": seed,
                        "data": {arm: data_manifest[arm] for arm in ("control", "hard")},
                        "training": {
            arm: {"checkpoint_sha256": training[arm]["checkpoint_sha256"],
                  "elapsed_minutes": training[arm]["elapsed_minutes"],
                  "mean_train_ce": training[arm]["mean_train_ce"]}
            for arm in ("control", "hard")}, **splits})
    for split in ("validation", "test"):
        if len({run[split]["candidate_data_sha256"] for run in results}) != 1:
            raise ValueError(f"Different frozen {split} candidates across seeds")
    if len(set(parent_shas)) != 1:
        raise ValueError("Seeds started from different weights")
    aggregate = {}
    for split in ("validation", "test"):
        aggregate[split] = {
            "control_accuracy": summarize([run[split]["control"]["end_to_end_accuracy"]
                                            for run in results]),
            "hard_accuracy": summarize([run[split]["hard"]["end_to_end_accuracy"]
                                         for run in results]),
            "paired_accuracy_gain": summarize([run[split]["paired_accuracy_gain"]
                                               for run in results]),
            "control_ece": summarize([run[split]["control"]["ece_15_end_to_end"]
                                      for run in results]),
            "hard_ece": summarize([run[split]["hard"]["ece_15_end_to_end"]
                                   for run in results]),
        }
    result = {
        "dataset": "BANKING77", "study": "four additional position-aligned matched seeds",
        "seeds": list(SEEDS), "seed_count": len(SEEDS),
        "single_seed_pilot_excluded": 20261010,
        "starting_checkpoint_sha256": parent_shas[0],
        "runs": results, "aggregate": aggregate,
        "interpretation": "Descriptive across-seed mean and sample SD; repeated use of official test limits independent confirmation.",
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps({split: {name: aggregate[split][name]
                              for name in ("control_accuracy", "hard_accuracy", "paired_accuracy_gain")}
                      for split in ("validation", "test")}, indent=2))


if __name__ == "__main__":
    main()
