"""Audit and compare the frozen CLINC150 pilot, including a descriptive domain slice.

This script reads completed prediction files only and performs no model inference.
The non-banking/non-credit-cards slice is post-hoc descriptive; it is not a new
independent test or a checkpoint-selection criterion.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from evaluate_clinc150 import model_identity, score150
from prepare_clinc150 import MANIFEST, PROTOCOL, ROOT
from retrieve_banking77_candidates import sha256_file

OUTPUT = ROOT / "reports" / "clinc150_pilot_comparison.json"
MODES = ("base", "sft", "control", "hard")
PAIRS = (("control", "hard"), ("sft", "hard"), ("base", "sft"))
EXCLUDED_DOMAINS = ("banking", "credit_cards")
BOOTSTRAP_SEED = 20261115
BOOTSTRAP_REPLICATES = 2000
METRICS = (
    "count", "correct", "retrieval_hits", "retrieval_misses", "retrieval_recall_at_8",
    "end_to_end_accuracy", "conditional_accuracy_on_hits", "macro_f1_150_end_to_end",
    "ece_15_end_to_end", "brier_150_end_to_end", "nll_on_retrieval_hits",
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def checked_file(entry: dict) -> Path:
    path = ROOT / entry["path"]
    if sha256_file(path) != entry["sha256"]:
        raise ValueError(f"Frozen data SHA mismatch: {path}")
    return path


def check_ancestry(reports: dict[str, dict], manifest_sha: str) -> dict[str, dict]:
    summaries = {}
    for mode in MODES:
        _, verified_identity = model_identity(mode)
        if reports[mode]["model_identity"] != verified_identity:
            raise ValueError(f"Model identity differs from stored checkpoint: {mode}")
        if mode == "base":
            continue
        summary = read_json(ROOT / "reports" / f"clinc150_{mode}_training.json")
        if summary["data_manifest_sha256"] != manifest_sha:
            raise ValueError(f"Training used different CLINC150 data: {mode}")
        if summary["selected_model_sha256"] != verified_identity["model_sha256"]:
            raise ValueError(f"Training summary and evaluation disagree: {mode}")
        expected_parent = reports["base" if mode == "sft" else "sft"]["model_identity"]["model_sha256"]
        if summary["starting_checkpoint_sha256"] != expected_parent:
            raise ValueError(f"Unexpected starting checkpoint: {mode}")
        history = summary["history"]
        selected = min(history, key=lambda entry: entry["validation_brier_150"])
        if selected["epoch"] != summary["selected_epoch"]:
            raise ValueError(f"Checkpoint not selected by validation Brier: {mode}")
        summaries[mode] = summary
    for key in ("seed", "epochs", "micro_batch", "gradient_accumulation",
                "optimizer_updates_per_epoch", "lr_encoder", "lr_head", "optimizer",
                "weight_decay", "loss", "scheduler", "training_cases", "validation_cases"):
        if summaries["control"][key] != summaries["hard"][key]:
            raise ValueError(f"Continuation budgets are unmatched: {key}")
    return summaries


def paired_accuracy(a_rows: list[dict], b_rows: list[dict], seed: int) -> dict:
    if len(a_rows) != len(b_rows) or not a_rows:
        raise ValueError("Expected nonempty paired rows")
    outcomes = []
    for a, b in zip(a_rows, b_rows):
        for key in ("id", "source_id", "gold_intent", "candidate_intents", "retrieval_hit"):
            if a[key] != b[key]:
                raise ValueError(f"Unpaired {key} for {a['id']}")
        outcomes.append((a["prediction_intent"] == a["gold_intent"],
                         b["prediction_intent"] == b["gold_intent"]))
    counts = Counter(outcomes)
    deltas = np.asarray([int(b) - int(a) for a, b in outcomes], dtype=np.int8)
    rng = np.random.default_rng(seed)
    n = len(deltas)
    # Chunk resampling to keep memory use bounded even on larger future datasets.
    draws = []
    for start in range(0, BOOTSTRAP_REPLICATES, 128):
        count = min(128, BOOTSTRAP_REPLICATES - start)
        indices = rng.integers(0, n, size=(count, n))
        draws.extend(deltas[indices].mean(axis=1).tolist())
    low, high = np.quantile(np.asarray(draws), (0.025, 0.975))
    return {
        "count": n,
        "accuracy_gain": float(deltas.mean()),
        "accuracy_gain_bootstrap_95_percent": [float(low), float(high)],
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": seed,
        "paired_outcomes": {
            "both_correct": counts[(True, True)],
            "first_only_correct": counts[(True, False)],
            "second_only_correct": counts[(False, True)],
            "both_wrong": counts[(False, False)],
        },
    }


def main() -> None:
    manifest = read_json(MANIFEST)
    manifest_sha = sha256_file(MANIFEST)
    if sha256_file(PROTOCOL) != manifest["protocol_sha256"]:
        raise ValueError("Frozen protocol changed")
    categories_path = ROOT / manifest["categories_path"]
    if sha256_file(categories_path) != manifest["categories_sha256"]:
        raise ValueError("Frozen intent inventory changed")
    categories = json.loads(categories_path.read_text(encoding="utf-8"))
    if len(categories) != 150 or len(set(categories)) != 150:
        raise ValueError("Expected exactly 150 distinct intents")
    test_entry = manifest["files"]["retrieved8_test"]
    test = read_jsonl(checked_file(test_entry))
    cases = read_jsonl(checked_file(manifest["files"]["cases"]))
    test_cases = {row["id"]: row for row in cases if row["split"] == "test"}
    if len(test) != 4500 or len(test_cases) != len(test):
        raise ValueError("Expected all 4500 official test cases")
    reports = {mode: read_json(ROOT / "reports" / f"clinc150_{mode}_test.json")
               for mode in MODES}
    summaries = check_ancestry(reports, manifest_sha)
    rows_by_mode = {}
    input_identity = {}
    for mode, report in reports.items():
        if (report["model"] != mode or report["split"] != "test" or
                report["source_commit"] != manifest["source_commit"] or
                report["data_manifest_sha256"] != manifest_sha or
                report["candidate_data_sha256"] != test_entry["sha256"]):
            raise ValueError(f"Unmatched test report: {mode}")
        prediction_path = ROOT / report["predictions_path"]
        rows = read_jsonl(prediction_path)
        meta = read_json(prediction_path.with_suffix(".meta.json"))
        if meta != {"model": report["model_identity"], "candidate_sha256": test_entry["sha256"],
                    "manifest_sha256": manifest_sha, "split": "test"}:
            raise ValueError(f"Prediction metadata differs: {mode}")
        if len(rows) != len(test):
            raise ValueError(f"Incomplete predictions: {mode}")
        for saved, frozen in zip(rows, test):
            for key in ("id", "source_id", "state", "gold_intent", "candidate_intents", "retrieval_hit"):
                if saved[key] != frozen[key]:
                    raise ValueError(f"Prediction differs from frozen {key}: {mode}/{saved['id']}")
            probabilities = saved["probabilities"]
            if len(probabilities) != 8 or any(not math.isfinite(p) or p < 0 for p in probabilities):
                raise ValueError(f"Invalid probabilities: {mode}/{saved['id']}")
            if not math.isclose(sum(probabilities), 1.0, abs_tol=1e-5):
                raise ValueError(f"Unnormalized probabilities: {mode}/{saved['id']}")
            predicted = saved["candidate_intents"][max(range(8), key=probabilities.__getitem__)]
            if saved["prediction_intent"] != predicted:
                raise ValueError(f"Prediction does not match probabilities: {mode}/{saved['id']}")
        rescored = score150(rows, categories)
        for metric in METRICS:
            if not math.isclose(rescored[metric], report["metrics"][metric], abs_tol=1e-12):
                raise ValueError(f"Stored metric not reproducible: {mode}/{metric}")
        rows_by_mode[mode] = rows
        input_identity[mode] = {
            "model_identity": report["model_identity"],
            "predictions_path": report["predictions_path"],
            "predictions_sha256": sha256_file(prediction_path),
            "report_sha256": sha256_file(ROOT / "reports" / f"clinc150_{mode}_test.json"),
        }
    included_ids = []
    excluded_counts = Counter()
    for frozen in test:
        case = test_cases[frozen["id"]]
        if case["gold_intent"] != frozen["gold_intent"]:
            raise ValueError("Case domain metadata is not paired with gold")
        if case["domain"] in EXCLUDED_DOMAINS:
            excluded_counts[case["domain"]] += 1
        else:
            included_ids.append(frozen["id"])
    slice_ids = set(included_ids)
    slices = {
        "full_test": {"description": "Protocol primary official in-scope test", "ids": None},
        "non_banking_non_credit_cards": {
            "description": "Post-hoc descriptive slice excluding gold-intent domains banking and credit_cards",
            "ids": slice_ids,
        },
    }
    outputs = {}
    for slice_index, (name, specification) in enumerate(slices.items()):
        slice_rows = {mode: [row for row in rows if specification["ids"] is None or
                             row["id"] in specification["ids"]]
                      for mode, rows in rows_by_mode.items()}
        model_metrics = {}
        for mode, rows in slice_rows.items():
            rescored = score150(rows, categories)
            model_metrics[mode] = {metric: rescored[metric] for metric in METRICS}
            present_labels = {row["gold_intent"] for row in rows}
            confusion = Counter((row["gold_intent"], row["prediction_intent"]) for row in rows)
            f1_values = []
            for label in sorted(present_labels):
                tp = confusion[(label, label)]
                fp = sum(count for (gold, predicted), count in confusion.items()
                         if predicted == label and gold != label)
                fn = sum(count for (gold, predicted), count in confusion.items()
                         if gold == label and predicted != label)
                f1_values.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
            model_metrics[mode]["macro_f1_present_gold_intents"] = sum(f1_values) / len(f1_values)
            model_metrics[mode]["present_gold_intent_count"] = len(present_labels)
        outputs[name] = {
            "description": specification["description"],
            "count": len(slice_rows["base"]),
            "metric_inventory": "Macro F1 uses the full fixed 150-intent inventory, including absent intents in a slice",
            "models": model_metrics,
            "paired_comparisons": {},
        }
        for pair_index, (first, second) in enumerate(PAIRS):
            comparison = paired_accuracy(slice_rows[first], slice_rows[second],
                                         BOOTSTRAP_SEED + 10 * slice_index + pair_index)
            comparison.update(first_model=first, second_model=second)
            outputs[name]["paired_comparisons"][f"{second}_minus_{first}"] = comparison
    result = {
        "dataset": "CLINC150 full", "study": "single-seed independent-dataset method replication",
        "source_commit": manifest["source_commit"], "data_manifest_sha256": manifest_sha,
        "candidate_data_sha256": test_entry["sha256"],
        "model_inputs": input_identity,
        "training_seed": summaries["control"]["seed"],
        "slices": outputs,
        "descriptive_slice_protocol": {
            "status": "post-hoc descriptive; excluded domains chosen because they overlap the BANKING77 topic",
            "excluded_gold_domains": list(EXCLUDED_DOMAINS),
            "excluded_counts": dict(excluded_counts),
            "included_case_ids": included_ids,
            "case_metadata_sha256": manifest["files"]["cases"]["sha256"],
            "used_for_training_or_checkpoint_selection": False,
        },
        "limitations": [
            "Single paired seed; shared official test observations do not measure between-seed uncertainty.",
            "The domain slice is a subset of the same test, not an independent test dataset.",
            "API probabilities are rounded before normalization; NLL follows the existing probability-floor convention.",
        ],
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")
    print(json.dumps({name: {
        "count": entry["count"],
        "accuracies": {mode: metrics["end_to_end_accuracy"] for mode, metrics in entry["models"].items()},
        "hard_minus_control": entry["paired_comparisons"]["hard_minus_control"],
    } for name, entry in outputs.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
