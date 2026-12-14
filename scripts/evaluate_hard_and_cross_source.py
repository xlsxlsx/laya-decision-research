"""Evaluate the matched continuation and frozen external human benchmarks."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import prepare_hard_cross_source as external
import run_final_hard_continuation as hard
import run_final_model_calibration as final
import run_multitask_decisions as study
from laya_research.core import read_jsonl
from run_multitask_replication import read_json

REPORT = study.ROOT / "reports/hard_cross_source_results.json"
RUN = hard.ART / "evaluation"


def adjusted_score(rows, temperature):
    p, _ = final.probabilities([row["log_probabilities"] for row in rows], temperature)
    expected = p @ np.arange(5)
    return [dict(row, expected_score=float(value)) for row, value in zip(rows, expected, strict=True)]


def binary_slices(predictions, reference):
    decisions = {row["id"]: row for row in reference}
    return {"overall": predictions,
            "human_disagreement": [row for row in predictions if decisions[row["id"]]["category"] == "difficult"],
            "one_vote_margin": [row for row in predictions if decisions[row["id"]]["neutral_votes"] in (2, 3)]}


def parent_predictions(cell, rows, original):
    path = study.RUN / "mixed" / f"{cell}_predictions.jsonl"
    checksum = study.sha256_file(path)
    if checksum != original["predictions_sha256"]["mixed"][cell]:
        raise ValueError(f"Frozen starting-model predictions changed for {cell}")
    predictions = read_jsonl(path)
    for row, pred in zip(rows, predictions, strict=True):
        if (pred["id"], pred["group_id"], pred["gold"]) != (row["id"], row["group_id"], row["gold"]):
            raise ValueError(f"Initial test predictions are not paired for {cell}")
    return predictions, checksum


def evaluate_checkpoints(paths, cells, domains, plan, *, plan_path=hard.PLAN, run=RUN):
    items, predictions, hashes = None, {}, {}
    plan_sha = study.sha256_file(plan_path)
    external_sha = study.sha256_file(external.MANIFEST)
    for mode, path in paths.items():
        agent = study.load_agent(path)
        if items is None:
            items = study.encode(agent, [row for rows in cells.values() for row in rows])
        identity = {"continuation_plan_sha256": plan_sha, "external_manifest_sha256": external_sha,
                    "parent_sha256": plan["identity"]["parent_checkpoint_hashes"], "model": study.model_hashes(path)}
        predictions[mode], hashes[mode] = {}, {}
        for cell in domains[mode]:
            predictions[mode][cell], hashes[mode][cell] = study.eval_cell(agent, cells[cell], items, mode, cell, identity, run=run)
            print(f"Evaluated {mode}/{cell}: {len(predictions[mode][cell])}", flush=True)
        del agent
        study.cleanup_cuda()
    return predictions, hashes


def in_domain_results(predictions, in_domain):
    catalogs = study.read_catalogs()
    modes = ("final", *hard.ROLES)
    metrics = {mode: {cell: study.cell_metrics(cell, predictions[mode][cell], catalogs)
                      for cell in in_domain} for mode in modes}
    pairs = {}
    for cell, reference in in_domain.items():
        kind = reference[0]["type"]
        pairs[cell] = {"hard_mix_minus_ordinary": study.paired_interval(predictions["ordinary"][cell],
                                                                       predictions["hard_mix"][cell], kind),
                       "ordinary_minus_final": study.paired_interval(predictions["final"][cell], predictions["ordinary"][cell], kind),
                       "hard_mix_minus_final": study.paired_interval(predictions["final"][cell], predictions["hard_mix"][cell], kind)}
    difficult = {mode: [r for r in predictions[mode]["goemotions"] if r["category"] == "difficult"] for mode in modes}
    pairs["goemotions_human_disagreement"] = {
        "hard_mix_minus_ordinary": study.paired_interval(difficult["ordinary"], difficult["hard_mix"], "noul"),
        "ordinary_minus_final": study.paired_interval(difficult["final"], difficult["ordinary"], "noul"),
        "hard_mix_minus_final": study.paired_interval(difficult["final"], difficult["hard_mix"], "noul")}
    return {"metrics": metrics, "paired_comparisons": pairs}


def cross_results(predictions, outside, temperatures):
    score = {mode: by_cell["helpsteer1"] for mode, by_cell in predictions.items() if "helpsteer1" in by_cell}
    score_t = temperatures["by_domain"]["helpsteer2"]["relative_temperature"]
    score["final_calibrated"] = adjusted_score(score["final"], score_t)
    score_metrics = {mode: final.reliability(rows, score_t if mode == "final_calibrated" else 1.0)
                     for mode, rows in score.items()}
    score_pairs = {f"{b}_minus_{a}": study.paired_interval(score[a], score[b], "score")
                   for a, b in (("base", "final"), ("base", "score_specialist"), ("score_specialist", "final"),
                                ("final", "final_calibrated"), ("ordinary", "hard_mix"))}

    binary = {}
    for domain in external.EMOTION_DOMAINS:
        slices = {mode: binary_slices(by_cell[domain], outside[domain]) for mode, by_cell in predictions.items() if domain in by_cell}
        metrics = {mode: {name: study.binary_metrics(rows) for name, rows in cells.items()}
                   for mode, cells in slices.items()}
        pairs = {name: {f"{b}_minus_{a}": study.paired_interval(slices[a][name], slices[b][name], "noul")
                        for a, b in (("base", "final"), ("noul_specialist", "final"), ("ordinary", "hard_mix"),
                                     ("final", "hard_mix"))} for name in slices["final"]}
        go_t = temperatures["by_domain"]["goemotions"]["relative_temperature"]
        reliability = {name: {"before": final.reliability(rows, 1.0), "after": final.reliability(rows, go_t)}
                       for name, rows in slices["final"].items()}
        binary[domain] = {"metrics": metrics, "paired_comparisons": pairs, "final_calibration_transfer": reliability}
    return {"helpsteer1": {"metrics": score_metrics, "paired_comparisons": score_pairs}, **binary}


def main():
    plan = read_json(hard.PLAN)
    if any(study.check_completed(mode, plan, run=hard.ART, plan_path=hard.PLAN) is None for mode in hard.ROLES):
        raise RuntimeError("Both matched training arms need to be complete before evaluation")
    data, by_id, corpus_hash = study.read_corpus()
    if corpus_hash != plan["identity"]["corpus_sha256"]:
        raise ValueError("Mismatched original corpus")
    outside = external.prepare(data, corpus_hash)
    in_domain = {cell: [by_id[row_id] for row_id in ids] for cell, ids in plan["evaluation_ids"].items()}
    selection = read_json(final.SELECTION)
    temperatures = read_json(final.TEMPERATURES)
    if temperatures["selection_sha256"] != study.sha256_file(final.SELECTION):
        raise ValueError("Calibration is not bound to the frozen final model")
    base, _ = study.model_identity("base")
    paths = {"base": Path(base), "score_specialist": study.checkpoint_path("score"),
             "noul_specialist": study.checkpoint_path("noul"), "final": study.ROOT / selection["selected_model"]["checkpoint"],
             **{mode: study.checkpoint_path(mode, hard.ART) for mode in hard.ROLES}}
    original = read_json(study.RESULTS)
    for mode in ("base", "score_specialist", "noul_specialist", "final"):
        key = {"score_specialist": "score", "noul_specialist": "noul", "final": "mixed"}.get(mode, mode)
        if study.model_hashes(paths[mode]) != original["checkpoint_hashes"][key]:
            raise ValueError(f"Cross-source checkpoint changed for {mode}")
    domains = {"base": tuple(outside), "score_specialist": ("helpsteer1",), "noul_specialist": external.EMOTION_DOMAINS,
               "final": tuple(outside), **{mode: (*in_domain, *outside) for mode in hard.ROLES}}
    predictions, hashes = evaluate_checkpoints(paths, dict(in_domain, **outside), domains, plan)
    for cell, rows in in_domain.items():
        predictions["final"][cell], hashes["final"][cell] = parent_predictions(cell, rows, original)
    result = {"continuation_plan_sha256": study.sha256_file(hard.PLAN), "external_manifest_sha256": study.sha256_file(external.MANIFEST),
              "temperatures_sha256": study.sha256_file(final.TEMPERATURES),
              "predictions_sha256": hashes, "checkpoint_hashes": {mode: study.model_hashes(path) for mode, path in paths.items()},
              "in_domain": in_domain_results(predictions, in_domain), "cross_source": cross_results(predictions, outside, temperatures)}
    final.frozen_json(REPORT, result)
    print(f"Wrote {study.relative(REPORT)}", flush=True)


if __name__ == "__main__":
    main()
