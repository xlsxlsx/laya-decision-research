"""Evaluate frozen no-majority GoEmotions votes with existing Laya checkpoints."""

from collections import Counter
from pathlib import Path

import numpy as np

import run_final_hard_continuation as hard
import run_final_model_calibration as final
import run_multitask_decisions as study
from laya_research.core import read_jsonl
from prepare_goemotions_noul import AMBIGUOUS, DATA, normalized
from run_multitask_replication import read_json

ROOT = study.ROOT
REPORTS = ROOT / "reports"
PROTOCOL = ROOT / "docs/goemotions_ambiguity_protocol.md"
PLAN = REPORTS / "goemotions_ambiguity_plan.json"
RESULTS = REPORTS / "goemotions_ambiguity_results.json"
RUN = ROOT / "artifacts/goemotions_ambiguity"
HIGH = 0.9
SEED = 20261220
RESAMPLES = 2000


def votes(row):
    counts = row["human_votes"]
    return counts["false"], counts["true"]


def read_cases():
    manifest = read_json(REPORTS / "goemotions_noul_manifest.json")
    sources = {study.relative(path): study.sha256_file(path) for path in (DATA, AMBIGUOUS)}
    if sources != manifest["files"]:
        raise ValueError("GoEmotions votes or original split changed")
    ambiguous = [r for r in read_jsonl(AMBIGUOUS) if r["split"] == "test"]
    for row in ambiguous:
        row["group_id"] = "goemotions:" + row["thread_id"]
        negative, positive = votes(row)
        if row["gold"] is not None or row["category"] != "ambiguous" or (negative != positive and negative + positive > 1):
            raise ValueError(f"Unexpected reference for ambiguous row {row['id']}")
    all_labeled = read_jsonl(DATA)
    ids = {r["id"] for r in ambiguous}
    threads = {r["thread_id"] for r in ambiguous}
    texts = {normalized(r["state"]) for r in ambiguous}
    if len(ambiguous) != manifest["ambiguous_counts"]["test"] or len(ids) != len(ambiguous):
        raise ValueError("Unexpected ambiguity set size or duplicate IDs")
    if any(r["id"] in ids or normalized(r["state"]) in texts or
           (r["split"] != "test" and r["thread_id"] in threads) for r in all_labeled):
        raise ValueError("Ambiguity set overlaps labeled rows or non-test threads")
    by_id = {r["id"]: r for r in all_labeled if r["split"] == "test"}
    labeled_ids = read_json(study.PLAN)["evaluation_ids"]["goemotions"]
    if set(labeled_ids) != set(by_id):
        raise ValueError("Original labeled test matrix changed")
    slices = {"tied": [], "single_valid_vote": [], "no_valid_votes": [], "unanimous": [],
              "unanimous_four_votes": [], "one_vote_margin": []}
    for i, row in enumerate(ambiguous):
        count = sum(votes(row))
        slices["tied" if count >= 2 else "single_valid_vote" if count else "no_valid_votes"].append(i)
    for i, row_id in enumerate(labeled_ids):
        negative, positive = votes(by_id[row_id])
        if min(negative, positive) == 0:
            slices["unanimous"].append(i)
            if negative + positive == 4:
                slices["unanimous_four_votes"].append(i)
        elif abs(negative - positive) == 1:
            slices["one_vote_margin"].append(i)
    return ambiguous, [by_id[i] for i in labeled_ids], slices, sources


def checkpoints():
    models = {}
    original = read_json(study.RESULTS)

    def add(name, path, evaluation, arm, previous):
        cache = evaluation / arm / "goemotions_predictions.jsonl"
        models[name] = {"path": path.as_posix(), "checkpoint_hashes": previous["checkpoint_hashes"][arm],
                        "labeled_predictions": cache.as_posix(),
                        "labeled_predictions_sha256": previous["predictions_sha256"][arm]["goemotions"]}

    selection = read_json(final.SELECTION)
    selected = selection["selected_model"]
    previous_path = ROOT / selected["result_path"]
    if study.sha256_file(previous_path) != selected["result_sha256"]:
        raise ValueError("Final model selection provenance changed")
    temperature = read_json(final.TEMPERATURES)
    if (temperature["selection_sha256"] != study.sha256_file(final.SELECTION) or
            temperature["checkpoint_sha256"] != selected["checkpoint_hashes"]):
        raise ValueError("Temperature was not fitted to the selected weights")
    base, _ = study.model_identity("base")
    add("base", Path(base), study.RUN, "base", original)
    add("noul_specialist", study.checkpoint_path("noul"), study.RUN, "noul", original)
    selected_path = ROOT / selected["checkpoint"]
    add("final", selected_path, selected_path.parent.parent, "mixed", read_json(previous_path))
    continuation = read_json(REPORTS / "hard_cross_source_results.json")
    for arm in hard.ROLES:
        add(arm, study.checkpoint_path(arm, hard.ART), hard.ART / "evaluation", arm, continuation)
    scale = read_json(REPORTS / "decision_data_scale_replication_summary.json")
    for seed, previous_file in scale["individual_results"].items():
        previous = read_json(ROOT / previous_file)
        run = Path(previous["artifact_dir"])
        for arm in ("10k", "50k"):
            add(f"scale_{seed}_{arm}", study.checkpoint_path(arm, run), run / "evaluation", arm, previous)
    return models, temperature["by_domain"]["goemotions"]["relative_temperature"]


def predict(name, spec, ambiguous, labeled, plan_sha):
    checkpoint = Path(spec["path"])
    identity = study.model_hashes(checkpoint)
    if identity != spec["checkpoint_hashes"]:
        raise ValueError(f"Frozen checkpoint changed: {name}")
    cache = Path(spec["labeled_predictions"])
    if study.sha256_file(cache) != spec["labeled_predictions_sha256"]:
        raise ValueError(f"Labeled predictions changed: {name}")
    cached = read_jsonl(cache)
    if [(r["id"], r["gold"], "goemotions:" + r["thread_id"]) for r in labeled] != [
        (r["id"], r["gold"], r["group_id"]) for r in cached
    ]:
        raise ValueError(f"Mismatched labeled predictions: {name}")
    meta = RUN / name / "goemotions_ambiguous_predictions.meta.json"
    agent = None if meta.exists() else study.load_agent(checkpoint)
    items = None if agent is None else study.encode(agent, ambiguous)
    rows, sha = study.eval_cell(agent, ambiguous, items, name, "goemotions_ambiguous",
                                {"plan_sha256": plan_sha, "model": identity}, run=RUN)
    del agent
    study.cleanup_cuda()
    print(f"{name}: verified {len(cached)} labeled and inferred or verified {len(rows)} no-majority rows", flush=True)
    return [r["log_probabilities"] for r in rows], [r["log_probabilities"] for r in cached], sha


def confidence(p):
    top = p.max(axis=1)
    high = int(np.count_nonzero(top >= HIGH))
    return {"count": len(p), "mean_confidence": float(top.mean()), "high_confidence_count": high,
            "high_confidence_rate": high / len(p), "neutral_prediction_rate": float((p.argmax(axis=1) == 1).mean())}


def measure(log_probs, reference_log_probs, slices, temperature):
    p, logp = final.probabilities(log_probs, temperature)
    reference, _ = final.probabilities(reference_log_probs, temperature)
    metrics = {"all_no_majority": confidence(p)}
    for name, indices in slices.items():
        source = reference if name in ("unanimous", "unanimous_four_votes", "one_vote_margin") else p
        metrics[name] = confidence(source[indices])
    tied = slices["tied"]
    per_case = -logp[tied].mean(axis=1)
    metrics["tied"].update(vote_cross_entropy=float(per_case.mean()),
                           neutral_vote_share_squared_error=float(np.square(p[tied, 1] - 0.5).mean()))
    return metrics, per_case


def paired_interval(delta, groups):
    _, index = np.unique(groups, return_inverse=True)
    total = np.bincount(index, weights=delta)
    count = np.bincount(index)
    sample = np.random.default_rng(SEED).integers(len(count), size=(RESAMPLES, len(count)))
    values = total[sample].sum(axis=1) / count[sample].sum(axis=1)
    return {"delta": float(delta.mean()), "ci_95": np.percentile(values, (2.5, 97.5)).tolist(),
            "count": len(delta), "groups": len(count)}


def main():
    ambiguous, labeled, slices, sources = read_cases()
    models, temperature = checkpoints()
    plan = {"protocol_sha256": study.sha256_file(PROTOCOL), "source_sha256": sources, "models": models,
            "temperatures_sha256": study.sha256_file(final.TEMPERATURES), "final_temperature": temperature,
            "high_confidence_threshold": HIGH, "bootstrap_seed": SEED, "bootstrap_resamples": RESAMPLES,
            "ambiguous_ids": [r["id"] for r in ambiguous], "labeled_ids_sha256": study.digest([r["id"] for r in labeled]),
            "slices": slices}
    final.frozen_json(PLAN, plan)
    plan_sha = study.sha256_file(PLAN)
    metrics, losses, hashes = {}, {}, {}
    for name, spec in models.items():
        logp, reference, hashes[name] = predict(name, spec, ambiguous, labeled, plan_sha)
        metrics[name], losses[name] = measure(logp, reference, slices, 1.0)
        if name == "final":
            metrics["final_calibrated"], losses["final_calibrated"] = measure(logp, reference, slices, temperature)
    groups = [ambiguous[i]["group_id"] for i in slices["tied"]]
    pairs = [("base", "final"), ("base", "noul_specialist"), ("final", "final_calibrated"), ("ordinary", "hard_mix")]
    pairs.extend((name, name.replace("_10k", "_50k")) for name in models if name.endswith("_10k"))
    comparisons = {f"{b}_minus_{a}": paired_interval(losses[b] - losses[a], groups) for a, b in pairs}
    distributions = Counter(":".join(str(x) for x in (*votes(row), row["human_votes"]["unclear"])) for row in ambiguous)
    final.frozen_json(RESULTS, {"plan_sha256": plan_sha, "vote_counts_false_true_unclear": dict(distributions),
                               "metrics": metrics, "uniform_vote_cross_entropy": float(np.log(2.0)),
                               "paired_tied_vote_cross_entropy": comparisons, "predictions_sha256": hashes})
    print(f"Wrote {study.relative(RESULTS)}", flush=True)


if __name__ == "__main__":
    main()
