"""Measure robustness to reordering the same eight retrieved intents."""
import argparse
from pathlib import Path
import random
import time

import numpy as np
from scipy.stats import binomtest

from compare_scale50 import main_predictions
from run_scale50_evaluation import (ART, OUT, PLAN, SHA, MODELS, TEMP, cal, check, freeze, models,
                                    read, scale, study)

DOMAINS = ("banking77", "clinc150")
ARMS = ("base", *MODELS)
RUN = ART / "order"
ORDERS = ("original", "reverse", *(f"shuffle_{i}" for i in range(1, 7)))
ORDER_PLAN = OUT / "order_plan.json"


def patterns(row_id):
    initial = tuple(range(8))
    seq = [initial, initial[::-1]]
    rng = random.Random(f"scale50-order-v1:{row_id}")
    while len(seq) < len(ORDERS):
        permutation = tuple(rng.sample(initial, 8))
        if permutation not in seq:
            seq.append(permutation)
    return seq


def reorder(rows, indexes):
    return [dict(r, options=[r["options"][j] for j in ix]) for r, ix in zip(rows, indexes, strict=True)]


def aligned(predictions, indexes, temperature):
    logp = [p["log_probabilities"] for p in predictions]
    prob, _ = cal.probabilities(logp, temperature)
    # Restore columns to original semantic label order. Preserve first-max tie breaking in input order.
    aligned_p = np.take_along_axis(prob, np.argsort(indexes, axis=1), axis=1)
    labels = indexes[np.arange(len(indexes)), prob.argmax(axis=1)]
    return aligned_p, labels


def score(matrices, labels, gold, gate):
    probabilities = np.stack(matrices)
    selected = np.stack(labels)
    correctness = selected == gold
    changed = selected != selected[0]
    maximum = probabilities.max(axis=2)
    confidence_move = abs(maximum - maximum[0])
    per_order = {}
    for i, order in enumerate(ORDERS):
        per_order[order] = dict(accuracy=float(correctness[i].mean()), flipped=int(changed[i].sum()),
                                flip_rate=float(changed[i].mean()),
                                mean_abs_confidence_change=float(confidence_move[i].mean()))
    flipped = changed.any(axis=0)
    # A correct option absent from retrieval is assigned position -1 and always counts as a miss.
    avg = probabilities.mean(axis=0)
    n_flip = int(flipped.sum())
    ci = binomtest(n_flip, len(gold)).proportion_ci(method="exact")
    results = dict(count=len(gold), by_order=per_order, any_flips=n_flip,
                   any_flip_rate=float(flipped.mean()), any_flip_ci95=[ci.low, ci.high],
                   consistent_rate=float((~flipped).mean()), correct_all_rate=float(correctness.all(axis=0).mean()),
                   originally_correct_lost=int((correctness[0] & flipped).sum()),
                   initially_wrong_recovered_once=int((~correctness[0] & correctness.any(axis=0)).sum()),
                   worst_accuracy=float(correctness.mean(axis=1).min()),
                   mean_accuracy=float(correctness.mean()), mean_ensemble_accuracy=float((avg.argmax(axis=1) == gold).mean()),
                   mean_abs_confidence_change=float(confidence_move[1:].mean()),
                   p95_max_abs_confidence_change=float(np.quantile(confidence_move.max(axis=0), .95)))
    if gate is not None:
        accept = maximum > gate
        switched = (accept != accept[0]).any(axis=0)
        results["gate"] = dict(threshold=gate, any_change=int(switched.sum()),
                               change_rate=float(switched.mean()), original_accepted=int(accept[0].sum()),
                               originally_accepted_lost=int((accept[0] & switched).sum()),
                               always_accept=int(accept.all(axis=0).sum()),
                               always_accept_and_consistent=int((accept.all(axis=0) & ~flipped).sum()))
    return results, flipped


def run(verify):
    paths, temps = models()
    base, identity = study.model_identity("base")
    check(identity == read(scale.PLAN)["base_model"], "Wrong base checkpoint")
    paths["base"] = Path(base)
    temps["base"] = {d: 1.0 for d in DOMAINS}
    scope_file = OUT / "scope_policy.json"
    check(read(OUT / "scope.json")["policy_sha256"] == SHA(scope_file), "Gate not locked")
    cuts = read(scope_file)["policies"]
    _, by_id, _ = scale.read_inputs()
    original = {d: [by_id[i] for i in read(PLAN)["evaluation_ids"][d]] for d in DOMAINS}
    permutations = {d: np.array([patterns(r["id"]) for r in rows]).transpose(1, 0, 2)
                    for d, rows in original.items()}
    weights = {m: study.model_hashes(p) for m, p in paths.items()}
    freeze(ORDER_PLAN, {"orders": list(ORDERS), "weights": weights, "temperatures": [SHA(cal.TEMPERATURES), SHA(TEMP)],
                        "thresholds": SHA(scope_file), "selection_plan": SHA(PLAN),
                        "inputs": {d: study.digest(rows) for d, rows in original.items()},
                        "permutations": {d: study.digest(ix.tolist()) for d, ix in permutations.items()}})
    results, flags, digests = {}, {}, {}
    for mode in ARMS:
        agent = None if verify else study.load_agent(paths[mode])
        results[mode], flags[mode], digests[mode] = {}, {}, {}
        for domain, rows in original.items():
            matrices, labels, hashes = [], [], {}
            gold = np.array([next((j for j, o in enumerate(r["options"]) if o["label"] == r["gold"]), -1)
                             for r in rows])
            for k, name in enumerate(ORDERS):
                ix = permutations[domain][k]
                modified = reorder(rows, ix)
                if k == 0:
                    pred, hashes[name] = main_predictions(mode, domain, rows)
                else:
                    tag = f"{domain}_{name}"
                    ident = {"model": weights[mode], "plan_sha256": SHA(ORDER_PLAN),
                             "options_sha256": study.digest([r["options"] for r in modified])}
                    timer_path = RUN / mode / f"{tag}_seconds.json"
                    started = time.perf_counter()
                    items = None if verify else study.encode(agent, modified)
                    pred, hashes[name] = study.eval_cell(agent, modified, items, mode, tag, ident, run=RUN)
                    if not verify and not timer_path.exists():
                        freeze(timer_path, {"seconds": time.perf_counter()-started, "prediction_sha256": hashes[name]})
                    check(read(timer_path)["prediction_sha256"] == hashes[name], "Timing identity mismatch")
                    del items
                matrix, winners = aligned(pred, ix, temps[mode][domain])
                for r, p, j in zip(modified, pred, winners, strict=True):
                    check(p["candidate_labels"] == [o["label"] for o in r["options"]], "Option order mismatch")
                    check(p["prediction"] == by_id[r["id"]]["options"][j]["label"], "Restored label mismatch")
                matrices.append(matrix)
                labels.append(winners)
                print(mode, domain, name, "accuracy", round(float((winners == gold).mean()), 5), flush=True)
            cut = cuts[mode]["threshold"] if mode in cuts and domain == "clinc150" else None
            results[mode][domain], flags[mode][domain] = score(matrices, labels, gold, cut)
            digests[mode][domain] = hashes
        del agent
        if not verify:
            study.cleanup_cuda()
    deltas = {}
    for d in DOMAINS:
        diff = flags["50k"][d].astype(int) - flags["delivered"][d]
        rng = np.random.default_rng(20261212)
        means = np.concatenate([rng.choice(diff, size=(100, len(diff))).mean(axis=1) for _ in range(20)])
        deltas[d] = {"any_flip_delta": float(diff.mean()), "paired_ci95": np.quantile(means, [.025, .975]).tolist()}
    freeze(OUT / "order.json", {"plan": SHA(ORDER_PLAN), "results": results, "paired": deltas,
                                "predictions_sha256": digests})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
