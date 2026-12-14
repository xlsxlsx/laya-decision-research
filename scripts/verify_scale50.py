"""Offline verification for the 50K studies. Rebuild metrics from frozen rows, without GPU inference."""
import argparse
import numpy as np
from sklearn.metrics import f1_score, mean_absolute_error

import compare_scale50
import evaluate_scale50_order
import evaluate_scale50_scope
import evaluate_scale50_votes
from run_scale50_evaluation import (
    ART, MODELS, OUT, PLAN, PROTOCOL, SELECTION, SHA, TEMP, bench, cal, check, freeze, models,
    read, read_jsonl, scale, study,
)


def gate_diagnostics():
    """Independently count label and gate flips in semantic label space."""
    summary = read(OUT / "order.json")
    cuts = read(OUT / "scope_policy.json")["policies"]
    _, temps = models()
    _, by_id, _ = scale.read_inputs()
    rows = [by_id[i] for i in read(PLAN)["evaluation_ids"]["clinc150"]]
    diagnostics = {}
    for mode in MODELS:
        labels, gates = [], []
        for name in evaluate_scale50_order.ORDERS:
            if name == "original":
                p, _ = compare_scale50.main_predictions(mode, "clinc150", rows)
            else:
                p = read_jsonl(ART / "order" / mode / f"clinc150_{name}_predictions.jsonl")
            labels.append([r["prediction"] for r in p])
            logits = np.array([r["log_probabilities"] for r in p]) / temps[mode]["clinc150"]
            confidence = 1 / np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1)
            gates.append(confidence > cuts[mode]["threshold"])
        changed = np.any(np.array(labels) != labels[0], axis=0)
        crossed = np.any(np.array(gates) != gates[0], axis=0)
        saved = summary["results"][mode]["clinc150"]
        check(changed.sum() == saved["any_flips"] and crossed.sum() == saved["gate"]["any_change"],
              "Independent CLINC vote or threshold count mismatch")
        diagnostics[mode] = {"gate_only": int((crossed & ~changed).sum()),
                             "both": int((crossed & changed).sum()),
                             "label_only": int((~crossed & changed).sum()),
                             "neither": int((~crossed & ~changed).sum())}
    freeze(OUT / "order_diagnostics.json", {"order_sha256": SHA(OUT / "order.json"), "clinc150": diagnostics})


def selection_and_timing():
    models()
    plan, saved, temp = read(PLAN), read(SELECTION), read(TEMP)
    check(SHA(PLAN) == saved["plan_sha256"] and SHA(PROTOCOL) == plan["protocol_sha256"], "Changed plan")
    data, index, manifest = scale.read_inputs()
    check(manifest["corpus_sha256"] == plan["corpus_sha256"], "V2 hash mismatch")
    roles = {}
    for r in data:
        check(roles.setdefault(r["group_id"], r["split"]) == r["split"], "Group leakage")
    axes = {}
    for seed, model in plan["candidates"].items():
        values = {}
        for domain, ids in plan["validation_ids"].items():
            rows = [index[i] for i in ids]
            check(all(r["split"] == "validation" for r in rows), "Non-validation row")
            path = ART / "validation" / seed / f"{domain}_predictions.jsonl"
            pred, _ = compare_scale50.paired_file(path, saved["validation_predictions_sha256"][seed][domain], rows)
            check(read(path.with_suffix(".meta.json"))["identity"]["model"] == model["checkpoint_hashes"],
                  "Validation model mismatch")
            y = [r["gold"] for r in pred]
            yhat = [r["prediction"] for r in pred]
            if domain == "helpsteer2":
                values[domain] = mean_absolute_error(y, np.asarray([r["probabilities"] for r in pred]) @ np.arange(5))
            elif domain == "goemotions":
                values[domain] = f1_score(y, yhat, average="macro")
            else:
                values[domain] = np.mean(np.equal(y, yhat))
            np.testing.assert_allclose(values[domain], saved["validation_metrics"][seed][domain], atol=1e-10)
        axes[seed] = np.array([values["banking77"] + values["clinc150"], -values["helpsteer2"], values["goemotions"]])
    ranks = {s: 3 + sum(int(sum(v > axis)) for v in axes.values()) for s, axis in axes.items()}
    winner = min(ranks, key=lambda s: (ranks[s], int(s)))
    check(ranks == saved["sum_of_ranks"] and int(winner) == saved["selected_seed"]
          and saved["selected_model"] == plan["candidates"][winner], "Selection mismatch")
    for domain, ids in plan["calibration_ids"].items():
        rows = [index[i] for i in ids]
        path = ART / "calibration/selected" / f"{domain}_predictions.jsonl"
        pred, _ = compare_scale50.paired_file(path, temp["calibration_predictions_sha256"][domain], rows)
        check(read(path.with_suffix(".meta.json"))["identity"]["model"] == temp["checkpoint_sha256"],
              "Calibration model mismatch")
        fitted = cal.fit_temperature(rows, pred)
        np.testing.assert_allclose(fitted["relative_temperature"], temp["by_domain"][domain]["relative_temperature"],
                                   atol=1e-8)
    timing = read(OUT / "timing.json")
    expected = read(bench.PLAN)["sample_ids"]
    for mode in MODELS:
        all_rows = []
        for i in range(1, 4):
            path = ART / f"timing_{mode}_{i}.jsonl"
            block = next(b for b in timing["rounds"] if b["mode"] == mode and b["round"] == i)
            check(block["sha256"] == SHA(path), "Timing SHA mismatch")
            part = read_jsonl(path)
            check([r["id"] for r in part] == expected and len(part) == 512, "Timing requests changed")
            check(bench.timing_summary(part) == block["overall"], "Timing round mismatch")
            all_rows.extend(part)
        summary = timing["summary"][mode]
        check(bench.timing_summary(all_rows) == summary["all"], "Timing mismatch")
        for domain in cal.DOMAINS:
            check(bench.timing_summary([r for r in all_rows if r["dataset"] == domain]) == summary["by_domain"][domain],
                  "Domain timing mismatch")
    print(f"Reproduced validation, seed {winner}, calibration and all 3072 timings", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("core", "scope", "order", "votes", "all"), default="all", nargs="?")
    stage = parser.parse_args().stage
    if stage in ("core", "all"):
        selection_and_timing()
        compare_scale50.main("verify")
    if stage in ("scope", "all"):
        evaluate_scale50_scope.main(True)
    if stage in ("order", "all"):
        evaluate_scale50_order.run(True)
        gate_diagnostics()
    if stage in ("votes", "all"):
        evaluate_scale50_votes.run(True)
    print("Verified", stage, flush=True)
