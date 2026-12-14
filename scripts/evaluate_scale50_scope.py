"""Replay the historical OOS panels with a separately locked gate for the 50K model."""
import argparse

import numpy as np
import torch

import run_cross_source_rejection as cross
import run_clinc_independent_blind as crowd
import run_final_scope_blind as scope
from run_scale50_evaluation import (
    ART, OUT, SHA, TEMP, MODELS, bench, cal, check, freeze, models, read, read_jsonl, scale, study,
)

POLICY = OUT / "scope_policy.json"


def panel(source, role):
    if source == "bank":
        plan = read(crowd.plan_path)
        for path in (crowd.inputs, crowd.gold):
            check(SHA(path) == plan["panel_sha256"][path.name], "Banking panel changed")
        rows = []
        for r, label in zip(read_jsonl(crowd.inputs), read_jsonl(crowd.gold), strict=True):
            check(r["id"] == label["id"], "Unpaired crowd label")
            rows.append({**r, **label})
        return rows, crowd.predictions, read(crowd.out / "results.json")["predictions_sha256"]
    rows = cross.cases(read(cross.PLAN), source, role)
    prior = (read(cross.POLICY)["development_prediction_sha256"] if role == "dev"
             else read(cross.OUT / "results.json")["prediction_sha256"])
    return rows, cross.file_for(source, role, "predictions"), prior[source]


def evaluate_panel(source, role, agent, requests, temperature):
    rows, archived, prior_hash = panel(source, role)
    check(SHA(archived) == prior_hash, "Original prediction file changed")
    reference = read_jsonl(archived)
    path = ART / "scope" / f"{source}_{role}.jsonl"
    meta = path.with_suffix(".json")
    identity = {"input": study.digest(rows), "temperature_file": SHA(TEMP), "reference": prior_hash}
    if not meta.exists():
        check(agent is not None, "Missing scope cache")
        observed = []
        with torch.inference_mode():
            for i, r in enumerate(rows, 1):
                result, _ = bench.predict(agent, requests, "clinc150", r["state"], r["id"], temperature)
                observed.append(dict(result, id=r["id"]))
                if i % 1000 == 0:
                    print(source, role, i, flush=True)
        scope.frozen_rows(path, observed)
        freeze(meta, {**identity, "sha256": SHA(path)})
    check(read(meta) == {**identity, "sha256": SHA(path)}, f"Cache mismatch at {path}")
    pred = read_jsonl(path)
    for r, ref, new in zip(rows, reference, pred, strict=True):
        check(ref["id"] == new["id"] == r["id"] and ref["options"] == new["options"],
              "Retrieval or example mismatch")
        p = np.asarray(new["probabilities"])
        check(len(p) == len(set(new["options"])) == 8 and min(p) >= 0 and abs(p.sum()-1) < 1e-10
              and p.max() == new["confidence"] and new["decision"] == new["options"][p.argmax()],
              "Invalid probabilities")
    print(source, role, len(rows), "verified", flush=True)
    return rows, {"delivered": reference, "50k": pred}, SHA(path)


def summarize(rows, pred, cut):
    records = [{**r, **p, "accepted": {"gate": p["confidence"] > cut}}
               for r, p in zip(rows, pred, strict=True)]
    return scope.stats(records, "gate")


def main(verify):
    paths, temps = models()
    agent, requests = None, None
    if not verify:
        _, by_id, _ = scale.read_inputs()
        requests = bench.Requests(by_id, read(cal.PLAN), ("clinc150",))
        for k, v in read(bench.CLINC_MANIFEST)["index_info"].items():
            check(requests.index_stats["clinc150"][k] == v, "Retrieval index changed")
        agent = study.load_agent(paths["50k"])
        agent.model.eval()
    args = (agent, requests, temps["50k"]["clinc150"])
    dev = {s: evaluate_panel(s, "dev", *args) for s in cross.SOURCES}
    policies = {}
    for mode in MODELS:
        cuts = {s: scope.threshold([p["confidence"] for r, p in zip(rows, pred[mode], strict=True)
                                    if r["gold"] == "oos"]) for s, (rows, pred, _) in dev.items()}
        threshold = max(c["strict_threshold"] for c in cuts.values())
        policies[mode] = {"threshold": threshold, "by_source": cuts,
                          "dev": {s: summarize(rows, pred[mode], threshold) for s, (rows, pred, _) in dev.items()}}
    check(policies["delivered"]["threshold"] == read(cross.POLICY)["threshold"], "Original gate differs")
    freeze(POLICY, {"comparison": ">", "policies": policies, "temperature_sha256": SHA(TEMP),
                    "development_sha256": {s: v[2] for s, v in dev.items()}})
    print("Frozen 50K threshold", policies["50k"]["threshold"], flush=True)
    results = {}
    for source in (*cross.SOURCES, "bank"):
        rows, pred, digest = evaluate_panel(source, "test", *args)
        observed = {m: summarize(rows, pred[m], policies[m]["threshold"]) for m in MODELS}
        expected = (read(crowd.out / "results.json")["metrics"] if source == "bank"
                    else read(cross.OUT / "results.json")["panels"][source])
        check(observed["delivered"] == expected, "Original metrics differ")
        accepted = {m: np.array([p["confidence"] > policies[m]["threshold"] for p in pred[m]]) for m in MODELS}
        mask = np.array([r["gold"] != "oos" for r in rows])
        diff = (accepted["50k"].astype(int) - accepted["delivered"])[mask]
        rng = np.random.default_rng(20261212)
        means = np.concatenate([rng.choice(diff, size=(100, len(diff))).mean(axis=1) for _ in range(20)])
        observed.update(id_coverage_delta=float(diff.mean()), paired_ci95=np.quantile(means, [.025, .975]).tolist(),
                        id_gained=int((diff == 1).sum()), id_lost=int((diff == -1).sum()), sha256=digest)
        print(source, observed["50k"], flush=True)
        results[source] = observed
    freeze(OUT / "scope.json", {"policy_sha256": SHA(POLICY), "panels": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    main(parser.parse_args().verify)
