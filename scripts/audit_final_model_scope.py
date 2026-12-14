"""Measure final-model confidence on frozen in-scope and out-of-scope CLINC150 requests."""

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import benchmark_final_multitask_model as bench
import run_final_model_calibration as calibration
import run_multitask_decisions as study
from laya_research.core import read_jsonl, write_json, write_jsonl
from run_multitask_replication import read_json

ROOT = study.ROOT
OOS_MANIFEST = ROOT / "reports/clinc150_calibration_oos/candidate_manifest.json"
PLAN = ROOT / "reports/final_model_scope_plan.json"
REPORT = ROOT / "reports/final_model_scope_results.json"
RUN = ROOT / "artifacts/final_model_scope"
DOMAIN = "clinc150"
HIGH_CONFIDENCE = 0.9


def request_predictions(agent, requests, rows, temperature):
    results = []
    with torch.inference_mode():
        for row in rows:
            prediction, _ = bench.predict(agent, requests, DOMAIN, row["state"], row["source_id"], temperature)
            results.append({"id": row["id"], "gold": row["gold"], **prediction})
    return results


def evaluate(agent, requests, rows, temperature, name, identity):
    path = RUN / "final" / f"{name}_predictions.jsonl"
    meta = path.with_suffix(".meta.json")
    if meta.exists():
        previous = read_json(meta)
        digest = study.sha256_file(path)
        if previous != {"identity": identity, "predictions_sha256": digest}:
            raise ValueError(f"Cached scope predictions changed: {name}")
        records = read_jsonl(path)
    else:
        records = request_predictions(agent, requests, rows, temperature)
        write_jsonl(path, records)
        digest = study.sha256_file(path)
        write_json(meta, {"identity": identity, "predictions_sha256": digest})
    if [(r["id"], r["gold"]) for r in records] != [(r["id"], r["gold"]) for r in rows]:
        raise ValueError(f"Scope prediction order or labels changed: {name}")
    return records, digest


def metrics(inside, outside):
    high_inside = [r for r in inside if r["confidence"] >= HIGH_CONFIDENCE]
    high_outside = sum(r["confidence"] >= HIGH_CONFIDENCE for r in outside)
    mistakes = sum(r["decision"] != r["gold"] for r in high_inside)
    confidence = [r["confidence"] for r in inside + outside]
    return {"in_scope": {"count": len(inside), "correct": sum(r["decision"] == r["gold"] for r in inside),
                         "high_confidence": len(high_inside), "high_confidence_errors": mistakes},
            "out_of_scope": {"count": len(outside), "supported_label_outputs": sum(r["decision"] in r["options"] for r in outside),
                             "high_confidence": high_outside, "median_confidence": float(np.median(confidence[len(inside):]))},
            "scope_auroc_using_top_confidence": float(roc_auc_score([True] * len(inside) + [False] * len(outside), confidence))}


def main():
    selection = read_json(calibration.SELECTION)["selected_model"]
    fit = read_json(calibration.TEMPERATURES)
    checkpoint = ROOT / selection["checkpoint"]
    identity = study.model_hashes(checkpoint)
    if (identity != selection["checkpoint_hashes"] or identity != fit["checkpoint_sha256"] or
            fit["selection_sha256"] != study.sha256_file(calibration.SELECTION)):
        raise ValueError("Final checkpoint and temperatures differ from the frozen selection")
    _, by_id, digest = study.read_corpus()
    fitted_plan = read_json(calibration.PLAN)
    if digest != fitted_plan["corpus_sha256"]:
        raise ValueError("In-scope corpus changed")
    inside = [by_id[i] for i in fitted_plan["evaluation_ids"][DOMAIN]]
    oos = read_json(OOS_MANIFEST)["files"]["oos_test"]
    outside_path = ROOT / oos["path"]
    if study.sha256_file(outside_path) != oos["sha256"]:
        raise ValueError("Out-of-scope candidates changed")
    outside = [dict(row, gold=row["gold_intent"]) for row in read_jsonl(outside_path)]
    if len(inside) != 4499 or len(outside) != oos["count"] or any(r["gold"] != "oos" for r in outside):
        raise ValueError("Incorrect test membership")
    temperature = fit["by_domain"][DOMAIN]["relative_temperature"]
    plan = {"checkpoint_hashes": identity, "calibration_plan_sha256": study.sha256_file(calibration.PLAN),
            "temperatures_sha256": study.sha256_file(calibration.TEMPERATURES), "oos_candidates": oos,
            "in_scope_ids_sha256": study.digest([r["id"] for r in inside]), "relative_temperature": temperature,
            "diagnostic_confidence": HIGH_CONFIDENCE, "selection_or_threshold_fit": False,
            "method": "Final calibrated --request pipeline, single requests. Fixed 0.9 descriptive comparison."}
    calibration.frozen_json(PLAN, plan)
    frozen_identity = {"plan_sha256": study.sha256_file(PLAN), "model": identity}
    requests = bench.Requests(by_id, fitted_plan, (DOMAIN,))
    bench.audit_requests(inside, requests)
    for row in outside:
        question, options = requests.prepare(DOMAIN, row["state"], row["source_id"])
        if question["crit"] != row["criteria"] or options != row["candidate_intents"]:
            raise ValueError(f"Out-of-scope candidate order changed: {row['id']}")
    agent = study.load_agent(checkpoint)
    agent.model.eval()
    predictions, files = {}, {}
    for name, cases in (("in_scope", inside), ("out_of_scope", outside)):
        predictions[name], files[name] = evaluate(agent, requests, cases, temperature, name, frozen_identity)
        print(f"{name}: {len(predictions[name])} requests", flush=True)
    result = {"plan_sha256": frozen_identity["plan_sha256"], "candidate_order_matches": len(inside) + len(outside),
              "prediction_sha256": files,
              "metrics": metrics(predictions["in_scope"], predictions["out_of_scope"])}
    calibration.frozen_json(REPORT, result)
    print(f"Wrote {study.relative(REPORT)}", flush=True)


if __name__ == "__main__":
    main()
