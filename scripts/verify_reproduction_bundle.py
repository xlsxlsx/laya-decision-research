"""Check packaged evidence, with optional fresh CUDA inference in the relocated tree."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import statistics
import sys
from pathlib import Path

import laya
import laya_research
import numpy as np
import torch

import benchmark_final_multitask_model as bench
import evaluate_goemotions_ambiguity as ambiguity
import run_decision_data_scale as scale
import run_decision_data_scale_replication as scale_repeat
import run_final_model_calibration as calibration
import run_multitask_decisions as study
from laya_research.core import read_jsonl, write_json, write_jsonl

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def location(value, roots):
    value = str(value).replace("\\", "/")
    for prefix, destination in sorted(roots.items(), key=lambda pair: len(pair[0]), reverse=True):
        prefix = prefix.replace("\\", "/").rstrip("/")
        if value.casefold().startswith(prefix.casefold() + "/") or value.casefold() == prefix.casefold():
            value = (Path(destination) / value[len(prefix):].lstrip("/")).as_posix()
            break
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f"Reference leaves the extracted bundle: {value}")
    return path


def close(actual, expected, name, tolerance=1e-9):
    if not math.isclose(actual, expected, abs_tol=tolerance, rel_tol=0.0):
        raise ValueError(f"{name}: expected {expected}, observed {actual}")


def validate_manifest():
    files = read("bundle_manifest.json")["files"]
    for name, expected in files.items():
        path = location(name, {})
        if path.stat().st_size != expected["bytes"] or sha(path) != expected["sha256"]:
            raise ValueError(f"Packaged file changed: {name}")
    result = {"files": len(files), "bytes": sum(f["bytes"] for f in files.values()),
              "manifest_sha256": sha(ROOT / "bundle_manifest.json")}
    print(f"Manifest: {result['files']:,} files verified", flush=True)
    return result


def verify_environment():
    for module in (laya, laya_research, torch):
        if not Path(module.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
            raise ValueError(f"Module is outside the acceptance virtual environment: {module.__name__}")
    lock = (ROOT / "requirements-windows-py312.lock").read_text(encoding="utf-8").splitlines()
    for line in lock:
        name, version = line.split()[0].split("==")
        if importlib.metadata.version(name) != version:
            raise ValueError(f"Installed version differs from the offline lock: {name}")
    return {"python": platform.python_version(), "os": platform.platform(), "installed_locked_dependencies": len(lock),
            "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda,
            "offline_huggingface": os.environ.get("HF_HUB_OFFLINE") == "1"}


def read_saved(path, digest, rows=None):
    if sha(path) != digest:
        raise ValueError(f"Stored predictions changed: {path}")
    raw = read_jsonl(path)
    if rows is not None and [(p["id"], p["group_id"], p["gold"]) for p in raw] != [
        (r["id"], r["group_id"], r["gold"]) for r in rows
    ]:
        raise ValueError(f"Stored predictions do not match the frozen matrix: {path}")
    return raw


def prediction_path(run, arm, cell):
    return run / arm / f"{cell}_predictions.jsonl"


def primary(cell, bundle):
    return scale_repeat.endpoint(bundle, cell)


def check_multitask(rows, catalogs, roots):
    original = read("reports/multitask_decision_results.json")
    summary = read("reports/multitask_replication_summary.json")
    predictions, count = {}, 0
    for seed in summary["training_seeds"]:
        initial = seed == study.SEED
        run = study.RUN if initial else location(summary["replication_artifacts"], roots) / f"seed_{seed}"
        previous = original if initial else read(summary["seed_results"][str(seed)])
        for arm in ("base", *study.ARMS) if initial else study.ARMS:
            for cell, cases in rows.items():
                raw = read_saved(prediction_path(run, arm, cell), previous["predictions_sha256"][arm][cell], cases)
                metrics = {cell: study.cell_metrics(cell, raw, catalogs)}
                close(primary(cell, metrics), primary(cell, previous["metrics"][arm]), f"{seed}/{arm}/{cell}")
                close(primary(cell, metrics), summary["metrics"][arm][cell]["by_seed"][str(seed)], f"replication/{seed}/{arm}/{cell}")
                if cell == "goemotions":
                    endpoint = "goemotions_human_disagreement"
                    close(primary(endpoint, metrics), primary(endpoint, previous["metrics"][arm]), f"{seed}/{arm}/{endpoint}")
                count += len(raw)
                if initial and arm in ("base", "mixed"):
                    predictions[arm, cell] = raw
    print(f"Multitask evidence: {count:,} predictions recomputed", flush=True)
    return predictions, count


def check_scale(by_id, catalogs, roots):
    summary = read("reports/decision_data_scale_replication_summary.json")
    plan = read("reports/decision_data_scale_plan.json")
    eval_rows = {cell: [by_id[i] for i in ids] for cell, ids in plan["evaluation_ids"].items()}
    deltas, count = {}, 0
    for seed, result in summary["individual_results"].items():
        previous = read(result)
        seed_plan = plan if int(seed) == plan["seed"] else read(f"reports/decision_data_scale_replication/seed_{seed}_plan.json")
        for arm, unique in (("10k", 10_000), ("50k", 50_000)):
            order = seed_plan["train_ids"][arm]
            if (len(order) != 50_000 or len(set(order)) != unique or
                    previous["training"][arm]["optimizer_updates"] != 500 or
                    study.digest(order) != previous["training"][arm]["actual_order_sha256"]):
                raise ValueError(f"Scale training trace differs: {seed}/{arm}")
        run = location(previous["artifact_dir"], roots) / "evaluation"
        metrics = {}
        for arm in scale.ARMS:
            metrics[arm] = {}
            for cell, cases in eval_rows.items():
                raw = read_saved(prediction_path(run, arm, cell), previous["predictions_sha256"][arm][cell], cases)
                metrics[arm][cell] = scale.cell_metrics(cell, raw, catalogs)
                count += len(raw)
        for cell, values in summary["50k_minus_10k"].items():
            observed = primary(cell, metrics["50k"]) - primary(cell, metrics["10k"])
            close(observed, values["by_seed"][seed]["delta"], f"{seed}/{cell}")
            deltas.setdefault(cell, []).append(observed)
    for cell, values in deltas.items():
        close(statistics.mean(values), summary["50k_minus_10k"][cell]["mean"], cell)
        close(statistics.stdev(values), summary["50k_minus_10k"][cell]["sample_sd"], cell)
    print(f"Scale evidence: {count:,} predictions recomputed", flush=True)
    return count


def check_final(predictions, by_id, selected, temperatures):
    expected = read("reports/final_multitask_calibration.json")
    selection_path = calibration.SELECTION
    if temperatures["selection_sha256"] != sha(selection_path) or temperatures["checkpoint_sha256"] != selected["checkpoint_hashes"]:
        raise ValueError("Final temperatures are bound to a different model")
    final_plan = read("reports/final_multitask_model_plan.json")
    for domain, ids in final_plan["calibration_ids"].items():
        raw = read_saved(prediction_path(calibration.ART / "calibration", "selected", domain),
                         temperatures["calibration_predictions_sha256"][domain], [by_id[i] for i in ids])
        fitted = calibration.fit_temperature([by_id[i] for i in ids], raw)
        close(fitted["relative_temperature"], temperatures["by_domain"][domain]["relative_temperature"], domain, 2e-6)
    for cell, endpoints in expected["metrics"].items():
        difficult = cell == "goemotions_human_disagreement"
        domain = "goemotions" if difficult else study.CELLS[cell][0]
        rows = predictions["mixed", "goemotions" if difficult else cell]
        if difficult:
            rows = [row for row in rows if row["category"] == "difficult"]
        relative = temperatures["by_domain"][domain]["relative_temperature"]
        for name, temperature in (("before", 1.0), ("after", relative)):
            for key, value in calibration.reliability(rows, temperature).items():
                close(value, endpoints[name][key], f"{cell}/{name}/{key}")
    efficiency = read("reports/final_multitask_efficiency.json")
    for mode, digest in efficiency["timings_sha256"].items():
        times = read_saved(calibration.ART / f"efficiency_{mode}_timings.jsonl", digest)
        overall = bench.timing_summary(times)
        for key in ("p50", "p95"):
            close(overall["full_ms"][key], efficiency["aggregated"][mode]["overall"]["full_ms"][key], mode)
        close(overall["serial_requests_per_second"], efficiency["aggregated"][mode]["overall"]["serial_requests_per_second"], mode)
        peak = max(block["peak_allocated_gpu_bytes"] for block in efficiency["blocks"] if block["mode"] == mode)
        close(peak, efficiency["aggregated"][mode]["peak_allocated_gpu_bytes"], mode)
    print("Final model: independently refitted the four temperatures and checked archived timing", flush=True)


def check_difficult(rows, catalogs):
    previous = read("reports/hard_cross_source_results.json")
    predictions = previous["predictions_sha256"]
    count = 0
    for arm in ("ordinary", "hard_mix"):
        for cell, cases in rows.items():
            raw = read_saved(prediction_path(ROOT / "artifacts/final_hard_continuation/evaluation", arm, cell),
                             predictions[arm][cell], cases)
            observed = study.cell_metrics(cell, raw, catalogs)
            expected = previous["in_domain"]["metrics"][arm]
            close(primary(cell, {cell: observed}), primary(cell, expected), f"{arm}/{cell}")
            if cell == "goemotions":
                close(observed["human_disagreement"]["macro_f1"], expected[cell]["human_disagreement"]["macro_f1"], arm)
            count += len(raw)
    print(f"Matched continuation evidence: {count:,} predictions recomputed", flush=True)
    return count


def check_ambiguity(roots):
    ambiguous, labeled, slices, _ = ambiguity.read_cases()
    plan = read("reports/goemotions_ambiguity_plan.json")
    expected = read("reports/goemotions_ambiguity_results.json")
    if [row["id"] for row in ambiguous] != plan["ambiguous_ids"] or slices != plan["slices"]:
        raise ValueError("Ambiguity rows or vote slices changed")
    raw_by_model = {}
    for name, model in plan["models"].items():
        raw = read_saved(prediction_path(ambiguity.RUN, name, "goemotions_ambiguous"),
                         expected["predictions_sha256"][name], ambiguous)
        ref = read_saved(location(model["labeled_predictions"], roots), model["labeled_predictions_sha256"])
        if [p["id"] for p in ref] != [r["id"] for r in labeled]:
            raise ValueError(f"Wrong labeled prediction reference: {name}")
        raw_by_model[name] = raw
        temperatures = {"final": 1.0, "final_calibrated": plan["final_temperature"]} if name == "final" else {name: 1.0}
        for view, temperature in temperatures.items():
            measured, _ = ambiguity.measure([p["log_probabilities"] for p in raw],
                                            [p["log_probabilities"] for p in ref], slices, temperature)
            for cell, metrics in expected["metrics"][view].items():
                for key, value in metrics.items():
                    close(measured[cell][key], value, f"{view}/{cell}/{key}")
    print(f"Ambiguity evidence: {len(ambiguous) * len(raw_by_model):,} predictions recomputed", flush=True)
    return ambiguous, raw_by_model


def compare_fresh(fresh, cached):
    identity = lambda row: (row["id"], row["group_id"], row["gold"])
    if [identity(r) for r in fresh] != [identity(r) for r in cached]:
        raise ValueError("Fresh predictions are not ordered by the same frozen test rows")
    mismatches = sum(a["prediction"] != b["prediction"] for a, b in zip(fresh, cached, strict=True))
    error = np.abs(np.asarray([r["probabilities"] for r in fresh]) - np.asarray([r["probabilities"] for r in cached]))
    if mismatches / len(fresh) > 0.005 or error.mean() > 0.005:
        raise ValueError(f"Fresh GPU predictions drifted: {mismatches}/{len(fresh)} labels, mean absolute error={error.mean()}")
    return {"rows": len(fresh), "label_mismatches": mismatches, "mean_absolute_probability_error": float(error.mean()),
            "max_absolute_probability_error": float(error.max())}


def run_gpu(models, rows, ambiguous, cached, ambiguous_cached, by_id, temperatures, output):
    paths = {}
    for name, entry in models.items():
        path, expected = entry
        if study.model_hashes(path) != expected:
            raise ValueError(f"Incorrect GPU checkpoint: {name}")
        paths[name] = path
    saved = read("reports/final_multitask_efficiency_plan.json")
    requests = bench.Requests(by_id, read("reports/final_multitask_model_plan.json"), calibration.DOMAINS)
    speed_rows = [by_id[i] for i in saved["sample_ids"]]
    warmup = [by_id[i] for i in saved["warmup_ids"]]
    bench.audit_requests(speed_rows + warmup, requests)
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for mode, path in paths.items():
        agent = study.load_agent(path)
        items = study.encode(agent, [row for cell in rows.values() for row in cell] + ambiguous)
        scores = {}
        for cell, cases in rows.items():
            fresh = study.infer_cell(agent, cases, items)
            scores[cell] = compare_fresh(fresh, cached["mixed" if mode == "final" else "base", cell])
            write_jsonl(output / mode / f"{cell}_predictions.jsonl", fresh)
        fresh = study.infer_cell(agent, ambiguous, items)
        scores["ambiguity"] = compare_fresh(fresh, ambiguous_cached[mode])
        write_jsonl(output / mode / "ambiguity_predictions.jsonl", fresh)
        del agent
        study.cleanup_cuda()
        speed, timings = bench.measure(mode, path, speed_rows, warmup, requests, temperatures if mode == "final" else {}, 1)
        write_jsonl(output / mode / "fresh_timings.jsonl", timings)
        results[mode] = {"comparison": scores, "timing": speed}
        print(f"Fresh CUDA {mode}: {sum(s['rows'] for s in scores.values()):,} predictions", flush=True)
    return {"gpu": torch.cuda.get_device_name(), "candidate_order_matches": len(speed_rows) + len(warmup),
            "models": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--rejection-gpu", action="store_true", help="Replay the shared gate and independent banking requests on CUDA")
    parser.add_argument("--output", type=Path, default=Path("reproduction_acceptance.json"))
    args = parser.parse_args()
    environment = verify_environment()
    manifest = validate_manifest()
    locations = read("bundle_locations.json")
    roots = locations["historical_roots"]
    _, by_id, _ = study.read_corpus()
    v2, v2_ids, v2_manifest = scale.read_inputs()
    if len(by_id) != 100_000 or len(v2) != 100_000 or v2_manifest["hard_test_count"] != 10_401:
        raise ValueError("Incorrect frozen corpus size or hard-test quota")
    rows = {cell: [by_id[i] for i in ids] for cell, ids in read("reports/multitask_decision_plan.json")["evaluation_ids"].items()}
    catalogs = study.read_catalogs()
    cached, multitask_count = check_multitask(rows, catalogs, roots)
    scale_count = check_scale(v2_ids, catalogs, roots)
    difficult_count = check_difficult(rows, catalogs)
    selected = read("reports/final_multitask_model_selection.json")["selected_model"]
    temperatures = read("reports/final_multitask_temperatures.json")
    check_final(cached, by_id, selected, temperatures)
    ambiguous, ambiguous_cached = check_ambiguity(roots)
    from verify_followup_studies import check_budgets, check_exposure, check_scope, check_shared_gate, replay_gate_gpu
    from verify_report_claims import check_report
    followups = {}
    followups["scope_blind"] = check_scope(by_id, selected, temperatures)
    print("Blind scope policies refitted and both test panels verified", flush=True)
    followups["cross_source_rejection"], followups["clinc_independent_blind"] = check_shared_gate()
    print("Shared gate, historical deduplication and independent banking panel verified", flush=True)
    followups["target_exposure"] = check_exposure(by_id, locations)
    print("Three training traces and six paired endpoints verified for each seed", flush=True)
    followups["score_budget"] = check_budgets(locations, selected, temperatures)
    print("Score mappings refitted and budget stability tests verified", flush=True)
    report = check_report(v2, followups)
    result = {"environment": environment, "archive_manifest": manifest,
              "corpus": {"v1": len(by_id), "v2": len(v2), "v2_hard_test": v2_manifest["hard_test_count"]},
              "recomputed_predictions": {"multitask": multitask_count, "scale": scale_count,
                                         "matched_continuation": difficult_count,
                                         "ambiguity": len(ambiguous) * len(ambiguous_cached)},
              "temperature_refit_domains": list(temperatures["by_domain"]), "archived_timing_recomputed": True,
              "followups": followups, "report_claims": report}
    if args.rejection_gpu:
        result["fresh_rejection_gpu"] = {"gpu": torch.cuda.get_device_name(), **replay_gate_gpu()}
    if args.gpu:
        models = {"base": (ROOT / locations["base_checkpoint"], read("reports/multitask_decision_results.json")["checkpoint_hashes"]["base"]),
                  "final": (ROOT / selected["checkpoint"], selected["checkpoint_hashes"])}
        relative = {domain: info["relative_temperature"] for domain, info in temperatures["by_domain"].items()}
        result["fresh_gpu"] = run_gpu(models, rows, ambiguous, cached, ambiguous_cached, by_id, relative,
                                      args.output.resolve().parent / "fresh_predictions")
    write_json(args.output, result)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
