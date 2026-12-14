"""Re-evaluate archived 50K checkpoints without modifying the delivered model."""
from pathlib import Path
import argparse

import torch

import benchmark_final_multitask_model as bench
import run_decision_data_scale as scale
import run_final_model_calibration as cal
import run_multitask_decisions as study
from run_multitask_replication import read_json as read
from laya_research.core import read_jsonl, write_jsonl

ROOT = study.ROOT
ART = ROOT / "artifacts/scale50_evaluation"
OUT = ROOT / "reports/scale50_evaluation"
PROTOCOL = ROOT / "docs/scale50_evaluation_protocol.md"
PLAN, SELECTION, TEMP = [OUT / f"{name}.json" for name in ("plan", "selection", "temperatures")]
SHA = study.sha256_file
freeze = cal.frozen_json
MODELS = ("delivered", "50k")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def candidates(by_id, manifest):
    models = {}
    for seed in (20261217, 20261218, 20261219):
        folder = ROOT / "reports/decision_data_scale_replication"
        rp = scale.RESULTS if seed == scale.SEED else folder / f"seed_{seed}_results.json"
        pp = scale.PLAN if seed == scale.SEED else folder / f"seed_{seed}_plan.json"
        plan, result = read(pp), read(rp)
        check(plan["seed"] == seed and result["plan_sha256"] == SHA(pp), "Wrong training identity")
        check(plan["corpus_sha256"] == manifest["corpus_sha256"], "Wrong scale corpus")
        train = plan["train_ids"]["50k"]
        check(len(train) == len(set(train)) == 50000 and all(by_id[i]["split"] == "train" for i in train),
              "Unexpected training rows")
        run = Path(result["artifact_dir"])
        if not run.is_dir():
            name = "decision_data_scale_original" if seed == scale.SEED else f"decision_data_scale_replication/seed_{seed}"
            run = ROOT / "delivery/laya-reproduction/artifacts" / name
        path = study.checkpoint_path("50k", run)
        model = study.model_hashes(path)
        check(model == result["checkpoint_hashes"]["50k"], f"Changed scale checkpoint {seed}")
        models[str(seed)] = dict(checkpoint=cal.path_label(path), checkpoint_hashes=model,
                                 result_path=cal.path_label(rp), result_sha256=SHA(rp))
    return models


def select():
    data, by_id, manifest = scale.read_inputs()
    original = read(cal.PLAN)
    old_data, previous, original_hash = study.read_corpus()
    plan = cal.make_plan(old_data, original_hash, candidates(by_id, manifest))
    roles = {}
    for row in data:
        check(roles.setdefault(row["group_id"], row["split"]) == row["split"], "V2 group crosses splits")
    for key in ("validation_ids", "calibration_ids", "evaluation_ids"):
        check(plan[key] == original[key], f"Different evaluation roles in {key}")
        for ids in plan[key].values():
            check(all(previous[i] == by_id[i] for i in ids), f"Frozen rows changed in {key}")
    plan.update(corpus_sha256=manifest["corpus_sha256"], protocol_sha256=SHA(PROTOCOL),
                original_calibration_plan_sha256=SHA(cal.PLAN), scale_plan_sha256=SHA(scale.PLAN))
    freeze(PLAN, plan)
    # The original routines use module paths for cache locations and identity hashes.
    old_paths = cal.ART, cal.PLAN, cal.SELECTION
    try:
        cal.ART, cal.PLAN, cal.SELECTION = ART, PLAN, SELECTION
        selected = cal.validate_models(plan, by_id)
        freeze(SELECTION, selected)
        print("Locked seed", selected["selected_seed"], selected["sum_of_ranks"], flush=True)
        freeze(TEMP, cal.calibrate(selected, plan, by_id))
    finally:
        cal.ART, cal.PLAN, cal.SELECTION = old_paths


def models():
    check(read(PLAN)["protocol_sha256"] == SHA(PROTOCOL), "Protocol changed")
    paths, temps = {}, {}
    for mode, sp, tp in [("delivered", cal.SELECTION, cal.TEMPERATURES), ("50k", SELECTION, TEMP)]:
        selected, params = read(sp), read(tp)
        path = ROOT / selected["selected_model"]["checkpoint"]
        check(params["selection_sha256"] == SHA(sp), "Selection changed")
        check(study.model_hashes(path) == params["checkpoint_sha256"] == selected["selected_model"]["checkpoint_hashes"],
              "Weights changed")
        paths[mode] = path
        temps[mode] = {d: x["relative_temperature"] for d, x in params["by_domain"].items()}
    return paths, temps


def timing():
    paths, temps = models()
    _, by_id, _ = scale.read_inputs()
    plan = read(cal.PLAN)
    perf = bench.benchmark_plan(plan, by_id)
    check(perf == read(bench.PLAN), "Original timing sample changed")
    orders = [MODELS, MODELS[::-1], MODELS]
    rows, warmup = [[by_id[i] for i in perf[key]] for key in ("sample_ids", "warmup_ids")]
    requests = bench.Requests(by_id, plan, cal.DOMAINS)
    bench.audit_requests(rows + warmup, requests)
    ident = {"original_plan": SHA(bench.PLAN), "temperatures": [SHA(cal.TEMPERATURES), SHA(TEMP)],
             "orders": [list(order) for order in orders]}
    freeze(OUT / "timing_plan.json", ident)
    runs, summary = [], {}
    records = {m: [] for m in MODELS}
    for i, order in enumerate(orders, 1):
        for mode in order:
            file = ART / f"timing_{mode}_{i}.jsonl"
            meta = file.with_suffix(".json")
            if not meta.exists():
                result, measured = bench.measure(mode, paths[mode], rows, warmup, requests, temps[mode], i)
                write_jsonl(file, measured)
                freeze(meta, dict(result, sha256=SHA(file), plan=SHA(OUT / "timing_plan.json")))
            result = read(meta)
            check(result["sha256"] == SHA(file) and result["plan"] == SHA(OUT / "timing_plan.json"), "Timing changed")
            measured = read_jsonl(file)
            check([r["id"] for r in measured] == perf["sample_ids"], "Sample order mismatch")
            records[mode].extend(measured)
            runs.append(result)
    for mode, group in records.items():
        summary[mode] = {"all": bench.timing_summary(group),
                         "by_domain": {d: bench.timing_summary([r for r in group if r["dataset"] == d]) for d in cal.DOMAINS},
                         "peak_gib": max(r["peak_allocated_gpu_bytes"] for r in runs if r["mode"] == mode) / 2**30}
    freeze(OUT / "timing.json", {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
                                 "rounds": runs, "summary": summary})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "timing", "both"))
    stage = parser.parse_args().stage
    if stage in ("select", "both"):
        select()
    if stage in ("timing", "both"):
        timing()
