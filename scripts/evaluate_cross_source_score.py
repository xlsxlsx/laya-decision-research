"""Evaluate absolute scores, within-prompt order and pooled selection on frozen panels."""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

import train_cross_source_score as experiment
from evaluate_helpsteer2 import model_identity
from laya_research.core import read_jsonl
from run_final_model_calibration import frozen_json
from run_multitask_replication import read_json

study = experiment.study
ART, OUT = experiment.ART, experiment.OUT
NEW = ("helpsteer3", "feedbackqa")
TEST = ("helpsteer3_test", "feedbackqa_test", "helpsteer1", "helpsteer2")


def panels(plan):
    cells = {}
    for name, entry in plan["cells"].items():
        cells[name] = read_jsonl(ART / "panels" / (name+".jsonl"))
        if experiment.panel_digest(cells[name]) != entry["data_sha256"]:
            raise ValueError(f"Frozen source changed: {name}")
    for name in NEW:
        cal = cells[name+"_calibration"]
        test = cells[name+"_test"]
        if {r["group_id"] for r in cal} & {r["group_id"] for r in test}:
            raise ValueError(f"Test and calibration questions overlap in {name}")
    return cells


def fit_scale(x, y):
    centered = x - x.mean()
    variance = centered @ centered
    slope = max(0.,float(centered @ (y-y.mean()) / variance)) if variance > 1e-12 else 0.
    return {"slope":slope, "intercept":float(y.mean()-slope*x.mean()), "n":len(y)}


def metrics(rows, x):
    y = np.asarray([r["gold"] for r in rows], dtype=float)
    diff = x-y
    if not np.isfinite(x).all() or x.min() < -1e-10 or x.max() > 4+1e-10:
        raise ValueError("Invalid expected helpfulness score")
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        groups[r.get("ranking_context",r["group_id"])].append(i)
    accuracies = []
    pairs = 0
    for group in groups.values():
        ranks = [(1+np.sign((y[i]-y[j])*(x[i]-x[j])))/2 for i,j in combinations(group,2) if y[i]!=y[j]]
        if ranks:
            accuracies.append(np.mean(ranks))
            pairs += len(ranks)
    k = max(1,round(.30*len(y)))
    cut = np.partition(x,len(x)-k)[len(x)-k]
    above = x > cut
    tie_slots = k-int(above.sum())
    selected_mean = (y[above].sum()+tie_slots*y[x==cut].mean())/k
    grade = np.floor(y+.5).astype(int)
    return {"n":len(y),"groups":len({r["group_id"] for r in rows}),"mae":float(np.abs(diff).mean()),
            "rmse":float(np.sqrt(np.mean(diff**2))),"mean_bias":float(diff.mean()),
            "within_prompt_accuracy":float(np.mean(accuracies)) if accuracies else None,
            "rankable_groups":len(accuracies),"pairs":pairs,"selected_k":k,
            "selected_mean_human":float(selected_mean),"pool_mean_human":float(y.mean()),
            "per_grade":{str(v):{"n":int((grade==v).sum()),"bias":float(diff[grade==v].mean()) if (grade==v).any() else None}
                         for v in range(5)}}


def paired_mae(rows, ref, cand):
    y = np.asarray([r["gold"] for r in rows])
    _, groups = np.unique([r["group_id"] for r in rows],return_inverse=True)
    d = np.abs(cand-y)-np.abs(ref-y)
    per_group = np.bincount(groups,weights=d)
    counts = np.bincount(groups)
    rng = np.random.default_rng(20261210)
    idx = rng.integers(len(counts),size=(5000,len(counts)))
    means = per_group[idx].sum(axis=1)/counts[idx].sum(axis=1)
    return {"delta":float(d.mean()),"paired_95_ci":np.quantile(means,[.025,.975]).tolist(),
            "groups":len(counts),"n":len(rows)}


def evaluate_model(name, path, identity, cells, plan):
    identity = {**identity, "panels_file":study.sha256_file(experiment.PLAN)}
    run = ART / "predictions"
    model = None
    result, values = {"model":identity,"raw":{},"mapped":{},"calibration":{},"prediction_hashes":{}}, {}
    for cell in (*[domain+"_calibration" for domain in NEW], *TEST):
        rows = cells[cell]
        if path is None:
            x = np.full(len(rows),plan["constant"])
        else:
            meta = run / name / (cell+"_predictions.meta.json")
            items = None
            if not meta.exists():
                if model is None:
                    model = study.load_agent(path)
                items = study.encode(model,rows)
            predictions, sha = study.eval_cell(model,rows,items,name,cell,identity,run=run)
            x = np.asarray([p["expected_score"] for p in predictions])
            if not np.allclose(x,np.asarray([p["probabilities"] for p in predictions]) @ np.arange(5),atol=1e-10,rtol=0):
                raise ValueError("Probability expectation does not match the reported score")
            result["prediction_hashes"][cell] = sha
        if cell.endswith("_calibration"):
            domain = cell.removesuffix("_calibration")
            fit = fit_scale(x,np.asarray([r["gold"] for r in rows]))
            frozen_json(run / name / (domain+"_mapping.json"),
                        {**fit, **identity, "calibration_sha256":plan["cells"][cell]["data_sha256"]})
            result["calibration"][domain] = fit
        else:
            values[cell] = {"raw":x}
            result["raw"][cell] = metrics(rows,x)
            if cell.endswith("_test"):
                fit = result["calibration"][cell.removesuffix("_test")]
                mapped = np.clip(fit["intercept"]+fit["slope"]*x,0,4)
                values[cell]["mapped"] = mapped
                result["mapped"][cell] = metrics(rows,mapped)
                result["mapped"][cell]["mae_change_vs_raw"] = paired_mae(rows,x,mapped)
    del model
    study.cleanup_cuda()
    frozen_json(OUT/(name+"_results.json"),result)
    print(f"{name}: HS3 MAE {result['raw']['helpsteer3_test']['mae']:.5f}, "
          f"FeedbackQA MAE {result['raw']['feedbackqa_test']['mae']:.5f}",flush=True)
    return result,values


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    args_group=parser.add_mutually_exclusive_group()
    args_group.add_argument("--references-only",action="store_true")
    args_group.add_argument("--seed",type=int,choices=experiment.SEEDS)
    args=parser.parse_args()
    plan = read_json(experiment.PLAN)
    if plan["protocol_sha256"] != study.sha256_file(experiment.PROTOCOL):
        raise ValueError("Scoring protocol changed")
    cells = panels(plan)
    for name in ("base","sft","median"):
        if name=="median":
            path, identity = None, {"constant":plan["constant"]}
        else:
            path, identity = model_identity(name)
            if identity!=plan["base" if name=="base" else "parent"]:
                raise ValueError(f"Reference changed: {name}")
        evaluate_model(name,path,identity,cells,plan)
    if args.references_only:
        return
    for seed in experiment.SEEDS:
        if args.seed and seed!=args.seed:
            continue
        path = OUT/f"seed_{seed}_plan.json"
        frozen = read_json(path)
        run = ART/f"seed_{seed}"
        scored={}
        for arm in experiment.ARMS:
            record = study.check_completed(arm,frozen,run=run,plan_path=path)
            if not record:
                raise FileNotFoundError(f"Missing completed training for {seed}/{arm}")
            _,scored[arm] = evaluate_model(f"{seed}_{arm}",study.checkpoint_path(arm,run),
                                           {"training_plan_sha256":study.sha256_file(path),"hashes":record["checkpoint_hashes"]},
                                           cells,plan)
        pairs={cell:{mode:paired_mae(cells[cell],xs,scored["ce_mean"][cell][mode])
                     for mode,xs in scored["ce"][cell].items()} for cell in TEST}
        frozen_json(OUT/f"seed_{seed}_paired.json",pairs)
    paths=[OUT/f"seed_{s}_paired.json" for s in experiment.SEEDS]
    if all(path.exists() for path in paths):
        records=list(map(read_json,paths))
        primary=[r["helpsteer3_test"]["raw"] for r in records]
        summary={"protocol_sha256":study.sha256_file(experiment.PROTOCOL),"seeds":list(experiment.SEEDS),
                 "primary":primary,"mean_primary_delta":float(np.mean([p["delta"] for p in primary])),
                 "all_primary_upper_bounds_below_zero":all(p["paired_95_ci"][1]<0 for p in primary),
                 "per_source_mean_delta":{k:float(np.mean([r[k]["raw"]["delta"] for r in records])) for k in TEST}}
        frozen_json(OUT/"summary.json",summary)


if __name__=="__main__":
    main()
