"""Pair calibrated and native 50K predictions with the original delivered checkpoint."""
import argparse
import numpy as np

import evaluate_hard_and_cross_source as external_eval
import prepare_hard_cross_source as external
from run_scale50_evaluation import (
    ART, MODELS, OUT, PLAN, ROOT, SELECTION, SHA, TEMP, cal, check, freeze,
    models, read, read_jsonl, scale, study,
)


def main_predictions(mode, name, rows):
    if mode == "50k":
        selected = read(SELECTION)["selected_model"]
        path = ROOT / selected["result_path"]
        check(SHA(path) == selected["result_sha256"], "Scale result changed")
        result, key = read(path), "50k"
        folder = (ROOT / selected["checkpoint"]).parents[1] / "evaluation" / key
    else:
        result = read(study.RESULTS)
        key = "mixed" if mode == "delivered" else "base"
        folder = study.RUN / key
    return paired_file(folder / f"{name}_predictions.jsonl", result["predictions_sha256"][key][name], rows)


def paired_file(path, digest, rows):
    check(SHA(path) == digest, f"Frozen predictions changed at {path}")
    preds = read_jsonl(path)
    for r, p in zip(rows, preds, strict=True):
        check(all(p[k] == r[k] for k in ("id", "group_id", "gold")), "Example mismatch")
        if r["type"] == "choice":
            check([o["label"] for o in r["options"]] == p["candidate_labels"], "Candidate mismatch")
    return preds, digest


def classify(predictions, kind, name):
    if kind == "noul":
        return study.binary_metrics(predictions)
    if kind == "choice":
        return scale.cell_metrics(name, predictions, study.read_catalogs())
    return {}


def compare(name, kind, pair, temps):
    out, adjusted = {}, {}
    for m in MODELS:
        p, checksum = pair[m]
        temperature = temps[m]
        metrics = classify(p, kind, name)
        raw = cal.reliability(p, 1.)
        post = cal.reliability(p, temperature)
        check(raw["accuracy"] == post["accuracy"], "Scaling changed the class decision")
        if metrics:
            check(metrics["accuracy"] == raw["accuracy"], "Label and probability disagreement")
        out[m] = {"predictions_sha256": checksum, "labels": metrics, "temperature": temperature,
                  "native": raw, "calibrated": post}
        adjusted[m] = external_eval.adjusted_score(p, temperature) if kind == "score" else p
    out["paired"] = study.paired_interval(adjusted["delivered"], adjusted["50k"], kind)
    if kind == "score":
        out["native_paired"] = study.paired_interval(pair["delivered"][0], pair["50k"][0], kind)
    print(name, out["paired"]["delta"], out["paired"]["paired_95_ci"], flush=True)
    return out


def extra_predictions(cells, paths, verify):
    predictions = {n: {} for n in cells}
    for m in MODELS:
        pending = {n: rows for n, rows in cells.items() if (n in scale.EXTRA_CELLS) == (m == "delivered")}
        agent, items = None, None
        if not verify:
            agent = study.load_agent(paths[m])
            items = study.encode(agent, [r for rows in pending.values() for r in rows])
        for name, rows in cells.items():
            if name in pending:
                identity = {"selection": SHA(SELECTION), "checkpoint": study.model_hashes(paths[m]),
                            "input_sha256": study.digest(rows)}
                p = study.eval_cell(agent, rows, items, m, name, identity, run=ART / "external")
            elif name in scale.EXTRA_CELLS:
                p = main_predictions(m, name, rows)
            else:
                p = paired_file(external_eval.RUN / "final" / f"{name}_predictions.jsonl",
                                read(external_eval.REPORT)["predictions_sha256"]["final"][name], rows)
            predictions[name][m] = p
        del agent
        if not verify:
            study.cleanup_cuda()
    return predictions


def main(stage):
    paths, temps = models()
    _, by_id, manifest = scale.read_inputs()
    plan = read(PLAN)
    check(manifest["corpus_sha256"] == plan["corpus_sha256"], "Corpus changed")
    results = {}
    for name, ids in plan["evaluation_ids"].items():
        rows = [by_id[i] for i in ids]
        pair = {m: main_predictions(m, name, rows) for m in MODELS}
        temperature = {m: temps[m][rows[0]["dataset"]] for m in MODELS}
        results[name] = compare(name, rows[0]["type"], pair, temperature)
        if name == "goemotions":
            difficult = {m: ([p for p in pred if p["category"] == "difficult"], digest)
                         for m, (pred, digest) in pair.items()}
            results["goemotions_disagreement"] = compare("goemotions_disagreement", "noul", difficult, temperature)
    for mode in MODELS:
        results[f"{mode}_mean_routing_accuracy"] = float(np.mean(
            [results[d][mode]["labels"]["accuracy"] for d in ("banking77", "clinc150")]))
    freeze(OUT / "main.json", {"plan": SHA(PLAN), "temperatures": [SHA(cal.TEMPERATURES), SHA(TEMP)],
                              "results": results})
    if stage == "main":
        return
    original, _, corpus_hash = study.read_corpus()
    cells = external.prepare(original, corpus_hash)
    for name in scale.EXTRA_CELLS:
        cells[name] = [by_id[i] for i in read(scale.PLAN)["evaluation_ids"][name]]
    pairs = extra_predictions(cells, paths, stage == "verify")
    results = {}
    for name, rows in cells.items():
        kind = rows[0]["type"]
        domain = {"score": "helpsteer2", "noul": "goemotions"}.get(kind)
        temperature = {m: temps[m].get(domain, 1.) for m in MODELS}
        results[name] = compare(name, kind, pairs[name], temperature)
    freeze(OUT / "external.json", {"external_source": SHA(external.MANIFEST), "results": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("main", "all", "verify"))
    main(parser.parse_args().stage)
