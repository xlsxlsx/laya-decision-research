"""Benchmark and run the frozen calibrated Laya decision pipeline locally."""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import sklearn
import torch
from laya.common import collate_items, temp_bucket
from scipy.sparse import csr_matrix, vstack
from sklearn.preprocessing import normalize

import run_final_model_calibration as calibration
import run_multitask_decisions as study
from benchmark_clinc150_pipeline import build_index, latency_metrics
from laya_research.core import write_json, write_jsonl
from prepare_clinc150 import MANIFEST as CLINC_MANIFEST
from retrieve_banking77_candidates import ORDER_SEED, load_data as load_banking, vectorizer_for
from run_multitask_replication import read_json

PLAN = study.ROOT / "reports/final_multitask_efficiency_plan.json"
RESULTS = study.ROOT / "reports/final_multitask_efficiency.json"
PER_DOMAIN = 128
WARMUP_PER_DOMAIN = 8
CELLS = ("banking77", "clinc150", "helpsteer2_challenge", "goemotions")
ORDERS = (("base", "final"), ("final", "base"), ("base", "final"))
RETRIEVAL_ORDER = {"banking77": ORDER_SEED, "clinc150": "clinc150-retrieved8-v1"}


def banking_index():
    train, _, _, categories, _ = load_banking()
    manifest = read_json(study.ROOT / "reports/banking77_retriever_selection.json")
    if manifest["selected"] != {"analyzer": "char", "method": "centroid"} or len(train) != manifest["training_cases"]:
        raise ValueError("Unexpected frozen BANKING77 retriever")
    path = study.ROOT / "data/processed/banking77_candidate8.jsonl"
    if study.sha256_file(path) != manifest["source_data_sha256"]:
        raise ValueError("BANKING77 frozen retriever input changed")
    locations = {name: [i for i, row in enumerate(train) if row["gold_intent"] == name] for name in categories}
    started = time.perf_counter()
    vectorizer = vectorizer_for("char")
    matrix = vectorizer.fit_transform(row["state"] for row in train)
    centers = normalize(vstack([csr_matrix(matrix[locations[name]].mean(axis=0)) for name in categories],
                                format="csr"), norm="l2")
    return vectorizer, centers, {"fit_wall_seconds": time.perf_counter() - started,
                                 "training_cases": len(train), "vocabulary_size": len(vectorizer.vocabulary_)}


class Requests:
    def __init__(self, by_id, plan, requested_domains):
        self.catalogs = study.read_catalogs()
        self.aliases = {name: {label: f"i{index:0{2 if name == 'banking77' else 3}d}"
                               for index, label in enumerate(values)} for name, values in self.catalogs.items()}
        self.templates = {d: study.native_question(by_id[plan["validation_ids"][d][0]], self.aliases)
                          for d in requested_domains}
        self.indexes, self.index_stats = {}, {}
        for domain in requested_domains:
            if domain == "banking77":
                vectorizer, centers, metadata = banking_index()
            elif domain == "clinc150":
                vectorizer, centers, metadata = build_index(read_json(CLINC_MANIFEST), self.catalogs[domain])
            else:
                continue
            self.indexes[domain] = (vectorizer, centers)
            self.index_stats[domain] = metadata

    def prepare(self, domain, state, source_id):
        question, labels = self.templates[domain]
        if domain not in self.indexes:
            return question, labels
        vectorizer, centers = self.indexes[domain]
        scores = (vectorizer.transform([state]) @ centers.T).toarray()[0]
        values = self.catalogs[domain]
        candidates = [values[int(index)] for index in np.argsort(-scores, kind="stable")[:8]]
        random.Random(f"{RETRIEVAL_ORDER[domain]}:{source_id}").shuffle(candidates)
        if domain == "banking77":
            criteria = {self.aliases[domain][label]: label.casefold().replace("_", " ").replace("?", "")
                        for label in candidates}
        else:
            criteria = {self.aliases[domain][label]: label.replace("_", " ") for label in candidates}
        return {"t": "choice", "ins": question["ins"], "crit": criteria}, candidates


def predict(agent, requests, domain, state, source_id, relative_temperature):
    started = time.perf_counter_ns()
    question, labels = requests.prepare(domain, state, source_id)
    prepared = time.perf_counter_ns()
    items = agent._encode_state(state, ["decision"], {"decision": question})
    batch = collate_items([items], agent.tok.pad_token_id)
    raw, _ = agent._infer(batch)
    z = raw[0, :len(labels)].double().cpu().numpy()
    if agent.device.type != "cuda":
        raise RuntimeError("Unexpected CPU fallback")
    torch.cuda.synchronize()
    forwarded = time.perf_counter_ns()
    qtype = items[0]["qtype"]
    shipped = agent.temperature_by_options.get(temp_bucket(qtype, len(labels)), agent.temperature[qtype])
    p, _ = calibration.probabilities(z, shipped * relative_temperature)
    answer = {"type": question["t"], "decision": labels[int(p.argmax())], "confidence": float(p.max()),
              "options": labels, "probabilities": p.tolist()}
    if question["t"] == "score":
        answer["expected_score"] = float(p @ np.arange(5))
    elif question["t"] == "noul":
        answer["p_true"] = float(p[1])
    finished = time.perf_counter_ns()
    return answer, {"prepare_ms": (prepared - started) / 1e6, "model_ms": (forwarded - prepared) / 1e6,
                    "probabilities_ms": (finished - forwarded) / 1e6, "full_ms": (finished - started) / 1e6}


def benchmark_plan(cal_plan, by_id):
    sample, warmup = [], []
    for cell in CELLS:
        ids = sorted(cal_plan["evaluation_ids"][cell], key=lambda row_id: study.digest(["efficiency-v1", row_id]))
        sample.extend(ids[:PER_DOMAIN])
        warmup.extend(ids[PER_DOMAIN:PER_DOMAIN+WARMUP_PER_DOMAIN])
    rng = random.Random(20261212)
    rng.shuffle(sample)
    rng.shuffle(warmup)
    if len(sample) != 512 or len(warmup) != 32 or set(sample) & set(warmup):
        raise ValueError("Benchmark IDs are incomplete or overlapping")
    if any(by_id[row_id]["split"] != "test" for row_id in sample + warmup):
        raise ValueError("Benchmark must use frozen test rows")
    return {"protocol_sha256": study.sha256_file(calibration.PROTOCOL),
            "calibration_plan_sha256": study.sha256_file(calibration.PLAN),
            "temperature_sha256": study.sha256_file(calibration.TEMPERATURES),
            "selection_sha256": study.sha256_file(calibration.SELECTION),
            "orders": [list(order) for order in ORDERS], "warmup_ids": warmup, "sample_ids": sample}


def audit_requests(rows, requests):
    for row in rows:
        expected_question, expected_labels = study.native_question(row, requests.aliases)
        actual_question, actual_labels = requests.prepare(row["dataset"], row["state"], row["source_id"])
        if actual_question != expected_question or actual_labels != expected_labels:
            raise ValueError(f"Live request differs from frozen candidates: {row['id']}")


def timing_summary(rows):
    summary = {field: latency_metrics([row[field] for row in rows])
               for field in ("prepare_ms", "model_ms", "probabilities_ms", "full_ms")}
    summary["serial_requests_per_second"] = 1000 / summary["full_ms"]["mean"]
    return summary


def measure(mode, path, rows, warmup, requests, temperatures, round_index):
    started = time.perf_counter()
    agent = study.load_agent(path)
    agent.model.eval()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    timings = []
    with torch.inference_mode():
        for row in warmup:
            domain = row["dataset"]
            predict(agent, requests, domain, row["state"], row["source_id"], temperatures.get(domain, 1.0))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        wall_started = time.perf_counter()
        for row in rows:
            domain = row["dataset"]
            _, observed = predict(agent, requests, domain, row["state"], row["source_id"], temperatures.get(domain, 1.0))
            timings.append(dict(observed, id=row["id"], dataset=domain, round=round_index, model=mode))
        wall = time.perf_counter() - wall_started
    info = {"mode": mode, "round": round_index, "load_seconds": load_seconds,
            "wall_throughput_requests_per_second": len(rows) / wall,
            "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_gpu_bytes": torch.cuda.max_memory_reserved(), "overall": timing_summary(timings)}
    del agent
    study.cleanup_cuda()
    print(f"Round {round_index} {mode}: p50={info['overall']['full_ms']['p50']:.2f} ms "
          f"p95={info['overall']['full_ms']['p95']:.2f} ms", flush=True)
    return info, timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, help="Run a single calibrated request JSON instead of the benchmark")
    args = parser.parse_args()
    cal_plan = read_json(calibration.PLAN)
    selection = read_json(calibration.SELECTION)
    fit = read_json(calibration.TEMPERATURES)
    if fit["selection_sha256"] != study.sha256_file(calibration.SELECTION):
        raise ValueError("Temperatures do not match the frozen selection")
    final_path = study.ROOT / selection["selected_model"]["checkpoint"]
    if study.model_hashes(final_path) != fit["checkpoint_sha256"]:
        raise ValueError("Final checkpoint differs from fitted calibration")
    temperatures = {domain: entry["relative_temperature"] for domain, entry in fit["by_domain"].items()}
    _, by_id, corpus_hash = study.read_corpus()
    if corpus_hash != cal_plan["corpus_sha256"]:
        raise ValueError("Frozen data changed")

    if args.request:
        data = read_json(args.request)
        domain = data["domain"]
        state = data["state"]
        request_id = data.get("source_id", study.digest([domain, state]))
        requests = Requests(by_id, cal_plan, (domain,))
        agent = study.load_agent(final_path)
        agent.model.eval()
        with torch.inference_mode():
            answer, _ = predict(agent, requests, domain, state, request_id, temperatures[domain])
        print(json.dumps(answer, ensure_ascii=False), flush=True)
        return

    planned = benchmark_plan(cal_plan, by_id)
    calibration.frozen_json(PLAN, planned)
    rows = [by_id[row_id] for row_id in planned["sample_ids"]]
    warmup = [by_id[row_id] for row_id in planned["warmup_ids"]]
    requests = Requests(by_id, cal_plan, calibration.DOMAINS)
    audit_requests(rows + warmup, requests)
    paths = {"base": Path(study.model_identity("base")[0]), "final": final_path}
    records = {mode: [] for mode in paths}
    blocks = []
    for index, order in enumerate(ORDERS, start=1):
        for mode in order:
            block, timings = measure(mode, paths[mode], rows, warmup, requests,
                                     temperatures if mode == "final" else {}, index)
            blocks.append(block)
            records[mode].extend(timings)
    aggregated = {mode: {"overall": timing_summary(timings),
                         "by_domain": {domain: timing_summary([t for t in timings if t["dataset"] == domain])
                                       for domain in calibration.DOMAINS},
                         "peak_allocated_gpu_bytes": max(b["peak_allocated_gpu_bytes"] for b in blocks if b["mode"] == mode),
                         "peak_reserved_gpu_bytes": max(b["peak_reserved_gpu_bytes"] for b in blocks if b["mode"] == mode)}
                  for mode, timings in records.items()}
    paths_by_mode = {mode: calibration.ART / f"efficiency_{mode}_timings.jsonl" for mode in paths}
    for mode, timings in records.items():
        write_jsonl(paths_by_mode[mode], timings)
    write_json(RESULTS, {"plan_sha256": study.sha256_file(PLAN), "model_hashes": {mode: study.model_hashes(path) for mode, path in paths.items()},
                         "selected_seed": selection["selected_seed"], "index_build": requests.index_stats,
                         "candidate_order_matches": 2 * (PER_DOMAIN + WARMUP_PER_DOMAIN), "count_per_domain": PER_DOMAIN,
                         "gpu": torch.cuda.get_device_name(), "host": platform.platform(), "logical_cpus": os.cpu_count(),
                         "torch": torch.__version__, "cuda": torch.version.cuda, "scikit_learn": sklearn.__version__,
                         "blocks": blocks, "aggregated": aggregated,
                         "timings_sha256": {mode: study.sha256_file(path) for mode, path in paths_by_mode.items()}})
    print(f"Wrote {study.relative(RESULTS)}", flush=True)


if __name__ == "__main__":
    main()
