"""Measure fixed CLINC150 CPU retrieval plus sequential Laya GPU latency.

The sample is the first 500 official test questions in frozen source order;
20 warmup requests per checkpoint are excluded from reported latency. This
benchmark checks candidate identity and does not select quality parameters.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import sklearn
import torch
from laya import load
from scipy.sparse import csr_matrix, vstack
from sklearn.preprocessing import normalize

from evaluate_clinc150 import frozen_data, model_identity, read_jsonl
from prepare_clinc150 import MANIFEST, ROOT, eval_candidates
from retrieve_banking77_candidates import sha256_file, vectorizer_for

OUTPUT = ROOT / "reports" / "clinc150_pipeline_efficiency.json"
QUERY_COUNT = 500
WARMUP_COUNT = 20


def latency_metrics(values: list[float]) -> dict:
    return {"count": len(values), "mean": statistics.mean(values),
            "p50": float(np.quantile(values, 0.50)),
            "p95": float(np.quantile(values, 0.95)),
            "min": min(values), "max": max(values)}


def build_index(manifest: dict, categories: list[str]):
    entry = manifest["files"]["cases"]
    path = ROOT / entry["path"]
    if sha256_file(path) != entry["sha256"]:
        raise ValueError("Frozen CLINC150 case pool changed")
    train = [row for row in read_jsonl(path) if row["split"] == "train"]
    if len(train) != 13495 or manifest["retriever"] != {"analyzer": "char", "method": "centroid"}:
        raise ValueError("Unexpected frozen retriever/training pool")
    by_label = {label: [index for index, row in enumerate(train)
                       if row["gold_intent"] == label] for label in categories}
    if any(not indices for indices in by_label.values()):
        raise ValueError("Training set lacks an intent")
    # Fit wall time includes TF-IDF vocabulary/matrix construction and centroids.
    # Frozen JSON loading and label-group preparation are excluded and stated below.
    started = time.perf_counter()
    vectorizer = vectorizer_for("char")
    x_train = vectorizer.fit_transform(row["state"] for row in train)
    centroids = vstack([csr_matrix(x_train[by_label[label]].mean(axis=0))
                       for label in categories], format="csr")
    centroids = normalize(centroids, norm="l2")
    elapsed = time.perf_counter() - started
    return vectorizer, centroids, {
        "fit_wall_seconds": elapsed, "training_cases": len(train),
        "vocabulary_size": len(vectorizer.vocabulary_),
        "train_matrix_nnz": int(x_train.nnz),
        "centroid_matrix_nnz": int(centroids.nnz),
        "fit_scope": "TF-IDF fit_transform and 150 normalized centroids; excludes JSON loading and group construction",
    }


def retrieve(row: dict, vectorizer, centroids, categories: list[str]) -> dict:
    query = vectorizer.transform([row["state"]])
    scores = (query @ centroids.T).toarray()[0]
    indices = np.argsort(-scores, kind="stable")[:8]
    ranked = [categories[int(index)] for index in indices]
    return eval_candidates(row, ranked, categories)


def predict_one(agent, candidate: dict) -> dict:
    questions = {"intent": {"type": "choice", "instructions": candidate["instructions"],
                            "criteria": candidate["criteria"]}}
    return agent.predict(candidate["state"], questions)


def benchmark_model(mode: str, rows: list[dict], vectorizer, centroids,
                    categories: list[str]) -> dict:
    model_path, identity = model_identity(mode)
    started_load = time.perf_counter()
    agent = load(model_path, device="cuda")
    if agent.device.type != "cuda":
        raise RuntimeError("Laya did not load on CUDA")
    agent.model.eval()
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started_load
    with torch.inference_mode():
        for row in rows[:WARMUP_COUNT]:
            candidate = retrieve(row, vectorizer, centroids, categories)
            predict_one(agent, candidate)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        allocated_before = torch.cuda.memory_allocated()
        retrieved_ms, laya_ms, full_ms = [], [], []
        matched = 0
        started_loop = time.perf_counter()
        for index, row in enumerate(rows, 1):
            torch.cuda.synchronize()
            started_pipeline = time.perf_counter()
            candidate = retrieve(row, vectorizer, centroids, categories)
            finished_retrieval = time.perf_counter()
            predict_one(agent, candidate)
            torch.cuda.synchronize()
            finished_pipeline = time.perf_counter()
            retrieved_ms.append((finished_retrieval - started_pipeline) * 1000)
            laya_ms.append((finished_pipeline - finished_retrieval) * 1000)
            full_ms.append((finished_pipeline - started_pipeline) * 1000)
            # Audit outside per-query latency scope. Failure invalidates the benchmark.
            if (candidate["candidate_intents"] != row["candidate_intents"] or
                    candidate["retrieval_ranked_intents"] != row["retrieval_ranked_intents"] or
                    candidate["criteria"] != row["criteria"]):
                raise ValueError(f"Single-query retrieval differs from frozen candidates: {row['id']}")
            matched += 1
            if index % 100 == 0 or index == len(rows):
                print(f"CLINC150 efficiency {mode}: {index}/{len(rows)}", flush=True)
        loop_seconds = time.perf_counter() - started_loop
        peak_allocated = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
    result = {
        "model": mode, "model_identity": identity,
        "model_load_wall_seconds": load_seconds,
        "count": len(rows), "warmup_queries_excluded": WARMUP_COUNT,
        "exact_frozen_candidate_matches": matched,
        "retriever_cpu_ms": latency_metrics(retrieved_ms),
        "laya_tokenization_and_inference_ms": latency_metrics(laya_ms),
        "full_pipeline_ms": latency_metrics(full_ms),
        "serial_throughput_queries_per_second": 1000 / statistics.mean(full_ms),
        "outer_loop_wall_seconds": loop_seconds,
        "outer_loop_throughput_queries_per_second": len(rows) / loop_seconds,
        "gpu_allocated_before_measurement_bytes": allocated_before,
        "gpu_peak_allocated_bytes": peak_allocated,
        "gpu_peak_reserved_bytes": peak_reserved,
    }
    del agent
    torch.cuda.empty_cache()
    return result


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    rows, categories, manifest = frozen_data("test")
    rows = rows[:QUERY_COUNT]
    if len(rows) != QUERY_COUNT:
        raise ValueError("Expected first 500 frozen test cases")
    vectorizer, centroids, index_info = build_index(manifest, categories)
    # CPU audit all 500 candidates before loading either checkpoint.
    for row in rows:
        candidate = retrieve(row, vectorizer, centroids, categories)
        if candidate["candidate_intents"] != row["candidate_intents"] or \
                candidate["retrieval_ranked_intents"] != row["retrieval_ranked_intents"]:
            raise ValueError(f"Index disagrees with frozen candidates: {row['id']}")
    results = [benchmark_model(mode, rows, vectorizer, centroids, categories)
               for mode in ("base", "hard")]
    report = {
        "dataset": "CLINC150 full", "source_commit": manifest["source_commit"],
        "data_manifest_sha256": sha256_file(MANIFEST),
        "candidate_data_sha256": manifest["files"]["retrieved8_test"]["sha256"],
        "sample": {"rule": "first 500 official test cases in frozen source order",
                   "count": QUERY_COUNT, "first_id": rows[0]["id"], "last_id": rows[-1]["id"]},
        "hardware": {"platform": platform.platform(), "cpu": platform.processor(),
                     "logical_cpu_count": os.cpu_count(),
                     "gpu": torch.cuda.get_device_name(0),
                     "gpu_total_memory_bytes": torch.cuda.get_device_properties(0).total_memory},
        "software": {"python": platform.python_version(), "torch": torch.__version__,
                     "cuda_runtime": torch.version.cuda, "numpy": np.__version__,
                     "scipy": scipy.__version__, "scikit_learn": sklearn.__version__},
        "index": index_info, "models": results,
        "latency_scope": "single query: CPU TF-IDF transform, centroid scores, top8/order/criteria construction, Laya tokenization and GPU inference; CUDA synchronized",
        "excluded_from_query_latency": "one-time index build, checkpoint load, warmup, candidate identity audit, output printing and JSON writing",
        "execution": "base then hard sequentially; no model quality tuning; active external GPU contention not controlled by this script",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")
    print(json.dumps({"index_fit_seconds": index_info["fit_wall_seconds"],
                      "models": [{"model": r["model"], "pipeline_ms": r["full_pipeline_ms"],
                                  "serial_qps": r["serial_throughput_queries_per_second"]}
                                 for r in results], "report": str(OUTPUT)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
