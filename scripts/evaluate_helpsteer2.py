"""Evaluate native Laya ordinal scores against held-out human helpfulness labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from laya import load
from laya.common import QTYPES, build_sequence, collate_items, serialize_state, temp_bucket
from scipy.special import logsumexp
from scipy.stats import pearsonr, spearmanr

from evaluate_banking77_base import MODEL_ID, MODEL_REVISION

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "reports/helpsteer2_manifest.json"
SUMMARY = ROOT / "reports/helpsteer2_sft_training.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def read_frozen(split: str) -> tuple[list[dict], dict]:
    if split not in ("train", "validation", "calibration", "test"):
        raise ValueError("Unknown frozen split")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if sha256_file(ROOT / manifest["protocol_path"]) != manifest["protocol_sha256"]:
        raise ValueError("Frozen HelpSteer2 protocol changed")
    data_path = ROOT / manifest["data_path"]
    if sha256_file(data_path) != manifest["data_sha256"]:
        raise ValueError("Frozen HelpSteer2 data changed")
    rows = read_jsonl(data_path)
    groups = {}
    for row in rows:
        q = row["question"]
        label = row["target_score"]
        if q != manifest["question"] or q["type"] != "score" or not isinstance(q["criteria"], list) or len(q["criteria"]) != 5:
            raise ValueError("Invalid native five-level score question")
        if not isinstance(label, int) or not 0 <= label <= 4:
            raise ValueError("Expected published integer helpfulness consensus")
        if row["target_probabilities"] != [float(i == label) for i in range(5)]:
            raise ValueError("Target must match published integer rating")
        group = row["prompt_group_id"]
        previous = groups.setdefault(group, row["split"])
        if previous != row["split"]:
            raise ValueError("Prompt group leaks across splits")
    selected = [row for row in rows if row["split"] == split]
    if len(selected) != manifest["split_counts"][split] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Frozen row counts or identifiers changed")
    return selected, manifest


def score_rows(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("Cannot score an empty evaluation")
    y = np.asarray([row["target_score"] for row in rows], dtype=np.float64)
    predicted = np.asarray([row["expected_score"] for row in rows], dtype=np.float64)
    p = np.asarray([row["probabilities"] for row in rows], dtype=np.float64)
    if p.shape != (len(rows), 5) or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(axis=1), 1, atol=1e-7):
        raise ValueError("Invalid five-level probabilities")
    if not np.isfinite(predicted).all() or (predicted < 0).any() or (predicted > 4 + 1e-10).any():
        raise ValueError("Invalid expected ordinal score")
    if not np.allclose(predicted, p @ np.arange(5), atol=1e-7):
        raise ValueError("Expected score differs from ordinal probability expectation")
    if not np.all(y == np.floor(y)) or (y < 0).any() or (y > 4).any():
        raise ValueError("Labels must be published integer helpfulness values")
    label = y.astype(np.int64)
    mode = p.argmax(axis=1)
    confidence = p.max(axis=1)
    correct = mode == label
    ece = 0.0
    bins = np.minimum((confidence * 15).astype(int), 14)
    for bucket in range(15):
        mask = bins == bucket
        if mask.any():
            ece += float(mask.mean() * abs(confidence[mask].mean() - correct[mask].mean()))
    target = np.eye(5)[label]
    logp = np.asarray([row.get("log_probabilities", [math.log(max(v, 1e-300)) for v in row["probabilities"]])
                       for row in rows], dtype=np.float64)
    if logp.shape != p.shape or not np.isfinite(logp).all():
        raise ValueError("Invalid log probabilities")
    difference = predicted - y
    varying = len(rows) > 1 and np.ptp(y) > 0 and np.ptp(predicted) > 0
    latencies = [row.get("latency_ms", 0.0) for row in rows]
    return {
        "count": len(rows), "mae": float(np.mean(np.abs(difference))),
        "rmse": float(np.sqrt(np.mean(difference ** 2))),
        "spearman": float(spearmanr(y, predicted).statistic) if varying else None,
        "pearson": float(pearsonr(y, predicted).statistic) if varying else None,
        "within_one": float(np.mean(np.abs(difference) <= 1)),
        "mean_prediction": float(predicted.mean()), "mean_target": float(y.mean()),
        "mode_accuracy": float(correct.mean()),
        "one_hot_brier": float(np.mean(np.sum((p - target) ** 2, axis=1))),
        "nll": float(-logp[np.arange(len(rows)), label].mean()),
        "ece_15": ece,
        "ordinal_rps": float(np.mean(np.sum((np.cumsum(p, axis=1) - np.cumsum(target, axis=1)) ** 2, axis=1) / 4)),
        "metric_interpretation": "MAE/RMSE/rank correlation compare expected score to published rounded human consensus; class metrics assess that integer label, not annotator uncertainty",
        "per_rating": {str(value): {"count": int((label == value).sum()),
                                    "mae": float(np.mean(np.abs(difference[label == value])))
                                    if (label == value).any() else None}
                       for value in range(5)},
        "latency_ms": {"mean": statistics.mean(latencies),
                       "p50": float(np.quantile(latencies, 0.5)),
                       "p95": float(np.quantile(latencies, 0.95))},
    }


def constant_baselines(train: list[dict], test: list[dict]) -> dict:
    labels = [row["target_score"] for row in train]
    counts = {value: labels.count(value) for value in range(5)}
    constants = {"train_mean": statistics.mean(labels), "train_median": statistics.median(labels),
                 "train_majority": float(max(range(5), key=counts.__getitem__))}
    truth = np.asarray([row["target_score"] for row in test], dtype=np.float64)
    return {name: {"constant": value, "mae": float(np.mean(np.abs(truth - value))),
                   "rmse": float(np.sqrt(np.mean((truth - value) ** 2))),
                   "within_one": float(np.mean(np.abs(truth - value) <= 1))}
            for name, value in constants.items()}


def assert_full_context(agent, row: dict) -> None:
    question = agent._to_internal(row["question"])
    prefix, markers = build_sequence(agent.tok, "", question, agent.cfg["max_len"],
                                     agent.cfg["head_max_len"], state_ids=[])
    state_ids = agent.tok(serialize_state(row["state"]).replace(agent.tok.mask_token, " "),
                          add_special_tokens=False)["input_ids"]
    if len(markers) != 5 or len(state_ids) > agent.cfg["max_len"] - len(prefix):
        raise ValueError(f"Full prompt/response no longer fits frozen context: {row['id']}")


def predict_row(agent, row: dict) -> dict:
    agent._check_question("helpfulness", row["question"])
    assert_full_context(agent, row)
    internal = {"helpfulness": agent._to_internal(row["question"])}
    torch.cuda.synchronize()
    started = time.perf_counter()
    items = agent._encode_state(row["state"], ["helpfulness"], internal)
    if len(items[0]["markers"]) != 5:
        raise ValueError("Score options were truncated")
    raw, _ = agent._forward(collate_items([items], agent.tok.pad_token_id))
    if agent.device.type != "cuda":
        raise RuntimeError("Unexpected CUDA fallback")
    torch.cuda.synchronize()
    latency = 1000 * (time.perf_counter() - started)
    active_t = agent.temperature_by_options.get(temp_bucket(QTYPES["score"], 5),
                                                 agent.temperature[QTYPES["score"]])
    z = raw[0, :5].astype(np.float64) / active_t
    logp = z - logsumexp(z)
    p = np.exp(logp)
    expected = float(np.dot(np.arange(5), p))
    return {**{key: row[key] for key in ("id", "source_id", "prompt_group_id", "split", "target_score")},
            "expected_score": expected, "probabilities": p.tolist(),
            "log_probabilities": logp.tolist(), "active_score_temperature": active_t,
            "latency_ms": latency}


def predict_rows(agent, rows: list[dict], output: Path | None = None,
                 identity: dict | None = None) -> list[dict]:
    predictions = []
    agent.model.eval()
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        meta_path = output.with_suffix(".meta.json")
        if identity is None:
            raise ValueError("Persistent predictions require frozen model/data identity")
        if meta_path.exists():
            if json.loads(meta_path.read_text(encoding="utf-8")) != identity:
                raise ValueError("Saved prediction identity changed")
        elif output.exists():
            raise ValueError("Cannot resume predictions without identity metadata")
        else:
            meta_path.write_text(json.dumps(identity, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if output.exists():
            predictions = read_jsonl(output)
            if len(predictions) > len(rows):
                raise ValueError("Saved predictions exceed frozen split")
            for old, row in zip(predictions, rows):
                if any(old[key] != row[key] for key in ("id", "source_id", "prompt_group_id", "target_score", "split")):
                    raise ValueError("Saved prediction prefix is not paired")
    stream = output.open("a", encoding="utf-8", newline="\n") if output is not None else None
    try:
        with torch.inference_mode():
            for index in range(len(predictions), len(rows)):
                prediction = predict_row(agent, rows[index])
                predictions.append(prediction)
                if stream is not None:
                    stream.write(json.dumps(prediction, ensure_ascii=False, allow_nan=False) + "\n")
                if (index + 1) % 250 == 0 or index + 1 == len(rows):
                    if stream is not None:
                        stream.flush()
                    print(f"HelpSteer2 predicted {index + 1}/{len(rows)}", flush=True)
    finally:
        if stream is not None:
            stream.close()
    return predictions


def model_identity(mode: str) -> tuple[str, dict]:
    if mode == "base":
        bundle = ROOT / "bundle_locations.json"
        if bundle.is_file():
            path = ROOT / json.loads(bundle.read_text(encoding="utf8"))["base_checkpoint"]
        else:
            path = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True,
                                          allow_patterns=["rl_agent_config.json", "model.safetensors", "tokenizer/*", "encoder/*"]))
        identity = {"model": MODEL_ID, "model_revision": MODEL_REVISION,
                    "model_sha256": sha256_file(path / "model.safetensors")}
    elif mode == "sft":
        summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
        path = ROOT / summary["checkpoint"]
        model_sha = sha256_file(path / "model.safetensors")
        if model_sha != summary["selected_model_sha256"]:
            raise ValueError("Frozen helpfulness SFT checkpoint changed")
        identity = {"model": summary["checkpoint"], "model_sha256": model_sha,
                    "selected_epoch": summary["selected_epoch"]}
    else:
        raise ValueError("Unknown model")
    identity["config_sha256"] = sha256_file(path / "rl_agent_config.json")
    return str(path), identity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("base", "sft"), required=True)
    parser.add_argument("--split", choices=("validation", "test", "both"), default="both")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    train, manifest = read_frozen("train")
    model_path, model_id = model_identity(args.model)
    agent = load(model_path, device="cuda")
    if agent.device.type != "cuda":
        raise RuntimeError("Laya did not load on CUDA")
    for split in (("validation", "test") if args.split == "both" else (args.split,)):
        rows, checked_manifest = read_frozen(split)
        if checked_manifest != manifest:
            raise ValueError("Data manifest changed during evaluation")
        identity = {"model": model_id, "data_sha256": manifest["data_sha256"],
                    "manifest_sha256": sha256_file(MANIFEST), "split": split,
                    "metric_scope": "complete-context helpfulness; raw five-logit expectation"}
        output = ROOT / f"artifacts/helpsteer2/{args.model}/{split}_predictions.jsonl"
        torch.cuda.reset_peak_memory_stats()
        predictions = predict_rows(agent, rows, output, identity)
        report = {"dataset": "NVIDIA HelpSteer2 main helpfulness short-context subset",
                  "model": args.model, "split": split, "source_revision": manifest["source_revision"],
                  "model_identity": model_id, "data_sha256": manifest["data_sha256"],
                  "data_manifest_sha256": sha256_file(MANIFEST),
                  "metrics": score_rows(predictions), "constant_baselines": constant_baselines(train, rows),
                  "predictions_path": str(output.relative_to(ROOT)).replace("\\", "/"),
                  "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                  "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                  "timestamp_utc": datetime.now(timezone.utc).isoformat()}
        path = ROOT / f"reports/helpsteer2_{args.model}_{split}.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({"model": args.model, "split": split, "mae": report["metrics"]["mae"],
                          "rmse": report["metrics"]["rmse"], "report": str(path)}), flush=True)


if __name__ == "__main__":
    main()
