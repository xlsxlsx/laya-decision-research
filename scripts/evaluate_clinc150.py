"""Evaluate original and trained Laya on frozen, non-oracle CLINC150 Top-8 cases."""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from laya import load

from evaluate_banking77_base import MODEL_ID, MODEL_REVISION
from evaluate_banking77_retrieved import score as banking_score
from prepare_clinc150 import MANIFEST, PROTOCOL, ROOT
from retrieve_banking77_candidates import sha256_file


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def frozen_data(split: str) -> tuple[list[dict], list[str], dict]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if sha256_file(PROTOCOL) != manifest["protocol_sha256"]:
        raise ValueError("CLINC150 frozen experiment protocol changed")
    categories_path = ROOT / manifest["categories_path"]
    if sha256_file(categories_path) != manifest["categories_sha256"]:
        raise ValueError("CLINC150 categories changed")
    categories = json.loads(categories_path.read_text(encoding="utf-8"))
    if len(categories) != 150:
        raise ValueError("Expected 150 intent labels")
    entry = manifest["files"][f"retrieved8_{split}"]
    path = ROOT / entry["path"]
    if sha256_file(path) != entry["sha256"]:
        raise ValueError(f"Frozen {split} candidates changed")
    rows = read_jsonl(path)
    if len(rows) != entry["count"] or any(
            row["split"] != split or len(row["criteria"]) != 8 or
            len(set(row["candidate_intents"])) != 8 or
            list(row["criteria"]) != [f"i{categories.index(label):03d}"
                                      for label in row["candidate_intents"]] or
            row["retrieval_hit"] != (row["gold_intent"] in row["candidate_intents"])
            for row in rows):
        raise ValueError(f"Invalid {split} candidate rows")
    return rows, categories, manifest


def score150(rows: list[dict], categories: list[str]) -> dict:
    metrics = banking_score(rows, categories, expected_count=len(rows))
    metrics["macro_f1_150_end_to_end"] = metrics.pop("macro_f1_77_end_to_end")
    metrics["brier_150_end_to_end"] = metrics.pop("brier_77_end_to_end")
    metrics["nll_end_to_end"] = ("infinite because gold is outside the candidates for "
                                f"{metrics['retrieval_misses']} cases" if metrics["retrieval_misses"]
                                else metrics["nll_on_retrieval_hits"])
    return metrics


def predict_row(agent, row: dict) -> dict:
    question = {"intent": {"type": "choice", "instructions": row["instructions"],
                           "criteria": row["criteria"]}}
    torch.cuda.synchronize()
    started = time.perf_counter()
    answer = agent.predict(row["state"], question)["answers"]["intent"]
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - started) * 1000
    keys = list(row["criteria"])
    p = [float(answer["probabilities"][key]) for key in keys]
    total = sum(p)
    if not math.isfinite(total) or total <= 0 or any(not math.isfinite(v) or v < 0 for v in p):
        raise ValueError(f"Invalid model probabilities: {row['id']}")
    p = [v / total for v in p]
    index = max(range(len(p)), key=p.__getitem__)
    return {"id": row["id"], "source_id": row["source_id"], "state": row["state"],
            "gold_intent": row["gold_intent"], "retrieval_hit": row["retrieval_hit"],
            "candidate_intents": row["candidate_intents"],
            "prediction_intent": row["candidate_intents"][index],
            "probabilities": p, "latency_ms": elapsed}


def predict_rows(agent, rows: list[dict], output: Path | None = None,
                 identity: dict | None = None) -> list[dict]:
    agent.model.eval()
    predictions = []
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        meta_path = output.with_suffix(".meta.json")
        if identity is None:
            raise ValueError("Persistent predictions require a model/data identity")
        if meta_path.exists():
            if json.loads(meta_path.read_text(encoding="utf-8")) != identity:
                raise ValueError("Refusing to resume incompatible model or data predictions")
        else:
            if output.exists():
                raise ValueError("Cannot resume predictions without identity metadata")
            meta_path.write_text(json.dumps(identity, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
        if output.exists():
            predictions = read_jsonl(output)
            if len(predictions) > len(rows):
                raise ValueError("Too many saved predictions")
            for saved, row in zip(predictions, rows):
                for key in ("id", "source_id", "gold_intent", "candidate_intents", "retrieval_hit"):
                    if saved[key] != row[key]:
                        raise ValueError(f"Saved prediction does not match frozen {key}")
    stream = output.open("a", encoding="utf-8", newline="\n") if output is not None else None
    try:
        with torch.inference_mode():
            for index in range(len(predictions), len(rows)):
                result = predict_row(agent, rows[index])
                predictions.append(result)
                if stream is not None:
                    stream.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
                if (index + 1) % 500 == 0 or index + 1 == len(rows):
                    if stream is not None:
                        stream.flush()
                    print(f"CLINC150 predicted {index + 1}/{len(rows)}", flush=True)
    finally:
        if stream is not None:
            stream.close()
    return predictions


def model_identity(mode: str) -> tuple[str, dict]:
    if mode == "base":
        path = snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True,
                                 allow_patterns=["rl_agent_config.json", "model.safetensors",
                                                 "tokenizer/*", "encoder/*"])
        return path, {"model": MODEL_ID, "model_revision": MODEL_REVISION,
                      "model_sha256": sha256_file(Path(path) / "model.safetensors")}
    summary_path = ROOT / "reports" / f"clinc150_{mode}_training.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    path = ROOT / summary["checkpoint"]
    model_sha = sha256_file(path / "model.safetensors")
    if model_sha != summary["selected_model_sha256"]:
        raise ValueError(f"CLINC150 {mode} checkpoint SHA mismatch")
    return str(path), {"model": summary["checkpoint"], "model_sha256": model_sha,
                       "selected_epoch": summary["selected_epoch"], "seed": summary["seed"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("base", "sft", "control", "hard"), required=True)
    parser.add_argument("--split", choices=("validation", "test", "both"), default="both")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    model_path, model_id = model_identity(args.model)
    agent = load(model_path, device="cuda")
    if agent.device.type != "cuda":
        raise RuntimeError("Laya failed to load on CUDA")
    for split in (("validation", "test") if args.split == "both" else (args.split,)):
        rows, categories, manifest = frozen_data(split)
        output = ROOT / "artifacts" / "clinc150" / args.model / f"{split}_predictions.jsonl"
        identity = {"model": model_id, "candidate_sha256":
                    manifest["files"][f"retrieved8_{split}"]["sha256"],
                    "manifest_sha256": sha256_file(MANIFEST), "split": split}
        torch.cuda.reset_peak_memory_stats()
        predictions = predict_rows(agent, rows, output, identity)
        metrics = score150(predictions, categories)
        report = {
            "dataset": "CLINC150 full", "model": args.model, "split": split,
            "source_commit": manifest["source_commit"], "model_identity": model_id,
            "candidate_data_sha256": identity["candidate_sha256"],
            "data_manifest_sha256": identity["manifest_sha256"],
            "predictions_path": str(output.relative_to(ROOT)).replace("\\", "/"),
            "metrics": metrics, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        report_path = ROOT / "reports" / f"clinc150_{args.model}_{split}.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
        print(json.dumps({"model": args.model, "split": split,
                          "accuracy": metrics["end_to_end_accuracy"],
                          "brier150": metrics["brier_150_end_to_end"],
                          "report": str(report_path)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
