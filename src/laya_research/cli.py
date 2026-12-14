"""Command-line entry points for the Laya study."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .core import (
    fit_temperatures,
    gold_index,
    normalized_probabilities,
    options,
    read_jsonl,
    report,
    temperature_scale,
    validate_rows,
    write_json,
    write_jsonl,
)


def _predict(args: argparse.Namespace) -> None:
    rows = read_jsonl(args.data)
    validate_rows(rows)
    selected = [row for row in rows if row["split"] == args.split]
    if args.limit:
        selected = selected[:args.limit]
    if not selected:
        raise ValueError(f"no {args.split!r} records in {args.data}")
    try:
        import laya
    except ImportError as exc:
        raise RuntimeError("Laya is not installed; see README.md setup") from exc
    agent = laya.load(args.model, device=args.device)
    predictions = []
    for index, row in enumerate(selected, 1):
        question = {row["task"]: {
            "type": row["type"],
            "instructions": row["instructions"],
        }}
        if row["type"] != "noul":
            question[row["task"]]["criteria"] = row["criteria"]
        gpu_peak = None
        torch = None
        if str(agent.device).startswith("cuda"):
            import torch as torch_module
            torch = torch_module
            torch.cuda.reset_peak_memory_stats(agent.device)
        started = time.perf_counter()
        result = agent.system_one(row["state"], question)
        elapsed_ms = (time.perf_counter() - started) * 1000
        if torch is not None:
            gpu_peak = torch.cuda.max_memory_allocated(agent.device)
        answer = result["answers"][row["task"]]
        if row["type"] == "noul":
            yes = float(answer["noul"])
            probabilities = [1.0 - yes, yes]
        else:
            probabilities = [float(answer["probabilities"][key]) for key in options(row)]
        prediction = {
            "id": row["id"], "source_id": row["source_id"], "task": row["task"],
            "type": row["type"], "category": row["category"], "split": row["split"],
            "gold_index": gold_index(row), "options": options(row),
            "probabilities": probabilities, "latency_ms": elapsed_ms,
            "gpu_peak_bytes": gpu_peak, "model": args.model,
            "laya_version": laya.__version__, "example": row,
        }
        normalized_probabilities(prediction)
        predictions.append(prediction)
        if index % 100 == 0 or index == len(selected):
            print(f"predicted {index}/{len(selected)}", file=sys.stderr)
    write_jsonl(args.output, predictions)
    print(f"wrote {len(predictions)} predictions to {args.output}")


def _mine_hard(args: argparse.Namespace) -> None:
    rows = read_jsonl(args.predictions)
    if any(row.get("split") != "train" for row in rows):
        raise ValueError("hard-example mining requires train-split predictions only")
    candidates = []
    for row in rows:
        p = normalized_probabilities(row)
        predicted = max(range(len(p)), key=p.__getitem__)
        is_error = predicted != row["gold_index"]
        confidence = p[predicted]
        if is_error or confidence < args.threshold:
            example = dict(row["example"])
            example["mining"] = {
                "model": row.get("model"), "predicted_index": predicted,
                "confidence": confidence, "error": is_error,
                "requires_adjudication": True,
            }
            candidates.append(example)
    write_jsonl(args.output, candidates)
    print(f"wrote {len(candidates)} candidates to {args.output}; adjudicate before training")


def _apply_calibration(args: argparse.Namespace) -> None:
    rows = read_jsonl(args.predictions)
    config = json.loads(Path(args.temperatures).read_text(encoding="utf-8"))
    fitted = config["by_type"]
    adjusted = []
    for row in rows:
        if row.get("model") != config.get("model"):
            raise ValueError("calibration model does not match prediction model")
        if row["type"] not in fitted:
            raise ValueError(f"no fitted temperature for {row['type']}")
        updated = dict(row)
        updated["probabilities"] = temperature_scale(
            normalized_probabilities(row), fitted[row["type"]]["temperature"]
        )
        updated["calibration"] = str(args.temperatures)
        adjusted.append(updated)
    write_jsonl(args.output, adjusted)
    print(f"wrote {len(adjusted)} calibrated predictions to {args.output}")


def _compare(args: argparse.Namespace) -> None:
    baseline = read_jsonl(args.baseline)
    candidate = read_jsonl(args.candidate)
    left = {row["id"]: row for row in baseline}
    right = {row["id"]: row for row in candidate}
    if len(left) != len(baseline) or len(right) != len(candidate) or left.keys() != right.keys():
        raise ValueError("comparison requires the same unique decision IDs in both files")
    for decision_id in left:
        for field in ("source_id", "task", "type", "category", "split", "gold_index", "options"):
            if left[decision_id].get(field) != right[decision_id].get(field):
                raise ValueError(f"decision {decision_id!r}: {field} differs between runs")
    base_report = report(baseline)
    candidate_report = report(candidate)
    metrics = ("accuracy", "macro_f1", "ece_15", "brier_multiclass", "nll")
    comparison = {
        "count": len(left), "baseline": base_report, "candidate": candidate_report,
        "candidate_minus_baseline": {
            metric: candidate_report[metric] - base_report[metric] for metric in metrics
        },
    }
    write_json(args.output, comparison)
    print(json.dumps(comparison["candidate_minus_baseline"], indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Laya decision research pipeline")
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate", help="validate labeled decision JSONL")
    validate.add_argument("data")

    predict = commands.add_parser("predict", help="run one Laya checkpoint over one data split")
    predict.add_argument("data")
    predict.add_argument("--split", required=True, choices=["train", "calibration", "test"])
    predict.add_argument("--model", required=True, help="Hub model ID or local checkpoint directory")
    predict.add_argument("--device", choices=["cpu", "cuda", "mps"])
    predict.add_argument("--output", required=True)
    predict.add_argument("--limit", type=int, help="optional smoke-run limit")

    score = commands.add_parser("report", help="score saved prediction JSONL")
    score.add_argument("predictions")
    score.add_argument("--output", required=True)

    compare = commands.add_parser("compare", help="compare paired runs on identical decisions")
    compare.add_argument("--baseline", required=True)
    compare.add_argument("--candidate", required=True)
    compare.add_argument("--output", required=True)

    mine = commands.add_parser("mine-hard", help="collect errors and low-confidence train rows")
    mine.add_argument("predictions")
    mine.add_argument("--output", required=True)
    mine.add_argument("--threshold", type=float, default=0.6)

    fit = commands.add_parser("fit-calibration", help="fit relative temperatures on calibration data")
    fit.add_argument("predictions")
    fit.add_argument("--output", required=True)

    apply = commands.add_parser("apply-calibration", help="apply fitted temperatures to predictions")
    apply.add_argument("predictions")
    apply.add_argument("--temperatures", required=True)
    apply.add_argument("--output", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "validate":
            summary = validate_rows(read_jsonl(args.data))
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        elif args.command == "predict":
            _predict(args)
        elif args.command == "report":
            result = report(read_jsonl(args.predictions))
            write_json(args.output, result)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif args.command == "compare":
            _compare(args)
        elif args.command == "mine-hard":
            _mine_hard(args)
        elif args.command == "fit-calibration":
            result = fit_temperatures(read_jsonl(args.predictions))
            write_json(args.output, result)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif args.command == "apply-calibration":
            _apply_calibration(args)
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
