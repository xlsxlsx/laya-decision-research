"""Pure data validation, scoring, and calibration; no model dependency."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

TYPES = {"choice", "score", "noul"}
CATEGORIES = {"normal", "difficult", "ambiguous", "ood"}
SPLITS = {"train", "calibration", "test"}


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(value)
    if not rows:
        raise ValueError(f"{path}: no records")
    return rows


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_json(path: str | Path, value: dict) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def options(row: dict) -> list[str]:
    kind = row["type"]
    if kind == "noul":
        return ["false", "true"]
    if kind == "score":
        return [str(index) for index in range(len(row["criteria"]))]
    return list(row["criteria"])


def gold_index(row: dict) -> int:
    if row["type"] == "noul":
        return int(row["gold"])
    if row["type"] == "score":
        return row["gold"]
    return options(row).index(row["gold"])


def validate_rows(rows: list[dict]) -> dict:
    ids = set()
    group_splits = {}
    fingerprints = {}
    task_definitions = {}
    counts = Counter()
    for line_number, row in enumerate(rows, 1):
        prefix = f"record {line_number}"
        for name in ("id", "source_id", "task", "instructions"):
            if not isinstance(row.get(name), str) or not row[name].strip():
                raise ValueError(f"{prefix}: {name} must be a nonempty string")
        if row["id"] in ids:
            raise ValueError(f"{prefix}: duplicate id {row['id']!r}")
        ids.add(row["id"])
        if not isinstance(row.get("state"), (str, dict, list)) or not row["state"]:
            raise ValueError(f"{prefix}: state must be nonempty text, object, or list")
        kind = row.get("type")
        if kind not in TYPES:
            raise ValueError(f"{prefix}: unsupported decision type {kind!r}")
        if row.get("category") not in CATEGORIES:
            raise ValueError(f"{prefix}: category must be one of {sorted(CATEGORIES)}")
        split = row.get("split")
        if split not in SPLITS:
            raise ValueError(f"{prefix}: split must be one of {sorted(SPLITS)}")
        criteria = row.get("criteria")
        if kind == "choice":
            if (not isinstance(criteria, dict) or len(criteria) < 2 or
                    any(not isinstance(k, str) or not k or not isinstance(v, str) or not v
                        for k, v in criteria.items())):
                raise ValueError(f"{prefix}: choice criteria need at least two named options")
            if not isinstance(row.get("gold"), str) or row["gold"] not in criteria:
                raise ValueError(f"{prefix}: choice gold must name an option")
        elif kind == "score":
            if (not isinstance(criteria, list) or len(criteria) < 2 or
                    any(not isinstance(value, str) or not value for value in criteria)):
                raise ValueError(f"{prefix}: score criteria need at least two levels")
            if type(row.get("gold")) is not int or not 0 <= row["gold"] < len(criteria):
                raise ValueError(f"{prefix}: score gold must be a valid integer level")
        elif type(row.get("gold")) is not bool:
            raise ValueError(f"{prefix}: noul gold must be a boolean")

        definition = (kind, row["instructions"], json.dumps(criteria, ensure_ascii=False))
        old = task_definitions.setdefault(row["task"], definition)
        if old != definition:
            raise ValueError(f"{prefix}: task {row['task']!r} has inconsistent questions")
        old_split = group_splits.setdefault(row["source_id"], split)
        if old_split != split:
            raise ValueError(f"{prefix}: source_id {row['source_id']!r} leaks across splits")
        fingerprint = hashlib.sha256(json.dumps(
            [row["state"], row["task"], row["instructions"], criteria],
            ensure_ascii=False, sort_keys=True,
        ).encode("utf-8")).hexdigest()
        old_id = fingerprints.setdefault(fingerprint, row["id"])
        if old_id != row["id"]:
            raise ValueError(f"{prefix}: duplicate decision content: {old_id!r} and {row['id']!r}")
        counts[(split, kind, row["category"])] += 1
    return {
        "records": len(rows),
        "sources": len(group_splits),
        "counts": {"/".join(key): value for key, value in sorted(counts.items())},
    }


def normalized_probabilities(row: dict) -> list[float]:
    values = row.get("probabilities")
    if not isinstance(values, list) or len(values) < 2:
        raise ValueError(f"prediction {row.get('id')!r}: probabilities must be a list")
    if any(not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
           for value in values):
        raise ValueError(f"prediction {row.get('id')!r}: invalid probability")
    total = sum(values)
    if total <= 0:
        raise ValueError(f"prediction {row.get('id')!r}: zero probability total")
    return [float(value) / total for value in values]


def _percentile(values: list[float], percent: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent
    left = int(position)
    right = min(left + 1, len(ordered) - 1)
    return ordered[left] + (ordered[right] - ordered[left]) * (position - left)


def score_rows(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("no predictions to score")
    task_class_counts = {}
    labels = defaultdict(list)
    confidences = []
    correct = []
    brier = []
    nll = []
    latency = []
    gpu = []
    for row in rows:
        p = normalized_probabilities(row)
        truth = row.get("gold_index")
        if type(truth) is not int or not 0 <= truth < len(p):
            raise ValueError(f"prediction {row.get('id')!r}: invalid gold_index")
        prediction = max(range(len(p)), key=p.__getitem__)
        task = row["task"]
        old_count = task_class_counts.setdefault(task, len(p))
        if old_count != len(p):
            raise ValueError(f"task {task!r} has inconsistent option counts")
        labels[task].append((truth, prediction))
        confidences.append(p[prediction])
        correct.append(int(prediction == truth))
        brier.append(sum((value - int(index == truth)) ** 2 for index, value in enumerate(p)))
        nll.append(-math.log(max(p[truth], 1e-12)))
        if isinstance(row.get("latency_ms"), (int, float)) and row["latency_ms"] >= 0:
            latency.append(float(row["latency_ms"]))
        if isinstance(row.get("gpu_peak_bytes"), (int, float)) and row["gpu_peak_bytes"] >= 0:
            gpu.append(int(row["gpu_peak_bytes"]))
    bins = [[] for _ in range(15)]
    for confidence, is_correct in zip(confidences, correct):
        bins[min(int(confidence * 15), 14)].append((confidence, is_correct))
    ece = sum(len(bucket) / len(rows) * abs(
        statistics.mean(value[0] for value in bucket) -
        statistics.mean(value[1] for value in bucket)
    ) for bucket in bins if bucket)
    per_task_f1 = {}
    for task, pairs in labels.items():
        n_classes = task_class_counts[task]
        scores = []
        for class_id in range(n_classes):
            tp = sum(truth == class_id and pred == class_id for truth, pred in pairs)
            fp = sum(truth != class_id and pred == class_id for truth, pred in pairs)
            fn = sum(truth == class_id and pred != class_id for truth, pred in pairs)
            scores.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
        per_task_f1[task] = statistics.mean(scores)
    result = {
        "count": len(rows),
        "accuracy": statistics.mean(correct),
        "macro_f1": statistics.mean(per_task_f1.values()),
        "ece_15": ece,
        "brier_multiclass": statistics.mean(brier),
        "nll": statistics.mean(nll),
        "mean_confidence": statistics.mean(confidences),
    }
    if latency:
        result["latency_ms"] = {
            "count": len(latency),
            "mean": statistics.mean(latency),
            "p50": _percentile(latency, 0.5),
            "p95": _percentile(latency, 0.95),
            "sequential_decisions_per_second": 1000 * len(latency) / sum(latency) if sum(latency) else None,
        }
    if gpu:
        result["max_gpu_allocated_bytes"] = max(gpu)
    return result


def report(rows: list[dict]) -> dict:
    if len({row["split"] for row in rows}) != 1:
        raise ValueError("report requires one data split at a time")
    if len({row.get("model", "unknown") for row in rows}) != 1:
        raise ValueError("report requires one model at a time")
    summary = score_rows(rows)
    by_task = defaultdict(list)
    by_category = defaultdict(list)
    for row in rows:
        by_task[row["task"]].append(row)
        by_category[row["category"]].append(row)
    summary["by_task"] = {name: score_rows(group) for name, group in sorted(by_task.items())}
    summary["by_category"] = {name: score_rows(group) for name, group in sorted(by_category.items())}
    summary["splits"] = dict(sorted(Counter(row["split"] for row in rows).items()))
    summary["models"] = sorted({row.get("model", "unknown") for row in rows})
    return summary


def temperature_scale(probabilities: list[float], temperature: float) -> list[float]:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    logits = [math.log(max(value, 1e-12)) / temperature for value in probabilities]
    peak = max(logits)
    exps = [math.exp(value - peak) for value in logits]
    total = sum(exps)
    return [value / total for value in exps]


def fit_temperatures(rows: list[dict]) -> dict:
    if not rows or any(row.get("split") != "calibration" for row in rows):
        raise ValueError("temperature fitting requires only calibration-split predictions")
    models = {row.get("model") for row in rows}
    if len(models) != 1:
        raise ValueError("temperature fitting requires one model at a time")
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["type"]].append(row)
    fitted = {}
    for kind, group in sorted(grouped.items()):
        if len(group) < 20:
            raise ValueError(f"{kind}: at least 20 calibration decisions are required; found {len(group)}")
        candidates = [math.exp(-math.log(5) + index * 2 * math.log(5) / 400)
                      for index in range(401)]
        def loss(temperature: float) -> float:
            return statistics.mean(-math.log(max(
                temperature_scale(normalized_probabilities(row), temperature)[row["gold_index"]], 1e-12
            )) for row in group)
        best = min(candidates, key=loss)
        fitted[kind] = {"temperature": best, "count": len(group), "nll_before": loss(1.0),
                        "nll_after": loss(best)}
    return {"method": "relative_temperature_on_laya_probabilities",
            "model": next(iter(models)), "by_type": fitted}
