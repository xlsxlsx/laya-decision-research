"""Evaluate the selected 70/20/10 fine-tuned checkpoint, plus original public test."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from laya import load

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_typed_decisions import DATASET_ID, DATASET_REVISION, ROOT, score  # noqa: E402
from train_typed_decisions import CHECKPOINT, RUN_DIR, create_split, dataset_rows  # noqa: E402


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not (CHECKPOINT / "model.safetensors").exists():
        raise FileNotFoundError(f"No fine-tuned checkpoint at {CHECKPOINT}")
    source_train = dataset_rows("train")
    parts = create_split(source_train)
    public_test = dataset_rows("test")
    if len(public_test) != 400:
        raise RuntimeError("Original public test size changed")
    train_ids = {row["id"] for row in source_train}
    if train_ids & {row["id"] for row in public_test}:
        raise RuntimeError("Original public test overlaps source training cases")
    parts["public_test"] = public_test

    agent = load(str(CHECKPOINT), device="cuda")
    if agent.device.type != "cuda":
        raise RuntimeError("Fine-tuned Laya did not load on CUDA")
    result = {
        "dataset": DATASET_ID, "revision": DATASET_REVISION,
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)).replace("\\", "/"),
        "selected_epoch": json.loads((CHECKPOINT / "checkpoint_meta.json").read_text())["epoch"],
        "device": torch.cuda.get_device_name(0),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "splits": {},
    }
    for name, rows in parts.items():
        output_path = RUN_DIR / f"predictions_{name}.jsonl"
        cases = []
        with output_path.open("w", encoding="utf-8", newline="\n") as output:
            for index, row in enumerate(rows, 1):
                state = json.loads(row["state"])
                questions = json.loads(row["questions"])
                answers = agent.predict(state, questions)["answers"]
                if set(answers) != set(questions):
                    raise RuntimeError(f"Missing answers for {row['id']}")
                case = {"id": row["id"], "workflow": row["workflow"], "state": state,
                        "questions": questions, "gold": json.loads(row["gold"]), "pred": answers}
                cases.append(case)
                output.write(json.dumps(case, ensure_ascii=False, sort_keys=True) + "\n")
                if index % 100 == 0:
                    print(f"{name}: {index}/{len(rows)} cases", flush=True)
        metrics = score(cases)
        result["splits"][name] = {
            "cases": len(cases), "predictions": str(output_path.relative_to(ROOT)).replace("\\", "/"),
            "metrics": metrics,
        }
        print(f"{name}: {metrics['correct']}/{metrics['count']} accuracy={metrics['accuracy']:.4f} "
              f"soft_brier={metrics['soft_brier']:.4f}", flush=True)
    report_path = ROOT / "reports" / "typed_decisions_sft_7_2_1.json"
    write_json(report_path, result)
    print(f"Saved {report_path}", flush=True)


if __name__ == "__main__":
    main()
