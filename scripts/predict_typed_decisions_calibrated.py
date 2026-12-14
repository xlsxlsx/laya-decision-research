"""Run local Laya inference with a saved post-hoc temperature configuration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from laya import load

from calibrate_typed_decisions_sft import PARAMETERS, ROOT, calibrate_cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path, help="JSON object with state and questions")
    parser.add_argument("--mode", choices=("by_type_hard_nll", "by_type_soft_ce",
                                           "global_hard_nll", "global_soft_ce"),
                        default="by_type_hard_nll")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding="utf-8"))
    if not isinstance(request, dict) or not isinstance(request.get("questions"), dict) or "state" not in request:
        parser.error("request must contain state and questions")
    params = json.loads(PARAMETERS.read_text(encoding="utf-8"))
    source = json.loads((ROOT / params["source_report"]).read_text(encoding="utf-8"))
    agent = load(str(ROOT / source["checkpoint"]), device=args.device)
    if str(agent.device) != args.device:
        raise RuntimeError(f"Requested {args.device}, got {agent.device}")
    raw = agent.predict(request["state"], request["questions"])["answers"]
    case = {"id": request.get("id", "request"), "questions": request["questions"], "pred": raw}
    calibrated = calibrate_cases([case], params["configurations"][args.mode]["temperatures"])[0]["pred"]
    result = {"model_checkpoint": source["checkpoint"], "calibration_mode": args.mode,
              "raw_answers": raw, "calibrated_answers": calibrated}
    output = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
        print(args.output)
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
