"""Run four matched BANKING77 seed pairs serially on one GPU."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from prepare_banking77_multiseed import SEEDS
from train_banking77_continuation import ROOT, sha256_file


def run(*args: str) -> None:
    print("RUN", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def trained(seed: int, arm: str) -> bool:
    path = ROOT / "reports" / "banking77_multiseed" / f"seed_{seed}_{arm}_training.json"
    if not path.exists():
        return False
    summary = json.loads(path.read_text(encoding="utf-8"))
    if sha256_file(ROOT / summary["checkpoint"] / "model.safetensors") != \
            summary["checkpoint_sha256"]:
        raise ValueError(f"Stored checkpoint changed: {seed}/{arm}")
    return True


def evaluated(seed: int, arm: str) -> bool:
    report_dir = ROOT / "reports" / "banking77_multiseed"
    paths = [report_dir / f"seed_{seed}_{arm}_{split}.json"
             for split in ("validation", "test")]
    if not all(path.exists() for path in paths):
        return False
    summary = json.loads((report_dir / f"seed_{seed}_{arm}_training.json").read_text(
        encoding="utf-8"))
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["model_sha256"] != summary["checkpoint_sha256"] or \
                not (ROOT / report["predictions_path"]).exists():
            raise ValueError(f"Stored evaluation changed: {path}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS,
                        help="Run one seed; omitted runs all four")
    args = parser.parse_args()
    seeds = (args.seed,) if args.seed is not None else SEEDS
    for seed in seeds:
        run("scripts/prepare_banking77_multiseed.py", "--seed", str(seed))
        for arm in ("control", "hard"):
            if not trained(seed, arm):
                run("scripts/train_banking77_continuation.py", "--arm", arm,
                    "--seed", str(seed), "--multiseed")
            else:
                print(f"VERIFIED existing training: seed={seed} arm={arm}", flush=True)
            if not evaluated(seed, arm):
                run("scripts/evaluate_banking77_continuation.py", "--arm", arm,
                    "--seed", str(seed))
            else:
                print(f"VERIFIED existing evaluation: seed={seed} arm={arm}", flush=True)
        print(f"COMPLETE seed={seed}", flush=True)
    if args.seed is None:
        run("scripts/summarize_banking77_multiseed.py")


if __name__ == "__main__":
    main()
