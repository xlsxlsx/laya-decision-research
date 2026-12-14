"""Run the pre-registered score-loss study serially on one GPU."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(script, *args):
    print("RUN", script, *args, flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args], cwd=ROOT, check=True)


def main():
    run("prepare_helpsteer2_ordinal.py")
    run("train_helpsteer2_ordinal.py")
    for mode in ("base", "ce", "rps"):
        run("evaluate_helpsteer2_ordinal.py", "--model", mode)
    run("compare_helpsteer2_ordinal.py")


if __name__ == "__main__":
    main()
