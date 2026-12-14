"""Execute the frozen independent-dataset pilot serially on one CUDA device."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(script, *args):
    print("RUN", script, *args, flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args], cwd=ROOT, check=True)


def main():
    run("evaluate_clinc150.py", "--model", "base")
    run("train_clinc150.py", "--mode", "sft")
    run("evaluate_clinc150.py", "--model", "sft")
    for arm in ("control", "hard"):
        run("train_clinc150.py", "--mode", arm)
        run("evaluate_clinc150.py", "--model", arm)
    print("CLINC150 independent dataset pilot completed", flush=True)


if __name__ == "__main__":
    main()
