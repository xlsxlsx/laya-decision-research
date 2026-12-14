"""Generate a local CLI smoke test using only integer arithmetic."""

from pathlib import Path

from laya_research.core import validate_rows, write_jsonl


def sample_rows():
    rows = []
    for n, split in enumerate(("train", "train", "calibration", "test"), start=1):
        source = f"demo-{n}"
        shared = dict(source_id=source, state=f"The number is {n}.",
                      split=split, category="normal")
        rows.extend([
            dict(shared, id=f"{source}-parity", task="parity", type="choice",
                 instructions="Is the number odd or even?",
                 criteria={"odd": "Odd", "even": "Even"}, gold="odd" if n % 2 else "even"),
            dict(shared, id=f"{source}-value", task="value", type="score",
                 instructions="Which value is shown?",
                 criteria=[str(i) for i in range(5)], gold=n),
            dict(shared, id=f"{source}-large", task="large", type="noul",
                 instructions="Is the number greater than two?", gold=n > 2),
        ])
    return rows


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "data" / "sample.jsonl"
    if path.exists():
        raise SystemExit(f"File already exists, leaving it unchanged: {path}")
    records = sample_rows()
    validate_rows(records)
    write_jsonl(path, records)
    print(f"Wrote {len(records)} generated decisions to {path}")
