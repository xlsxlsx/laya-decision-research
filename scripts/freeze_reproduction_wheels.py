"""Snapshot installed Windows research dependencies as offline wheels."""

import argparse
import base64
import csv
import hashlib
import io
from importlib import metadata
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

LOCAL_PROJECTS = {"laya", "laya-decision-research"}
INSTALL_METADATA = {"INSTALLER", "RECORD", "REQUESTED", "direct_url.json"}


def wheel_files(dist, prefix):
    for file in sorted(dist.files or []):
        if file.suffix == ".pyc":
            continue
        if file.parts[:3] == ("..", "..", "Scripts"):
            # pip recreates the installed command wrappers from entry_points.txt.
            continue
        if file.parts[:3] == ("..", "..", "share"):
            name = f"{prefix}.data/data/" + "/".join(file.parts[2:])
        elif ".." in file.parts:
            raise ValueError(f"Unsupported RECORD location for {dist.name}: {file}")
        elif file.parts[0] == f"{prefix}.dist-info" and file.name in INSTALL_METADATA:
            continue
        else:
            name = file.as_posix()
        yield file, name


def save_wheel(dist, output):
    wheel_info = dist.read_text("WHEEL")
    if not wheel_info:
        raise ValueError(f"No installed wheel metadata for {dist.name}")
    tags = [line[5:] for line in wheel_info.splitlines() if line.startswith("Tag: ")]
    dist_info, = {p.parts[0] for p in dist.files if p.name == "WHEEL" and p.parts[0].endswith(".dist-info")}
    prefix = dist_info.removesuffix(".dist-info")
    python, abi, platform = zip(*(tag.split("-") for tag in tags), strict=True)
    tag = "-".join(".".join(sorted(set(values))) for values in (python, abi, platform))
    path = output / f"{prefix}-{tag}.whl"
    pending = path.with_suffix(".whl.tmp")
    record = []
    with ZipFile(pending, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for file, name in wheel_files(dist, prefix):
            if file.hash is None or file.hash.mode != "sha256":
                raise ValueError(f"Missing installed SHA-256 for {dist.name}: {file}")
            h = hashlib.sha256()
            size = 0
            with dist.locate_file(file).open("rb") as source, archive.open(name, "w", force_zip64=True) as dest:
                for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
                    h.update(block)
                    size += len(block)
                    dest.write(block)
            value = base64.urlsafe_b64encode(h.digest()).rstrip(b"=").decode()
            if value != file.hash.value or size != file.size:
                raise ValueError(f"Installed dependency differs from RECORD: {dist.name}/{file}")
            record.append((name, "sha256=" + value, size))
        record_name = f"{dist_info}/RECORD"
        stream = io.StringIO(newline="")
        csv.writer(stream, lineterminator="\n").writerows([*record, (record_name, "", "")])
        archive.writestr(record_name, stream.getvalue())
    pending.replace(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    dists = sorted((d for d in metadata.distributions() if d.name not in LOCAL_PROJECTS), key=lambda d: d.name.lower())
    lock = []
    for dist in dists:
        path = save_wheel(dist, args.output)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        lock.append(f"{dist.name}=={dist.version} --hash=sha256:{digest}\n")
        print(f"{dist.name} {dist.version}: {path.stat().st_size:,} bytes", flush=True)
    (args.output.parent / "requirements-windows-py312.lock").write_text("".join(lock), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
