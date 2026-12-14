"""Stage portable Laya evidence and archive it after the offline wheels are frozen."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_COMMIT = "23a17522aa4942da6cce53a995a275760320b691"
IGNORED = {".cache", ".git", "__pycache__", ".pytest_cache"}
ARTIFACTS = (
    "banking77", "clinc150", "helpsteer2", "typed_decisions_sft", "goemotions_noul", "multitask_decisions",
    "final_multitask_model", "final_hard_continuation", "decision_data_scale_replication", "goemotions_ambiguity",
    "final_model_scope", "final_scope_blind", "target_exposure", "score_calibration_budget",
    "final_hard_continuation_replication", "cross_source_rejection", "clinc_independent_blind",
)
REJECTION_STUDIES = ("cross_source_rejection", "clinc_independent_blind")
BASE_MANIFEST_SHA256 = "f98c5644b4c0c9831d0d779081217b8c1c2372f1b0d4d2c665beaa22326441ed"


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def copy(source, target):
    if source.is_dir():
        shutil.copytree(source, target, dirs_exist_ok=True, ignore=shutil.ignore_patterns(*IGNORED, "*.pyc", "*.tmp"))
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def rejection_inputs():
    plan = read("reports/clinc_independent_blind/plan.json")
    inputs = {name: item["sha256"] for name, item in plan["history_files"].items()}
    for split, digest in plan["upstream_sha256"].items():
        inputs[f"data/source/redwood-independent/naive_redwood_{split}.json"] = digest
    return inputs


def rejection_supplement(base, archive_path):
    """Build a small overlay with an updated manifest for the combined extraction."""
    manifest = base / "bundle_manifest.json"
    if sha(manifest) != BASE_MANIFEST_SHA256:
        raise ValueError("Expected the original verified December 11 delivery")
    files = read(manifest)["files"]
    paths = {"docs/reproduction_handoff.md", "reports/proposal_completion_report.md",
             "scripts/build_reproduction_bundle.py", "scripts/verify_reproduction_bundle.py",
             "scripts/verify_report_claims.py", "scripts/verify_followup_studies.py"}
    for study in REJECTION_STUDIES:
        paths.update((f"scripts/run_{study}.py", f"docs/{study}_protocol.md", f"reports/{study}_study.md"))
        for directory in ("artifacts", "reports"):
            paths.update(p.relative_to(ROOT).as_posix() for p in (ROOT / directory / study).glob("*.json*")
                         if p.suffix in (".json", ".jsonl"))
    for name, expected in rejection_inputs().items():
        if name in files:
            if files[name]["sha256"] != expected:
                raise ValueError(f"Historical input differs in the base archive: {name}")
        elif sha(ROOT / name) != expected:
            raise ValueError(f"Historical input changed: {name}")
        else:
            paths.add(name)
    pending = archive_path.with_suffix(".zip.tmp")
    with ZipFile(pending, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for name in sorted(paths):
            path = ROOT / name
            files[name] = {"bytes": path.stat().st_size, "sha256": sha(path)}
            archive.write(path, name, compress_type=ZIP_STORED if path.suffix in (".zip", ".gz") else ZIP_DEFLATED)
        start = (ROOT / "docs/reproduction_handoff.md").read_text(encoding="utf8").replace("](../", "](").encode()
        archive.writestr("START_HERE.md", start)
        files["START_HERE.md"] = {"bytes": len(start), "sha256": hashlib.sha256(start).hexdigest()}
        archive.writestr(manifest.name, json.dumps({"files": files}, indent=2) + "\n")
    pending.replace(archive_path)
    checksum(archive_path)


def stage(output):
    for name in ("README.md", "proposal.md", "laya.pdf", "pyproject.toml", "docs", "reports", "scripts",
                 "src/laya_research", "tests", "data/processed", "data/sample.jsonl"):
        copy(ROOT / name, output / name)
    releases = (
        "data/source/banking77-upstream/banking_data", "data/source/banking77-upstream/LICENSE",
        "data/source/clinc150-upstream/data", "data/source/clinc150-upstream/LICENSE",
        "data/source/massive-1.1", "data/source/prism-alignment/utterances.jsonl",
        "data/source/oasst1/2023-04-12_oasst_ready.messages.jsonl.gz",
        "artifacts/cross_source_score/panels", "data/source/feedbackqa/feedback_test.json",
        "data/source/cross_source_validation/helpsteer_validation.jsonl.gz",
        "data/source/helpsteer2/train.jsonl.gz", "data/source/helpsteer2/validation.jsonl.gz",
        "data/source/helpsteer2/README.md",
    )
    for name in releases:
        copy(ROOT / name, output / name)
    for name, expected in rejection_inputs().items():
        if sha(ROOT / name) != expected:
            raise ValueError(f"Rejection input changed: {name}")
        if not (output / name).is_file() or sha(output / name) != expected:
            copy(ROOT / name, output / name)
    upstream = ROOT / "upstream/laya"
    git = ["git", "-C", str(upstream)]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output([*git, "status", "--porcelain", "--", "laya", "pyproject.toml",
                                      "LICENSE", "README.md"], text=True).strip()
    if commit != UPSTREAM_COMMIT or status:
        raise ValueError("The pinned upstream code differs from the delivery source")
    tracked = subprocess.check_output([*git, "ls-files", "--", "laya", "pyproject.toml", "LICENSE", "README.md"],
                                      text=True).splitlines()
    for name in tracked:
        copy(upstream / name, output / "upstream/laya" / name)
    for name in ARTIFACTS:
        print(f"Staging {name}", flush=True)
        copy(ROOT / "artifacts" / name, output / "artifacts" / name)
    for source in (ROOT / "artifacts").glob("base_*"):
        if source.is_file():
            copy(source, output / "artifacts" / source.name)

    scale = read("reports/decision_data_scale_results.json")
    mixed = read("reports/multitask_replication_summary.json")
    base = read("reports/goemotions_ambiguity_plan.json")["models"]["base"]
    mappings = {
        "base_checkpoint": (base["path"], "artifacts/base_reference"),
        "scale_initial": (scale["artifact_dir"], "artifacts/decision_data_scale_original"),
        "multitask_replicas": (mixed["replication_artifacts"], "artifacts/multitask_replication"),
    }
    for label, (source, destination) in mappings.items():
        print(f"Staging {label}", flush=True)
        copy(Path(source), output / destination)
    # The frozen JSON files preserve their hashes. This separate lookup relocates their original paths.
    locations = {"upstream_commit": commit, "base_checkpoint": mappings["base_checkpoint"][1],
                 "historical_roots": {source: dest for source, dest in mappings.values()} | {ROOT.as_posix(): "."}}
    (output / "bundle_locations.json").write_text(json.dumps(locations, indent=2) + "\n", encoding="utf-8", newline="\n")
    handoff = (ROOT / "docs/reproduction_handoff.md").read_text(encoding="utf-8")
    (output / "START_HERE.md").write_text(handoff.replace("](../", "]("), encoding="utf-8", newline="\n")


def pack(output, archive_path):
    if not (output / "requirements-windows-py312.lock").is_file():
        raise FileNotFoundError("Freeze the offline wheelhouse before archiving")
    files = {}
    manifest = output / "bundle_manifest.json"
    for path in sorted(output.rglob("*")):
        if path.is_file() and path != manifest and not IGNORED.intersection(path.relative_to(output).parts) and path.suffix not in {".pyc", ".tmp"}:
            files[path.relative_to(output).as_posix()] = {"bytes": path.stat().st_size, "sha256": sha(path)}
    manifest.write_text(json.dumps({"files": files}, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Bundle manifest: {len(files):,} files, {sum(f['bytes'] for f in files.values()):,} bytes", flush=True)

    pending = archive_path.with_suffix(".zip.tmp")
    with ZipFile(pending, "w", compression=ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
        for name in [*files, manifest.name]:
            path = output / name
            stored = path.suffix in (".safetensors", ".whl", ".gz", ".zip", ".pdf", ".bin")
            archive.write(path, name, compress_type=ZIP_STORED if stored else ZIP_DEFLATED)
    pending.replace(archive_path)
    checksum(archive_path)


def checksum(archive_path):
    digest = sha(archive_path)
    archive_path.with_suffix(".zip.sha256").write_text(f"{digest}  {archive_path.name}\n", encoding="ascii", newline="\n")
    print(f"{archive_path.name}: {archive_path.stat().st_size:,} bytes, sha256 {digest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    formats = parser.add_mutually_exclusive_group()
    formats.add_argument("--archive", type=Path)
    formats.add_argument("--rejection-supplement", type=Path, help="Build a delta ZIP against the original delivery")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "delivery") or output == ROOT / "delivery":
        raise ValueError("Stage into a subdirectory of this workspace's delivery directory")
    if args.rejection_supplement:
        archive_path = args.rejection_supplement.resolve()
        if archive_path.parent != ROOT / "delivery" or archive_path.name == "laya-reproduction-win64.zip":
            raise ValueError("Use a separate supplement archive in delivery/")
        rejection_supplement(output, archive_path)
    elif args.archive:
        if not (output / "bundle_locations.json").exists():
            raise ValueError("Stage the bundle before archiving")
        pack(output, args.archive.resolve())
    else:
        stage(output)


if __name__ == "__main__":
    main()
