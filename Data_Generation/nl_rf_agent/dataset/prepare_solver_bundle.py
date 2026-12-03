from __future__ import annotations

import argparse
import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from nl_rf_agent.ads_interface.build_layout_batch import find_job_manifests
from nl_rf_agent.ads_interface.momentum_setup import EXPECTED_MOMENTUM_INPUTS


ROOT_FILES = (
    "dataset_manifest.json",
    "dataset_index.csv",
    "dataset_pipeline_status.json",
)

DESIGN_FILES = (
    "ads_job.json",
    "metadata.json",
    "image_binary.npy",
    "geometry_tokens.txt",
    "layout_preview.svg",
    "ads_layout_status.json",
    "ads_momentum_setup_status.json",
)

EXCLUDE_SIM_SUFFIXES = (
    ".ds",
    ".cti",
    ".s1p",
    ".s2p",
    ".s3p",
    ".s4p",
    ".npz",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _copy_file(source: Path, target: Path) -> bool:
    if not source.exists() or not source.is_file():
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return True


def _simulation_dir(job_path: Path, job: dict[str, Any]) -> Path:
    configured = job.get("simulation_dir")
    if configured:
        path = Path(configured)
        if path.exists():
            return path
    return job_path.parent / "ads_simulation"


def _missing_inputs(sim_dir: Path) -> list[str]:
    return [name for name in EXPECTED_MOMENTUM_INPUTS if not (sim_dir / name).exists()]


def _copy_simulation_dir(source: Path, target: Path) -> int:
    copied = 0
    if not source.exists():
        return copied
    for path in source.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() in EXCLUDE_SIM_SUFFIXES:
            continue
        rel = path.relative_to(source)
        _copy_file(path, target / rel)
        copied += 1
    return copied


def _rewrite_staged_job(job_path: Path) -> None:
    job = _read_json(job_path)
    design_dir = job_path.parent.resolve()
    design_id = str(job.get("design_id") or design_dir.name)
    job["design_id"] = design_id
    job["workspace_dir"] = str((design_dir / "ads_workspace").resolve())
    job["simulation_dir"] = str((design_dir / "ads_simulation").resolve())
    _write_json(job_path, job)


def _filter_index(bundle_dir: Path, design_ids: set[str]) -> int:
    path = bundle_dir / "dataset_index.csv"
    if not path.exists():
        return 0
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        if not fieldnames:
            return 0
        rows = [row for row in reader if row.get("design_id") in design_ids]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def prepare_solver_bundle(
    dataset_dir: Path,
    bundle_dir: Path,
    *,
    clean: bool = False,
    limit: int | None = None,
    require_count: int | None = None,
) -> dict[str, Any]:
    dataset_dir = dataset_dir.resolve()
    bundle_dir = bundle_dir.resolve()
    jobs = find_job_manifests(dataset_dir)
    if limit is not None:
        jobs = jobs[:limit]
    if not jobs:
        raise FileNotFoundError(f"No ads_job.json files found under {dataset_dir / 'designs'}")
    if require_count is not None and len(jobs) != require_count:
        raise ValueError(f"Expected {require_count} designs, but found {len(jobs)} under {dataset_dir / 'designs'}")

    not_ready: list[dict[str, Any]] = []
    for job_path in jobs:
        job = _read_json(job_path)
        sim_dir = _simulation_dir(job_path, job)
        missing = _missing_inputs(sim_dir)
        if missing:
            not_ready.append({"design_id": job_path.parent.name, "simulation_dir": str(sim_dir), "missing": missing})
    if not_ready:
        raise RuntimeError(
            "Dataset is not ready for solver bundling. "
            f"{len(not_ready)} designs are missing Momentum inputs. First missing design: {not_ready[0]}"
        )

    if clean and bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    for name in ROOT_FILES:
        _copy_file(dataset_dir / name, bundle_dir / name)

    design_records: list[dict[str, Any]] = []
    for job_path in jobs:
        job = _read_json(job_path)
        design_id = job_path.parent.name
        source_design_dir = job_path.parent
        target_design_dir = bundle_dir / "designs" / design_id
        target_design_dir.mkdir(parents=True, exist_ok=True)

        copied_files = []
        for name in DESIGN_FILES:
            if _copy_file(source_design_dir / name, target_design_dir / name):
                copied_files.append(name)
        sim_dir = _simulation_dir(job_path, job)
        sim_file_count = _copy_simulation_dir(sim_dir, target_design_dir / "ads_simulation")
        _rewrite_staged_job(target_design_dir / "ads_job.json")
        design_records.append(
            {
                "design_id": design_id,
                "source_design_dir": str(source_design_dir.resolve()),
                "target_design_dir": str(target_design_dir.resolve()),
                "copied_design_files": copied_files,
                "copied_simulation_files": sim_file_count,
            }
        )

    manifest = {
        "status": "solver_bundle_ready",
        "created_utc": _utc_now(),
        "source_dataset_dir": str(dataset_dir),
        "bundle_dir": str(bundle_dir),
        "count": len(design_records),
        "dataset_index_rows": _filter_index(bundle_dir, {record["design_id"] for record in design_records}),
        "note": (
            "This bundle is intended for ADS Momentum solving. After moving it to another machine, "
            "run nl_rf_agent.dataset.relocate_ads_dataset on the destination path before solving."
        ),
        "designs": design_records,
    }
    _write_json(bundle_dir / "solver_bundle_manifest.json", manifest)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create a minimal ADS Momentum solver bundle from a prepared dataset.")
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--require-count", type=int, default=None)
    parser.add_argument("--clean", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = prepare_solver_bundle(
        args.dataset_dir,
        args.out,
        clean=args.clean,
        limit=args.limit,
        require_count=args.require_count,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
