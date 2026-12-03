from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from nl_rf_agent.ads_interface.build_layout_batch import find_job_manifests


RUN_RESULT_FILES = (
    "ads_momentum_run_status.json",
    "ads_result_collect_status.json",
    "sparameters.npz",
    "sparameter_qc.json",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _rewrite_job(job_path: Path) -> dict[str, Any]:
    design_dir = job_path.parent.resolve()
    job = _read_json(job_path)
    design_id = str(job.get("design_id") or design_dir.name)
    job["design_id"] = design_id
    job["workspace_dir"] = str((design_dir / "ads_workspace").resolve())
    job["simulation_dir"] = str((design_dir / "ads_simulation").resolve())
    job.setdefault("expected_outputs", {})
    job["expected_outputs"].setdefault("citifile", "proj.cti")
    job["expected_outputs"].setdefault("dataset", f"{design_id}.ds")
    job["expected_outputs"].setdefault("touchstone", f"{design_id}.s2p")
    _write_json(job_path, job)
    return {
        "design_id": design_id,
        "job_json": str(job_path.resolve()),
        "workspace_dir": job["workspace_dir"],
        "simulation_dir": job["simulation_dir"],
    }


def _rewrite_setup_status(design_dir: Path) -> None:
    status_path = design_dir / "ads_momentum_setup_status.json"
    if not status_path.exists():
        return
    try:
        payload = _read_json(status_path)
    except json.JSONDecodeError:
        return
    payload["workspace_dir"] = str((design_dir / "ads_workspace").resolve())
    payload["simulation_dir"] = str((design_dir / "ads_simulation").resolve())
    payload["relocated_utc"] = _utc_now()
    _write_json(status_path, payload)


def _clear_run_results(design_dir: Path) -> list[str]:
    removed: list[str] = []
    for name in RUN_RESULT_FILES:
        path = design_dir / name
        if path.exists():
            path.unlink()
            removed.append(path.name)
    results_dir = design_dir / "ads_results"
    if results_dir.exists():
        for path in results_dir.rglob("*"):
            if path.is_file():
                path.unlink()
        removed.append("ads_results/*")
    return removed


def _rewrite_manifest(dataset_dir: Path) -> None:
    path = dataset_dir / "dataset_manifest.json"
    if not path.exists():
        return
    try:
        payload = _read_json(path)
    except json.JSONDecodeError:
        return
    payload["output_dir"] = str(dataset_dir.resolve())
    payload["relocated_utc"] = _utc_now()
    _write_json(path, payload)


def _rewrite_index(dataset_dir: Path) -> int:
    path = dataset_dir / "dataset_index.csv"
    if not path.exists():
        return 0
    rows: list[dict[str, str]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        if not fieldnames:
            return 0
        for row in reader:
            design_id = row.get("design_id", "")
            if design_id and "file_path" in row:
                row["file_path"] = str((dataset_dir / "designs" / design_id / "metadata.json").resolve())
            rows.append(row)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def relocate_dataset(dataset_dir: Path, *, clear_run_results: bool = False, limit: int | None = None) -> dict[str, Any]:
    dataset_dir = dataset_dir.resolve()
    jobs = find_job_manifests(dataset_dir)
    if limit is not None:
        jobs = jobs[:limit]
    if not jobs:
        raise FileNotFoundError(f"No ads_job.json files found under {dataset_dir / 'designs'}")

    relocated: list[dict[str, Any]] = []
    removed: dict[str, list[str]] = {}
    for job_path in jobs:
        record = _rewrite_job(job_path)
        design_dir = job_path.parent
        _rewrite_setup_status(design_dir)
        if clear_run_results:
            removed_files = _clear_run_results(design_dir)
            if removed_files:
                removed[design_dir.name] = removed_files
        relocated.append(record)

    _rewrite_manifest(dataset_dir)
    index_rows = _rewrite_index(dataset_dir)
    status = {
        "status": "relocated",
        "dataset_dir": str(dataset_dir),
        "count": len(relocated),
        "index_rows": index_rows,
        "clear_run_results": clear_run_results,
        "removed_result_entries": removed,
        "relocated": relocated,
        "updated_utc": _utc_now(),
    }
    _write_json(dataset_dir / "dataset_relocation_status.json", status)
    return status


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Rewrite ADS dataset paths after moving a prepared solver bundle.")
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--clear-run-results",
        action="store_true",
        help="Delete stale solve/collection status and S-parameter result files after relocation.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    status = relocate_dataset(args.dataset_dir, clear_run_results=args.clear_run_results, limit=args.limit)
    print(json.dumps(status, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
