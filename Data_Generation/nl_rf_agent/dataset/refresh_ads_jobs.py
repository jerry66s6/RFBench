from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from nl_rf_agent.ads_interface.build_layout_batch import find_job_manifests
from nl_rf_agent.ads_interface.create_layout_from_pixels import create_ads_layout_from_job

from .generate_designs import DEFAULT_CONFIG


DEFAULT_METAL_LAYER = "cond:drawing"


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _frequency_plan(config: dict[str, Any]) -> dict[str, Any]:
    freq = config["frequency"]
    return {
        "start_Hz": float(freq["start_GHz"]) * 1e9,
        "stop_Hz": float(freq["stop_GHz"]) * 1e9,
        "points": int(freq["points"]),
    }


def _refresh_job(job_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    job = _read_json(job_path)
    job["substrate"] = config["substrate"] | {"ads_substrate_name": "ro4003c_0p508mm"}
    job.setdefault("geometry", {})["metal_layer"] = DEFAULT_METAL_LAYER
    job["frequency_plan"] = _frequency_plan(config)
    _write_json(job_path, job)
    return job


def _refresh_metadata(metadata_path: Path, config: dict[str, Any]) -> None:
    if not metadata_path.exists():
        return
    metadata = _read_json(metadata_path)
    freq = config["frequency"]
    metadata["frequency"] = {
        "start_GHz": float(freq["start_GHz"]),
        "stop_GHz": float(freq["stop_GHz"]),
        "points": int(freq["points"]),
    }
    metadata["substrate"] = config["substrate"]
    metadata["refreshed_utc"] = _utc_now()
    _write_json(metadata_path, metadata)


def _refresh_manifest(dataset_dir: Path, config_path: Path, config: dict[str, Any]) -> None:
    manifest_path = dataset_dir / "dataset_manifest.json"
    if not manifest_path.exists():
        return
    manifest = _read_json(manifest_path)
    manifest["config"] = config
    manifest["config_path"] = str(config_path.resolve())
    manifest["refreshed_utc"] = _utc_now()
    _write_json(manifest_path, manifest)


def _refresh_index(dataset_dir: Path, config: dict[str, Any]) -> None:
    index_path = dataset_dir / "dataset_index.csv"
    if not index_path.exists():
        return
    rows: list[dict[str, str]] = []
    with index_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        if fieldnames is None:
            return
        for row in reader:
            row["frequency_start_GHz"] = str(float(config["frequency"]["start_GHz"]))
            row["frequency_stop_GHz"] = str(float(config["frequency"]["stop_GHz"]))
            row["num_freq_points"] = str(int(config["frequency"]["points"]))
            row["substrate"] = str(config["substrate"]["name"])
            rows.append(row)
    with index_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def refresh_ads_jobs(
    dataset_dir: Path,
    config_path: Path = DEFAULT_CONFIG,
    *,
    rebuild_layouts: bool = False,
    skip_rebuild_design_ids: set[str] | None = None,
    ads_root: Path | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    dataset_dir = dataset_dir.resolve()
    config_path = config_path.resolve()
    config = _read_json(config_path)
    jobs = find_job_manifests(dataset_dir)
    if limit is not None:
        jobs = jobs[:limit]
    if not jobs:
        raise FileNotFoundError(f"No ads_job.json files found under {dataset_dir / 'designs'}")

    skip_rebuild_design_ids = skip_rebuild_design_ids or set()
    refreshed: list[dict[str, Any]] = []
    rebuilt: list[dict[str, Any]] = []
    skipped_rebuild: list[str] = []
    for job_path in jobs:
        design_id = job_path.parent.name
        job = _refresh_job(job_path, config)
        _refresh_metadata(job_path.parent / "metadata.json", config)
        refreshed.append(
            {
                "design_id": design_id,
                "job_json": str(job_path),
                "metal_layer": job["geometry"]["metal_layer"],
                "stop_Hz": job["frequency_plan"]["stop_Hz"],
            }
        )
        if rebuild_layouts:
            if design_id in skip_rebuild_design_ids:
                skipped_rebuild.append(design_id)
            else:
                rebuilt.append(create_ads_layout_from_job(job_path, ads_root=ads_root))

    _refresh_manifest(dataset_dir, config_path, config)
    _refresh_index(dataset_dir, config)
    status = {
        "status": "refreshed",
        "dataset_dir": str(dataset_dir),
        "config": str(config_path),
        "count": len(refreshed),
        "rebuild_layouts": rebuild_layouts,
        "rebuilt_count": len(rebuilt),
        "skipped_rebuild_design_ids": sorted(skipped_rebuild),
        "refreshed": refreshed,
        "rebuilt": rebuilt,
        "updated_utc": _utc_now(),
    }
    _write_json(dataset_dir / "ads_job_refresh_status.json", status)
    return status


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Refresh generated ADS jobs after changing ADS stackup/layer/frequency settings.")
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--ads-root", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--rebuild-layouts", action="store_true")
    parser.add_argument(
        "--skip-rebuild-design-id",
        action="append",
        default=[],
        help="Design id to leave as-is during layout rebuild. Can be repeated.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    status = refresh_ads_jobs(
        args.dataset_dir,
        args.config,
        rebuild_layouts=args.rebuild_layouts,
        skip_rebuild_design_ids=set(args.skip_rebuild_design_id),
        ads_root=args.ads_root,
        limit=args.limit,
    )
    print(json.dumps(status, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
