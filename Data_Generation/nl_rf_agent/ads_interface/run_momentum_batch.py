from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path

from .ads_config import ADSInstall
from .build_layout_batch import find_job_manifests
from .momentum_runner import MomentumJob, run_momentum_job
from .momentum_setup import EXPECTED_MOMENTUM_INPUTS


def _ghz_grid_from_plan(frequency_plan: dict, points: int) -> list[float]:
    start = float(frequency_plan["start_Hz"]) / 1e9
    stop = float(frequency_plan["stop_Hz"]) / 1e9
    if points <= 1:
        return [start]
    step = (stop - start) / float(points - 1)
    return [start + idx * step for idx in range(points)]


def _write_point_stimulus(path: Path, frequencies_ghz: list[float]) -> None:
    path.write_text("".join(f"PT {freq:.12g};\n" for freq in frequencies_ghz), encoding="utf-8")


def _apply_sparse_frequency_points(job_json: Path, job_data: dict, points: int | None) -> dict:
    if points is None:
        return {}
    if points < 2:
        raise ValueError("sparse_frequency_points must be >= 2.")
    frequency_plan = job_data.get("frequency_plan") or {}
    if not {"start_Hz", "stop_Hz"} <= set(frequency_plan):
        raise ValueError(f"{job_json} has no usable frequency_plan start_Hz/stop_Hz.")
    project_name = str(job_data.get("project_name", "proj"))
    simulation_dir = Path(job_data.get("simulation_dir", job_json.parent / "ads_simulation"))
    stim_path = simulation_dir / f"{project_name}.sti"
    frequencies_ghz = _ghz_grid_from_plan(frequency_plan, points)
    _write_point_stimulus(stim_path, frequencies_ghz)
    payload = {
        "status": "sparse_frequency_stimulus_written",
        "stimulus_path": str(stim_path.resolve()),
        "solve_points": int(points),
        "original_points": int(frequency_plan.get("points", points)),
        "start_GHz": frequencies_ghz[0],
        "stop_GHz": frequencies_ghz[-1],
        "interpolation": "collect_ads_results interpolates to frequency_plan.points when needed",
    }
    _write_json(job_json.parent / "ads_sparse_frequency_status.json", payload)
    return payload


def _load_job(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_run_status(job_json: Path) -> dict:
    status_path = job_json.parent / "ads_momentum_run_status.json"
    if not status_path.exists():
        return {}
    try:
        return json.loads(status_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"status": "invalid_status_json", "ok": False}


def _job_needs_failed_rerun(job_json: Path, include_never_run: bool = False) -> bool:
    status = _read_run_status(job_json)
    if not status:
        return include_never_run
    return not bool(status.get("ok")) or status.get("status") != "momentum_run_complete"


def filter_jobs_for_rerun(
    jobs: list[Path],
    *,
    only_failed: bool = False,
    include_never_run: bool = False,
) -> list[Path]:
    if not only_failed:
        return jobs
    return [job for job in jobs if _job_needs_failed_rerun(job, include_never_run=include_never_run)]


def order_jobs(
    jobs: list[Path],
    *,
    start_index: int | None = None,
    reverse: bool = False,
) -> list[Path]:
    if start_index is None:
        return list(reversed(jobs)) if reverse else jobs
    if start_index < 0:
        raise ValueError("start_index must be >= 0.")
    if not jobs:
        return jobs
    start_index = min(start_index, len(jobs) - 1)
    if reverse:
        return list(reversed(jobs[: start_index + 1]))
    return jobs[start_index:]


def filter_jobs_from_csv(
    jobs: list[Path],
    filter_csv: Path | None,
    *,
    filter_key: str = "auto",
) -> list[Path]:
    if filter_csv is None:
        return jobs
    filter_csv = Path(filter_csv).resolve()
    if not filter_csv.exists():
        raise FileNotFoundError(f"Filter CSV does not exist: {filter_csv}")
    with filter_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [dict(row) for row in reader]
        fieldnames = set(reader.fieldnames or [])
    if not rows:
        return []
    key = filter_key
    if key == "auto":
        if "design_id" in fieldnames and any((row.get("design_id") or "").strip() for row in rows):
            key = "design_id"
        elif "sample_id" in fieldnames and any((row.get("sample_id") or "").strip() for row in rows):
            key = "sample_id"
        else:
            raise ValueError(f"Filter CSV {filter_csv} has no usable design_id or sample_id column.")
    if key not in fieldnames:
        raise ValueError(f"Filter key {key!r} is not a column in {filter_csv}. Columns: {sorted(fieldnames)}")

    values = {(row.get(key) or "").strip() for row in rows if (row.get(key) or "").strip()}
    if key == "design_id":
        return [job for job in jobs if job.parent.name in values]

    filtered: list[Path] = []
    for job in jobs:
        metadata_path = job.parent / "metadata.json"
        sample_id = ""
        if metadata_path.exists():
            try:
                sample_id = str(json.loads(metadata_path.read_text(encoding="utf-8")).get("sample_id", ""))
            except json.JSONDecodeError:
                sample_id = ""
        if sample_id in values:
            filtered.append(job)
    return filtered


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _missing_momentum_inputs(job: MomentumJob) -> list[str]:
    return [name for name in EXPECTED_MOMENTUM_INPUTS if not (job.simulation_dir / name).exists()]


def _candidate_touchstones(job_json: Path, job_data: dict) -> list[str]:
    expected = job_data.get("expected_outputs", {}).get("touchstone")
    roots = [
        job_json.parent / "ads_results",
        Path(job_data.get("simulation_dir", job_json.parent / "ads_simulation")),
        job_json.parent,
    ]
    paths: list[Path] = []
    if expected:
        for root in roots:
            paths.append(root / expected)
    for root in roots:
        if root.exists():
            paths.extend(sorted(root.rglob("*.s*p")))
    unique: list[str] = []
    seen: set[Path] = set()
    for path in paths:
        resolved = path.resolve()
        if resolved in seen or not resolved.exists():
            continue
        seen.add(resolved)
        unique.append(str(resolved))
    return unique


def run_momentum_batch(
    dataset_dir: Path,
    ads_root: Path | None = None,
    limit: int | None = None,
    timeout_s: int | None = None,
    max_threads: int | None = None,
    parallel_jobs: int = 1,
    skip_missing_inputs: bool = True,
    only_failed: bool = False,
    include_never_run: bool = False,
    design_glob: str | None = None,
    filter_csv: Path | None = None,
    filter_key: str = "auto",
    start_index: int | None = None,
    reverse: bool = False,
    sparse_frequency_points: int | None = None,
) -> list[dict]:
    if parallel_jobs < 1:
        raise ValueError("parallel_jobs must be >= 1.")

    jobs = find_job_manifests(dataset_dir, design_glob=design_glob)
    jobs = filter_jobs_from_csv(jobs, filter_csv, filter_key=filter_key)
    jobs = order_jobs(jobs, start_index=start_index, reverse=reverse)
    jobs = filter_jobs_for_rerun(jobs, only_failed=only_failed, include_never_run=include_never_run)
    if limit is not None:
        jobs = jobs[:limit]
    if not jobs:
        if only_failed:
            return []
        suffix = f" matching {design_glob!r}" if design_glob else ""
        raise FileNotFoundError(f"No ads_job.json files found under {Path(dataset_dir).resolve() / 'designs'}{suffix}")

    install = ADSInstall.detect(ads_root)
    results: list[dict] = [{} for _ in jobs]

    def run_one(index: int, job_json: Path) -> tuple[int, dict]:
        job_data = _load_job(job_json)
        sparse_frequency = _apply_sparse_frequency_points(job_json, job_data, sparse_frequency_points)
        momentum_job = MomentumJob.from_json(job_json)
        missing = _missing_momentum_inputs(momentum_job)
        if missing and skip_missing_inputs:
            payload = {
                "status": "skipped_missing_momentum_inputs",
                "ok": False,
                "job_json": str(job_json),
                "missing_files": missing,
                "simulation_dir": str(momentum_job.simulation_dir.resolve()),
                "sparse_frequency": sparse_frequency,
                "touchstone_files": [],
            }
        else:
            result = run_momentum_job(momentum_job, install=install, timeout_s=timeout_s, max_threads=max_threads)
            payload = result.as_dict() | {
                "status": "momentum_run_complete" if result.ok else "momentum_run_failed",
                "job_json": str(job_json),
                "missing_files": missing,
                "max_threads": max_threads,
                "parallel_jobs": parallel_jobs,
                "sparse_frequency": sparse_frequency,
                "touchstone_files": _candidate_touchstones(job_json, job_data),
            }
        _write_json(job_json.parent / "ads_momentum_run_status.json", payload)
        return index, payload

    if parallel_jobs == 1 or len(jobs) <= 1:
        for index, job_json in enumerate(jobs):
            completed_index, payload = run_one(index, job_json)
            results[completed_index] = payload
    else:
        with ThreadPoolExecutor(max_workers=parallel_jobs) as executor:
            futures = [executor.submit(run_one, index, job_json) for index, job_json in enumerate(jobs)]
            for future in as_completed(futures):
                completed_index, payload = future.result()
                results[completed_index] = payload
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run adsMomWrapper for every completed Momentum input directory.")
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--ads-root", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--design-glob", default=None, help="Only run design directories matching this glob.")
    parser.add_argument("--filter-csv", type=Path, default=None, help="Only run designs listed in this CSV.")
    parser.add_argument("--filter-key", default="auto", help="CSV column to match: auto, design_id, or sample_id.")
    parser.add_argument("--start-index", type=int, default=None, help="Start from this index in sorted design order.")
    parser.add_argument("--reverse", action="store_true", help="Run designs in reverse sorted order.")
    parser.add_argument(
        "--sparse-frequency-points",
        type=int,
        default=None,
        help="Rewrite proj.sti to this many uniformly spaced solve points before Momentum; collection interpolates back to frequency_plan.points.",
    )
    parser.add_argument("--timeout-s", type=int, default=None)
    parser.add_argument("--max-threads", type=int, default=None)
    parser.add_argument(
        "--parallel-jobs",
        type=int,
        default=1,
        help="Number of independent adsMomWrapper jobs to run concurrently.",
    )
    parser.add_argument(
        "--only-failed",
        action="store_true",
        help="Run only jobs whose previous ads_momentum_run_status.json is not a completed ok run.",
    )
    parser.add_argument(
        "--include-never-run",
        action="store_true",
        help="With --only-failed, also include ads_job.json files that do not have a prior run-status file.",
    )
    parser.add_argument(
        "--run-even-if-inputs-missing",
        action="store_true",
        help="Invoke adsMomWrapper even when required proj.* files are absent.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results = run_momentum_batch(
        args.dataset_dir,
        ads_root=args.ads_root,
        limit=args.limit,
        timeout_s=args.timeout_s,
        max_threads=args.max_threads,
        parallel_jobs=args.parallel_jobs,
        skip_missing_inputs=not args.run_even_if_inputs_missing,
        only_failed=args.only_failed,
        include_never_run=args.include_never_run,
        design_glob=args.design_glob,
        filter_csv=args.filter_csv,
        filter_key=args.filter_key,
        start_index=args.start_index,
        reverse=args.reverse,
        sparse_frequency_points=args.sparse_frequency_points,
    )
    ok = all(result.get("ok") for result in results)
    print(json.dumps({"count": len(results), "ok": ok, "results": results}, indent=2))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
