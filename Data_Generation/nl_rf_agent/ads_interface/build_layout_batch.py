from __future__ import annotations

import argparse
from fnmatch import fnmatch
import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from .create_layout_from_pixels import create_ads_layout_from_job


def find_job_manifests(dataset_dir: Path, design_glob: str | None = None) -> list[Path]:
    dataset_dir = Path(dataset_dir).resolve()
    jobs = sorted(path.resolve() for path in (dataset_dir / "designs").glob("*/ads_job.json"))
    if design_glob:
        jobs = [path for path in jobs if fnmatch(path.parent.name, design_glob)]
    return jobs


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _json_from_stdout(stdout: str) -> dict:
    text = stdout.strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                pass
    return {"stdout": stdout}


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    root = str(_repo_root())
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = root if not existing else root + os.pathsep + existing
    return env


def _create_layout_subprocess(job: Path, ads_root: Path | None) -> dict:
    command = [sys.executable, "-m", "nl_rf_agent.ads_interface.create_layout_from_pixels", str(job)]
    if ads_root is not None:
        command.extend(["--ads-root", str(ads_root)])
    result = subprocess.run(
        command,
        cwd=str(_repo_root()),
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    payload = _json_from_stdout(result.stdout)
    payload.update(
        {
            "job_json": str(job),
            "returncode": result.returncode,
            "ok": result.returncode == 0,
        }
    )
    if result.stderr.strip():
        payload["stderr"] = result.stderr.strip()
    if result.returncode != 0:
        payload.setdefault("status", "layout_failed")
    return payload


def build_layouts(
    dataset_dir: Path,
    ads_root: Path | None = None,
    limit: int | None = None,
    parallel_jobs: int = 1,
    design_glob: str | None = None,
) -> list[dict]:
    if parallel_jobs < 1:
        raise ValueError("parallel_jobs must be >= 1.")

    jobs = find_job_manifests(dataset_dir, design_glob=design_glob)
    if limit is not None:
        jobs = jobs[:limit]
    if not jobs:
        suffix = f" matching {design_glob!r}" if design_glob else ""
        raise FileNotFoundError(f"No ads_job.json files found under {dataset_dir / 'designs'}{suffix}")

    results: list[dict] = [{} for _ in jobs]
    if parallel_jobs == 1 or len(jobs) <= 1:
        for index, job in enumerate(jobs):
            result = create_ads_layout_from_job(job, ads_root=ads_root)
            result["ok"] = True
            result["job_json"] = str(job)
            results[index] = result
    else:
        with ThreadPoolExecutor(max_workers=parallel_jobs) as executor:
            futures = {
                executor.submit(_create_layout_subprocess, job, ads_root): index for index, job in enumerate(jobs)
            }
            for future in as_completed(futures):
                results[futures[future]] = future.result()
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create ADS layouts for every ads_job.json in a dataset.")
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--ads-root", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--design-glob", default=None, help="Only process design directories matching this glob.")
    parser.add_argument(
        "--parallel-jobs",
        type=int,
        default=1,
        help="Number of independent ADS Python layout-builder processes to run concurrently.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results = build_layouts(
        args.dataset_dir,
        ads_root=args.ads_root,
        limit=args.limit,
        parallel_jobs=args.parallel_jobs,
        design_glob=args.design_glob,
    )
    ok = all(result.get("ok", True) for result in results)
    print(json.dumps({"count": len(results), "ok": ok, "results": results}, indent=2))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
