from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys

from .build_layout_batch import find_job_manifests
from .momentum_setup import DEFAULT_ADS_MACRO_TIMEOUT_S, DEFAULT_EM_SETUP_VIEW, write_momentum_inputs_from_job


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


def _build_momentum_inputs_subprocess(
    job: Path,
    ads_root: Path | None,
    *,
    force_clean: bool,
    explicit_point_stimulus: bool,
    ads_macro_timeout_s: int,
) -> dict:
    command = [sys.executable, "-m", "nl_rf_agent.ads_interface.momentum_setup", str(job)]
    if ads_root is not None:
        command.extend(["--ads-root", str(ads_root)])
    if not force_clean:
        command.append("--no-clean")
    if not explicit_point_stimulus:
        command.append("--adaptive-stimulus")
    command.extend(["--ads-macro-timeout-s", str(ads_macro_timeout_s)])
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
            "ok": result.returncode == 0 and bool(payload.get("ok", False)),
        }
    )
    if result.stderr.strip():
        payload["stderr"] = result.stderr.strip()
    if result.returncode != 0:
        payload.setdefault("status", "momentum_inputs_failed")
    return payload


def build_momentum_inputs(
    dataset_dir: Path,
    ads_root: Path | None = None,
    limit: int | None = None,
    *,
    force_clean: bool = True,
    explicit_point_stimulus: bool = True,
    ads_macro_timeout_s: int = DEFAULT_ADS_MACRO_TIMEOUT_S,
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
        raise FileNotFoundError(f"No ads_job.json files found under {Path(dataset_dir).resolve() / 'designs'}{suffix}")

    results: list[dict] = [{} for _ in jobs]
    if parallel_jobs == 1 or len(jobs) <= 1:
        for index, job in enumerate(jobs):
            result = write_momentum_inputs_from_job(
                job,
                ads_root=ads_root,
                force_clean=force_clean,
                explicit_point_stimulus=explicit_point_stimulus,
                ads_macro_timeout_s=ads_macro_timeout_s,
            )
            payload = result.as_dict()
            payload["job_json"] = str(job)
            results[index] = payload
    else:
        with ThreadPoolExecutor(max_workers=parallel_jobs) as executor:
            futures = {
                executor.submit(
                    _build_momentum_inputs_subprocess,
                    job,
                    ads_root,
                    force_clean=force_clean,
                    explicit_point_stimulus=explicit_point_stimulus,
                    ads_macro_timeout_s=ads_macro_timeout_s,
                ): index
                for index, job in enumerate(jobs)
            }
            for future in as_completed(futures):
                results[futures[future]] = future.result()
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create ADS Momentum proj.* input files for every dataset job.")
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--ads-root", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--design-glob", default=None, help="Only process design directories matching this glob.")
    parser.add_argument("--no-clean", action="store_true", help="Do not remove existing proj* files first.")
    parser.add_argument("--ads-macro-timeout-s", type=int, default=DEFAULT_ADS_MACRO_TIMEOUT_S)
    parser.add_argument(
        "--parallel-jobs",
        type=int,
        default=1,
        help="Number of independent ADS Python/Macro input-builder jobs to run concurrently.",
    )
    parser.set_defaults(default_em_setup_view=DEFAULT_EM_SETUP_VIEW)
    parser.add_argument(
        "--adaptive-stimulus",
        action="store_true",
        help="Keep ADS' adaptive stimulus plan instead of replacing proj.sti with explicit points.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results = build_momentum_inputs(
        args.dataset_dir,
        ads_root=args.ads_root,
        limit=args.limit,
        force_clean=not args.no_clean,
        explicit_point_stimulus=not args.adaptive_stimulus,
        ads_macro_timeout_s=args.ads_macro_timeout_s,
        parallel_jobs=args.parallel_jobs,
        design_glob=args.design_glob,
    )
    ok = all(result["ok"] for result in results)
    print(json.dumps({"count": len(results), "ok": ok, "results": results}, indent=2))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
