from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from nl_rf_agent.ads_interface.ads_config import ADSInstall, verify_momentum
from nl_rf_agent.ads_interface.build_layout_batch import build_layouts, find_job_manifests
from nl_rf_agent.ads_interface.build_momentum_inputs_batch import build_momentum_inputs
from nl_rf_agent.ads_interface.momentum_setup import DEFAULT_ADS_MACRO_TIMEOUT_S
from nl_rf_agent.ads_interface.run_momentum_batch import run_momentum_batch

from .collect_ads_results import collect_ads_results
from .generate_designs import DEFAULT_CONFIG, generate_dataset


ALL_STEPS = ("verify", "designs", "layouts", "inputs", "simulate", "collect")


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _write_status(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _parse_steps(text: str) -> list[str]:
    if text.lower() == "all":
        return list(ALL_STEPS)
    steps = [step.strip().lower() for step in text.split(",") if step.strip()]
    unknown = [step for step in steps if step not in ALL_STEPS]
    if unknown:
        raise ValueError(f"Unknown pipeline step(s): {', '.join(unknown)}. Valid steps: {', '.join(ALL_STEPS)}")
    return steps


def _count_ok(results: list[dict]) -> int:
    return sum(1 for result in results if bool(result.get("ok")))


def _count_status(results: list[dict], status: str) -> int:
    return sum(1 for result in results if result.get("status") == status)


def _existing_design_count(out_dir: Path) -> int:
    designs_dir = out_dir / "designs"
    if not designs_dir.exists():
        return 0
    return sum(1 for path in designs_dir.iterdir() if (path / "ads_job.json").exists())


def run_pipeline(
    *,
    config: Path,
    out: Path,
    count: int,
    seed: int,
    ads_root: Path | None,
    steps: list[str],
    limit: int | None,
    regenerate_designs: bool,
    balance_distributions: bool,
    ads_macro_timeout_s: int,
    momentum_timeout_s: int | None,
    momentum_max_threads: int | None,
    momentum_parallel_jobs: int,
    layout_parallel_jobs: int,
    input_parallel_jobs: int,
    adaptive_stimulus: bool,
    no_clean: bool,
) -> dict[str, Any]:
    out = out.resolve()
    status_path = out / "dataset_pipeline_status.json"
    out.mkdir(parents=True, exist_ok=True)
    status: dict[str, Any] = {
        "status": "running",
        "started_utc": _utc_now(),
        "updated_utc": _utc_now(),
        "dataset_dir": str(out),
        "config": str(config.resolve()),
        "steps_requested": steps,
        "step_results": {},
    }
    _write_status(status_path, status)

    if "verify" in steps:
        install = ADSInstall.detect(ads_root)
        verify = {"ads_install": install.as_dict()}
        try:
            verify["momentum"] = verify_momentum(install)
            verify["ok"] = bool(verify["momentum"].get("returncode") == 0)
        except Exception as exc:
            verify["ok"] = False
            verify["error"] = str(exc)
        status["step_results"]["verify"] = verify
        status["updated_utc"] = _utc_now()
        _write_status(status_path, status)

    if "designs" in steps:
        existing = _existing_design_count(out)
        if existing and not regenerate_designs:
            result = {
                "status": "skipped_existing_designs",
                "ok": True,
                "existing_count": existing,
                "note": "Use --regenerate-designs with a fresh output directory if you want new geometry manifests.",
            }
        else:
            result = asdict(generate_dataset(config, out, count, seed, balance_distributions)) | {"ok": True}
        status["step_results"]["designs"] = result
        status["updated_utc"] = _utc_now()
        _write_status(status_path, status)

    if "layouts" in steps:
        results = build_layouts(out, ads_root=ads_root, limit=limit, parallel_jobs=layout_parallel_jobs)
        ok_count = _count_ok(results)
        status["step_results"]["layouts"] = {
            "status": "complete" if ok_count == len(results) else "incomplete",
            "ok": ok_count == len(results),
            "count": len(results),
            "ok_count": ok_count,
            "parallel_jobs": layout_parallel_jobs,
            "results": results,
        }
        status["updated_utc"] = _utc_now()
        _write_status(status_path, status)

    if "inputs" in steps:
        results = build_momentum_inputs(
            out,
            ads_root=ads_root,
            limit=limit,
            force_clean=not no_clean,
            explicit_point_stimulus=not adaptive_stimulus,
            ads_macro_timeout_s=ads_macro_timeout_s,
            parallel_jobs=input_parallel_jobs,
        )
        ok_count = _count_ok(results)
        status["step_results"]["inputs"] = {
            "status": "complete" if ok_count == len(results) else "incomplete",
            "ok": ok_count == len(results),
            "count": len(results),
            "ok_count": ok_count,
            "incomplete_count": len(results) - ok_count,
            "parallel_jobs": input_parallel_jobs,
            "results": results,
        }
        status["updated_utc"] = _utc_now()
        _write_status(status_path, status)

    if "simulate" in steps:
        results = run_momentum_batch(
            out,
            ads_root=ads_root,
            limit=limit,
            timeout_s=momentum_timeout_s,
            max_threads=momentum_max_threads,
            parallel_jobs=momentum_parallel_jobs,
        )
        ok_count = _count_ok(results)
        status["step_results"]["simulate"] = {
            "status": "complete" if ok_count == len(results) else "incomplete",
            "ok": ok_count == len(results),
            "count": len(results),
            "ok_count": ok_count,
            "skipped_missing_inputs_count": _count_status(results, "skipped_missing_momentum_inputs"),
            "results": results,
        }
        status["updated_utc"] = _utc_now()
        _write_status(status_path, status)

    if "collect" in steps:
        results = collect_ads_results(out, limit=limit)
        collected = _count_status(results, "sparameters_collected")
        status["step_results"]["collect"] = {
            "status": "complete" if collected == len(results) else "incomplete",
            "ok": collected == len(results),
            "count": len(results),
            "collected_count": collected,
            "results": results,
        }
        status["updated_utc"] = _utc_now()
        _write_status(status_path, status)

    job_count = len(find_job_manifests(out)) if (out / "designs").exists() else 0
    failed_steps = [
        name
        for name, result in status.get("step_results", {}).items()
        if isinstance(result, dict) and result.get("ok") is False
    ]
    status["status"] = "complete" if not failed_steps else "complete_with_incomplete_steps"
    status["failed_steps"] = failed_steps
    status["completed_utc"] = _utc_now()
    status["updated_utc"] = status["completed_utc"]
    status["design_job_count"] = job_count
    status["status_path"] = str(status_path)
    _write_status(status_path, status)
    return status


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate and simulate a RO4003C pixel RF dataset through ADS Momentum.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=Path("datasets/pixel_ro4003c_2port_v1"))
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--ads-root", type=Path, default=None)
    parser.add_argument("--steps", default="all", help=f"Comma-separated steps or all. Valid: {', '.join(ALL_STEPS)}")
    parser.add_argument("--limit", type=int, default=None, help="Limit ADS stages to the first N designs for smoke tests.")
    parser.add_argument("--regenerate-designs", action="store_true")
    parser.add_argument("--balance-distributions", action="store_true")
    parser.add_argument("--ads-macro-timeout-s", type=int, default=DEFAULT_ADS_MACRO_TIMEOUT_S)
    parser.add_argument("--momentum-timeout-s", type=int, default=None)
    parser.add_argument("--momentum-max-threads", type=int, default=None)
    parser.add_argument("--momentum-parallel-jobs", type=int, default=1)
    parser.add_argument("--layout-parallel-jobs", type=int, default=1)
    parser.add_argument("--input-parallel-jobs", type=int, default=1)
    parser.add_argument("--adaptive-stimulus", action="store_true")
    parser.add_argument("--no-clean", action="store_true", help="Do not remove existing proj* files before input generation.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    status = run_pipeline(
        config=args.config,
        out=args.out,
        count=args.count,
        seed=args.seed,
        ads_root=args.ads_root,
        steps=_parse_steps(args.steps),
        limit=args.limit,
        regenerate_designs=args.regenerate_designs,
        balance_distributions=args.balance_distributions,
        ads_macro_timeout_s=args.ads_macro_timeout_s,
        momentum_timeout_s=args.momentum_timeout_s,
        momentum_max_threads=args.momentum_max_threads,
        momentum_parallel_jobs=args.momentum_parallel_jobs,
        layout_parallel_jobs=args.layout_parallel_jobs,
        input_parallel_jobs=args.input_parallel_jobs,
        adaptive_stimulus=args.adaptive_stimulus,
        no_clean=args.no_clean,
    )
    print(json.dumps(status, indent=2, sort_keys=True))
    return 0 if not status.get("failed_steps") else 2


if __name__ == "__main__":
    raise SystemExit(main())
