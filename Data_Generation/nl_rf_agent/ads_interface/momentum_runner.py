from __future__ import annotations

import argparse
import json
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from .ads_config import ADSInstall


@dataclass(frozen=True)
class MomentumJob:
    simulation_dir: Path
    project_name: str = "proj"
    ds_name: str | None = None
    ds_dir: Path | None = None
    obj_mode: str = "MW"

    @classmethod
    def from_json(cls, path: Path) -> "MomentumJob":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            simulation_dir=Path(data.get("simulation_dir", path.parent / "ads_simulation")),
            project_name=data.get("project_name", "proj"),
            ds_name=data.get("design_id"),
            ds_dir=Path(data["simulation_dir"]).parent / "ads_results" if data.get("simulation_dir") else None,
            obj_mode=data.get("obj_mode", "MW"),
        )


@dataclass(frozen=True)
class MomentumResult:
    command: list[str]
    cwd: str
    returncode: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    def as_dict(self) -> dict:
        return asdict(self) | {"ok": self.ok}


def _clear_stale_momentum_reports(simulation_dir: Path, project_name: str) -> list[str]:
    """Remove stale ADS report logs that are rewritten/appended by adsMomWrapper."""

    removed: list[str] = []
    for suffix in (".log", ".mrp"):
        path = simulation_dir / f"{project_name}{suffix}"
        if path.exists():
            path.unlink()
            removed.append(path.name)
    return removed


def set_momentum_max_threads(simulation_dir: Path, project_name: str, max_threads: int) -> bool:
    """Set the Momentum solver thread cap in proj.opt."""

    if max_threads < 1:
        raise ValueError("max_threads must be >= 1.")
    opt_path = simulation_dir / f"{project_name}.opt"
    if not opt_path.exists():
        raise FileNotFoundError(f"Momentum options file does not exist: {opt_path}")

    text = opt_path.read_text(encoding="utf-8")
    replacement = f"maxThreads {int(max_threads)};"
    updated, count = re.subn(r"(?m)^maxThreads\s+\d+\s*;", replacement, text, count=1)
    if count == 0:
        updated = text.rstrip() + "\n" + replacement + "\n"
    if updated != text:
        opt_path.write_text(updated, encoding="utf-8")
        return True
    return False


def run_momentum_job(
    job: MomentumJob,
    install: ADSInstall | None = None,
    timeout_s: int | None = None,
    max_threads: int | None = None,
) -> MomentumResult:
    install = install or ADSInstall.detect()
    if not job.simulation_dir.exists():
        raise FileNotFoundError(f"Momentum simulation directory does not exist: {job.simulation_dir}")

    if max_threads is not None:
        set_momentum_max_threads(job.simulation_dir, job.project_name, max_threads)
    _clear_stale_momentum_reports(job.simulation_dir, job.project_name)

    command = [str(install.momentum_wrapper), "-O", "-3D", f"--objMode={job.obj_mode}"]
    if job.ds_name:
        command.append(f"--dsName={job.ds_name}")
    if job.ds_dir:
        job.ds_dir.mkdir(parents=True, exist_ok=True)
        command.append(f"--dsDir={job.ds_dir}")
    command.extend([job.project_name, job.project_name])

    try:
        result = subprocess.run(
            command,
            cwd=str(job.simulation_dir),
            env=install.environment(),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return MomentumResult(
            command=command,
            cwd=str(job.simulation_dir.resolve()),
            returncode=-9,
            stdout=exc.stdout or "",
            stderr=(exc.stderr or "") + f"\nMomentum run timed out after {timeout_s} seconds.",
        )
    return MomentumResult(
        command=command,
        cwd=str(job.simulation_dir.resolve()),
        returncode=result.returncode,
        stdout=result.stdout,
        stderr=result.stderr,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run an existing ADS Momentum simulation-input directory.")
    parser.add_argument("job_json", type=Path)
    parser.add_argument("--ads-root", type=Path, default=None)
    parser.add_argument("--timeout-s", type=int, default=None)
    parser.add_argument("--max-threads", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    install = ADSInstall.detect(args.ads_root)
    job = MomentumJob.from_json(args.job_json)
    result = run_momentum_job(job, install, timeout_s=args.timeout_s, max_threads=args.max_threads)
    print(json.dumps(result.as_dict(), indent=2))
    return 0 if result.ok else result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
