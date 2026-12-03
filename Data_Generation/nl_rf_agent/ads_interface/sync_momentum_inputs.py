from __future__ import annotations

import argparse
import json
from pathlib import Path

from .build_layout_batch import find_job_manifests
from .momentum_setup import (
    EXPECTED_MOMENTUM_INPUTS,
    MomentumSetupResult,
    _ads_internal_momentum_dir,
    _copy_internal_momentum_outputs,
    _em_setup_view_name,
    _load_job,
    _momentum_files,
    _repair_momentum_port_layers,
    _substrate_ads_name,
    _write_explicit_point_stimulus,
)


def sync_momentum_inputs(dataset_dir: Path, limit: int | None = None) -> list[dict]:
    jobs = find_job_manifests(dataset_dir)
    if limit is not None:
        jobs = jobs[:limit]
    if not jobs:
        raise FileNotFoundError(f"No ads_job.json files found under {Path(dataset_dir).resolve() / 'designs'}")

    results: list[dict] = []
    for job_json in jobs:
        job = _load_job(job_json)
        workspace_dir = Path(job["workspace_dir"]).resolve()
        library_name = job["library"]
        cell_name = job["cell"]
        layout_view = job.get("layout_view", "layout")
        em_setup_view = _em_setup_view_name(job)
        project_name = job.get("project_name", "proj")
        simulation_dir = Path(job.get("simulation_dir", job_json.parent / "ads_simulation")).resolve()
        internal_dir = _ads_internal_momentum_dir(workspace_dir, library_name, cell_name, layout_view, em_setup_view)
        internal_repaired = _repair_momentum_port_layers(internal_dir, project_name)
        copied = _copy_internal_momentum_outputs(
            workspace_dir=workspace_dir,
            library_name=library_name,
            cell_name=cell_name,
            layout_view=layout_view,
            em_setup_view=em_setup_view,
            simulation_dir=simulation_dir,
            project_name=project_name,
        )
        stimulus_note = "explicit_point_stimulus=skipped"
        stim_path = simulation_dir / f"{project_name}.sti"
        if stim_path.exists() and job.get("frequency_plan"):
            _write_explicit_point_stimulus(stim_path, job["frequency_plan"])
            stimulus_note = "explicit_point_stimulus=written"
        repaired = _repair_momentum_port_layers(simulation_dir, project_name)
        repaired_all = sorted(set(internal_repaired + repaired))
        repair_note = "port_layers_repaired=" + (",".join(repaired_all) if repaired_all else "none")
        files = _momentum_files(simulation_dir, project_name)
        missing = [name for name in EXPECTED_MOMENTUM_INPUTS if name not in files]
        result = MomentumSetupResult(
            status="momentum_inputs_created" if not missing else "momentum_inputs_incomplete",
            workspace_dir=str(workspace_dir),
            library=library_name,
            cell=cell_name,
            layout_view=layout_view,
            em_setup_view=em_setup_view,
            substrate_name=_substrate_ads_name(job),
            simulation_dir=str(simulation_dir),
            project_name=project_name,
            files_written=files,
            missing_files=missing,
            ael_result=f"synced_from_ads_internal_workspace; copied={','.join(copied)}; {stimulus_note}; {repair_note}",
        )
        payload = result.as_dict()
        (job_json.parent / "ads_momentum_setup_status.json").write_text(
            json.dumps(payload, indent=2) + "\n",
            encoding="utf-8",
        )
        results.append(payload | {"job_json": str(job_json)})
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Copy ADS internal Momentum proj.* files into dataset simulation dirs.")
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--limit", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results = sync_momentum_inputs(args.dataset_dir, limit=args.limit)
    ok = all(result.get("ok") for result in results)
    print(json.dumps({"count": len(results), "ok": ok, "results": results}, indent=2))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
