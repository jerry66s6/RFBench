from __future__ import annotations

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

from .build_layout_batch import find_job_manifests
from .momentum_setup import EXPECTED_MOMENTUM_INPUTS


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _xml(value: object) -> str:
    return escape(str(value), {'"': "&quot;"})


def _fmt(value: float) -> str:
    text = f"{float(value):.9f}".rstrip("0").rstrip(".")
    return text if text and text != "-0" else "0"


def _ads_path(path: Path | str) -> str:
    return str(path).replace("\\", "/")


def _write_ltd(path: Path, substrate: dict) -> None:
    er = float(substrate.get("er", 3.55))
    loss = float(substrate.get("loss_tangent", 0.0027))
    height_m = float(substrate.get("height_mm", 0.508)) / 1000.0
    copper_m = float(substrate.get("copper_thickness_um", 35.0)) * 1e-6
    text = f"""TECHFORMAT=V2

UNITS
  DISTANCE=METRE
  CONDUCTIVITY=SIEMENS/M
  RESISTIVITY=OHM.CM
  RESISTANCE=OHM/SQ
  PERMITTIVITY=RELATIVETOVACUUM
  PERMEABILITY=RELATIVETOVACUUM
  FREQUENCY=HZ
  TEMPERATURE=CELSIUS
END_UNITS

BEGIN_MATERIAL
  MATERIAL Copper CONDUCTIVITY=5.8e7 IMAG_CONDUCTIVITY=0 PERMEABILITY=1
  MATERIAL Rogers_RO4003C PERMITTIVITY={er:g} LOSSTANGENT={loss:g} PERMEABILITY=1 DJORDJEVIC LOWFREQ=1000 VALUEFREQ=10000000000 HIGHFREQ=1000000000000
END_MATERIAL

BEGIN_OPERATION
  OPERATION OperationSHEET SHEET
  OPERATION OperationThickness_cond EXPAND={copper_m:g} UP
  OPERATION OperationDRILL DRILL
END_OPERATION

BEGIN_MASK
  MASK 1 Name=cond PRECEDENCE=0 COLOR="ee6a50" MATERIAL=Copper OPERATION=OperationThickness_cond
END_MASK

BEGIN_STACK
  TOP OPEN MATERIAL=AIR
  INTERFACE Name=__Interface1      MASK={{cond}}
  LAYER     Name=__SubstrateLayer1 HEIGHT={height_m:g} MATERIAL=Rogers_RO4003C
  BOTTOM COVERED MATERIAL=PERFECT_CONDUCTOR
END_STACK

"""
    _write_text(path, text)


def _write_sti(path: Path, frequency_plan: dict) -> None:
    start = float(frequency_plan["start_Hz"]) / 1e9
    stop = float(frequency_plan["stop_Hz"]) / 1e9
    points = int(frequency_plan.get("points", 201))
    if points <= 1:
        values = [start]
    else:
        step = (stop - start) / float(points - 1)
        values = [start + idx * step for idx in range(points)]
    _write_text(path, "".join(f"PT {value:.12g};\n" for value in values))


def _write_opt(path: Path, *, design_id: str, results_dir: Path, max_threads: int = 32) -> None:
    text = f"""simulationMode 1;
simulationTemperature 298.15;
maxThreads {int(max_threads)};
logFile "proj.log";
mesh_reduction ON;
no_cells_per_wavelength 20;
edgemesh_borderwidth AUTO;
mesh_convergence_plot OFF;
save_fields_for nofrequencies;
drcLogging ON;
drcLayer 255;
overlapextraction ON;
gppSimplifyAbsTol 0.01 LAMBDA;
gppSimplifyRelTol 0.082;
gppMinFeatureSize -0.5;
modelTypeStrip 3;
modelTypeVia 2;
SAVECURRENTSINFILE 0;
SPARAM_OUTPUTFORMAT SMATRIXIO;
DS_DIR "{_ads_path(results_dir)}";
DS_NAME "{design_id}";
REUSEPREVIOUSRESULTS OFF;
INCLUDEPORTSOLVER ON;
matrixSolver 0;
"""
    _write_text(path, text)


def _rect_line(rect: dict) -> str:
    x0 = float(rect["x0_mm"])
    x1 = float(rect["x1_mm"])
    y0 = float(rect["y0_mm"])
    y1 = float(rect["y1_mm"])
    return (
        "ADD P1 :W0.000000  "
        f"{_fmt(x0)},{_fmt(y0)} {_fmt(x1)},{_fmt(y0)} {_fmt(x1)},{_fmt(y1)} {_fmt(x0)},{_fmt(y1)};"
    )


def _write_proj_a(path: Path, job: dict) -> None:
    geom = job["geometry"]
    lines = ["UNITS MM,1000;", "EDIT proj;"]
    for rect in geom.get("feed_rectangles", []):
        lines.append(_rect_line(rect))
    for rect in geom.get("pixel_rectangles", []):
        lines.append(_rect_line(rect))
    lines.append("SAVE;")
    _write_text(path, "\n".join(lines) + "\n")


def _write_prt(path: Path, ports: list[dict]) -> None:
    port_items = []
    for port in ports:
        name = _xml(port["name"])
        num = int(port["port"])
        port_items.append(
            f"""    <port id="{num}">
      <name>{name}</name>
      <plus_pin>{name}</plus_pin>
      <impedance>
        <real>50</real>
        <imag>0</imag>
      </impedance>
      <calibration_group_ref ref="1" />
    </port>"""
        )
    text = f"""<?xml version="1.0" encoding="UTF-8"?>
<port_setup version="1.3">
  <calibration_group_list>
    <calibration_group id="1">
      <type>Auto</type>
      <auto_split>true</auto_split>
    </calibration_group>
  </calibration_group_list>
  <port_list>
{chr(10).join(port_items)}
  </port_list>
</port_setup>
"""
    _write_text(path, text)


def _write_pin(path: Path, ports: list[dict]) -> None:
    pins = []
    for port in ports:
        name = _xml(port["name"])
        x_m = float(port["x_mm"]) / 1000.0
        y_m = float(port["y_mm"]) / 1000.0
        pins.append(
            f"""  <pin>
    <name>{name}</name>
    <net>signal</net>
    <layout>
      <shape>
        <layer>1</layer>
        <purpose>-1</purpose>
        <point>
          <x>{x_m:g}</x>
          <y>{y_m:g}</y>
        </point>
      </shape>
    </layout>
  </pin>"""
        )
    text = f"""<?xml version="1.0" encoding="UTF-8"?>
<pin_list version="1.0">
  <!-- note: all coordinates are in meter -->
{chr(10).join(pins)}
</pin_list>
"""
    _write_text(path, text)


def _write_cfg(path: Path, workspace_dir: Path) -> None:
    text = f"""user     = {_ads_path(workspace_dir)}
site     = ~/
supplied = ^/
"""
    _write_text(path, text)


def _write_optional_state_files(simulation_dir: Path, job: dict) -> None:
    _write_text(simulation_dir / "momentum.cfg", "")
    _write_text(simulation_dir / "proj.params", "# Direct staged Momentum inputs for validation dataset\n")
    _write_text(simulation_dir / "proj.plan", "")
    state = {
        "status": "direct_momentum_inputs_staged",
        "design_id": job.get("design_id"),
        "note": "This directory was generated directly from ads_job.json without ADS DE API playback.",
    }
    _write_json(simulation_dir / "direct_stage_manifest.json", state)


def stage_one(job_json: Path, *, force_clean: bool = True, max_threads: int = 32) -> dict:
    job_json = Path(job_json).resolve()
    job = _read_json(job_json)
    design_id = str(job.get("design_id", job_json.parent.name))
    project_name = str(job.get("project_name", "proj"))
    simulation_dir = Path(job.get("simulation_dir", job_json.parent / "ads_simulation")).resolve()
    workspace_dir = Path(job.get("workspace_dir", job_json.parent / "ads_workspace")).resolve()
    results_dir = job_json.parent / "ads_results"
    if force_clean and simulation_dir.exists():
        for path in simulation_dir.glob(f"{project_name}*"):
            if path.is_file():
                path.unlink()
    simulation_dir.mkdir(parents=True, exist_ok=True)
    workspace_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    _write_ltd(simulation_dir / f"{project_name}.ltd", job.get("substrate", {}))
    _write_sti(simulation_dir / f"{project_name}.sti", job["frequency_plan"])
    _write_opt(simulation_dir / f"{project_name}.opt", design_id=design_id, results_dir=results_dir, max_threads=max_threads)
    _write_proj_a(simulation_dir / f"{project_name}_a", job)
    _write_prt(simulation_dir / f"{project_name}.prt", job["geometry"]["port_locations"])
    _write_pin(simulation_dir / f"{project_name}.pin", job["geometry"]["port_locations"])
    _write_cfg(simulation_dir / f"{project_name}.cfg", workspace_dir)
    _write_optional_state_files(simulation_dir, job)

    files = sorted(path.name for path in simulation_dir.glob(f"{project_name}*") if path.is_file())
    missing = [name for name in EXPECTED_MOMENTUM_INPUTS if name not in files]
    result = {
        "status": "momentum_inputs_created" if not missing else "momentum_inputs_incomplete",
        "ok": not missing,
        "direct_staged": True,
        "workspace_dir": str(workspace_dir),
        "library": job.get("library", ""),
        "cell": job.get("cell", design_id),
        "layout_view": job.get("layout_view", "layout"),
        "em_setup_view": job.get("em_setup", "momentum_coarse"),
        "substrate_name": job.get("substrate", {}).get("ads_substrate_name", "ro4003c_0p508mm"),
        "simulation_dir": str(simulation_dir),
        "project_name": project_name,
        "files_written": files,
        "missing_files": missing,
        "ael_result": "Direct-staged from ads_job.json because ADS Design Environment API was unavailable.",
    }
    _write_json(job_json.parent / "ads_momentum_setup_status.json", result)
    _write_json(job_json.parent / "ads_direct_stage_status.json", result)
    return result | {"job_json": str(job_json)}


def stage_dataset(
    dataset_dir: Path,
    *,
    design_glob: str | None = None,
    limit: int | None = None,
    force_clean: bool = True,
    max_threads: int = 32,
) -> list[dict]:
    jobs = find_job_manifests(dataset_dir, design_glob=design_glob)
    if limit is not None:
        jobs = jobs[:limit]
    if not jobs:
        suffix = f" matching {design_glob!r}" if design_glob else ""
        raise FileNotFoundError(f"No ads_job.json files found under {Path(dataset_dir).resolve() / 'designs'}{suffix}")
    return [stage_one(job, force_clean=force_clean, max_threads=max_threads) for job in jobs]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Directly stage standard RO4003C two-port Momentum proj.* inputs from ads_job.json manifests."
    )
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--design-glob", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-clean", action="store_true")
    parser.add_argument("--max-threads", type=int, default=32)
    parser.add_argument("--summary-only", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results = stage_dataset(
        args.dataset_dir,
        design_glob=args.design_glob,
        limit=args.limit,
        force_clean=not args.no_clean,
        max_threads=args.max_threads,
    )
    ok = all(result.get("ok") for result in results)
    payload: dict[str, object] = {"count": len(results), "ok": ok}
    if not args.summary_only:
        payload["results"] = results
    print(json.dumps(payload, indent=2))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
