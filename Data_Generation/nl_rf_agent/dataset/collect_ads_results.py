from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from nl_rf_agent.ads_interface.build_layout_batch import find_job_manifests

from .parse_ads_dataset import read_ads_dataset
from .parse_citifile import read_momentum_citifile
from .parse_touchstone import TouchstoneData, read_touchstone
from .quality_control import evaluate_sparameters


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _touchstone_candidates(job_json: Path, job: dict) -> list[Path]:
    expected = job.get("expected_outputs", {}).get("touchstone")
    roots = [
        job_json.parent / "ads_results",
        Path(job.get("simulation_dir", job_json.parent / "ads_simulation")),
        job_json.parent,
    ]
    candidates: list[Path] = []
    if expected:
        for root in roots:
            candidates.append(root / expected)
    for root in roots:
        if root.exists():
            candidates.extend(sorted(root.rglob("*.s*p")))
    seen: set[Path] = set()
    existing: list[Path] = []
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen or not resolved.exists():
            continue
        seen.add(resolved)
        existing.append(resolved)
    return existing


def _citifile_candidates(job_json: Path, job: dict) -> list[Path]:
    expected = job.get("expected_outputs", {}).get("citifile")
    roots = [
        job_json.parent / "ads_results",
        Path(job.get("simulation_dir", job_json.parent / "ads_simulation")),
        job_json.parent,
    ]
    candidates: list[Path] = []
    if expected:
        for root in roots:
            candidates.append(root / expected)
    for root in roots:
        if root.exists():
            candidates.extend(sorted(root.rglob("*.cti")))
    seen: set[Path] = set()
    existing: list[Path] = []
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen or not resolved.exists():
            continue
        seen.add(resolved)
        existing.append(resolved)
    return existing


def _ads_dataset_candidates(job_json: Path, job: dict) -> list[Path]:
    expected = job.get("expected_outputs", {}).get("dataset")
    roots = [
        job_json.parent / "ads_results",
        Path(job.get("simulation_dir", job_json.parent / "ads_simulation")),
        job_json.parent / "ads_workspace" / "data",
        job_json.parent,
    ]
    candidates: list[Path] = []
    if expected:
        for root in roots:
            candidates.append(root / expected)
    for root in roots:
        if root.exists():
            candidates.extend(sorted(root.rglob("*.ds")))
    seen: set[Path] = set()
    existing: list[Path] = []
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen or not resolved.exists():
            continue
        seen.add(resolved)
        existing.append(resolved)
    return existing


def _write_index(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _target_frequency_grid_hz(job: dict, metadata: dict) -> np.ndarray | None:
    plan = job.get("frequency_plan") or {}
    if {"start_Hz", "stop_Hz"} <= set(plan):
        points = int(plan.get("points", 0) or 0)
        if points > 0:
            return np.linspace(float(plan["start_Hz"]), float(plan["stop_Hz"]), points, dtype=np.float64)
    freq = metadata.get("frequency") or {}
    if {"start_GHz", "stop_GHz"} <= set(freq):
        points = int(freq.get("points", 0) or 0)
        if points > 0:
            return np.linspace(float(freq["start_GHz"]) * 1e9, float(freq["stop_GHz"]) * 1e9, points, dtype=np.float64)
    return None


def _interpolate_to_frequency_grid(data: TouchstoneData, target_hz: np.ndarray | None) -> tuple[TouchstoneData, dict]:
    if target_hz is None or target_hz.size == 0:
        return data, {"applied": False, "reason": "no_target_frequency_grid"}
    source_hz = np.asarray(data.frequency_hz, dtype=np.float64)
    if source_hz.size == target_hz.size and np.allclose(source_hz, target_hz, rtol=0.0, atol=1.0):
        return data, {
            "applied": False,
            "reason": "source_already_matches_target_grid",
            "source_num_frequency_points": int(source_hz.size),
            "target_num_frequency_points": int(target_hz.size),
        }
    if source_hz.size < 2:
        return data, {
            "applied": False,
            "reason": "not_enough_source_points_for_interpolation",
            "source_num_frequency_points": int(source_hz.size),
            "target_num_frequency_points": int(target_hz.size),
        }

    order = np.argsort(source_hz)
    source_hz = source_hz[order]
    source_s = data.s_complex[order]
    source_hz, unique_idx = np.unique(source_hz, return_index=True)
    source_s = source_s[unique_idx]
    span = float(max(abs(target_hz[-1] - target_hz[0]), 1.0))
    tolerance_hz = max(1.0, span * 1e-9)
    if target_hz[0] < source_hz[0] - tolerance_hz or target_hz[-1] > source_hz[-1] + tolerance_hz:
        return data, {
            "applied": False,
            "reason": "target_grid_outside_source_range",
            "source_num_frequency_points": int(source_hz.size),
            "target_num_frequency_points": int(target_hz.size),
            "source_start_Hz": float(source_hz[0]),
            "source_stop_Hz": float(source_hz[-1]),
            "target_start_Hz": float(target_hz[0]),
            "target_stop_Hz": float(target_hz[-1]),
        }

    interpolated = np.empty((target_hz.size, data.n_ports, data.n_ports), dtype=np.complex64)
    for row in range(data.n_ports):
        for col in range(data.n_ports):
            trace = source_s[:, row, col]
            real = np.interp(target_hz, source_hz, trace.real)
            imag = np.interp(target_hz, source_hz, trace.imag)
            interpolated[:, row, col] = real + 1j * imag

    interpolation = {
        "applied": True,
        "method": "linear_real_imag",
        "source_num_frequency_points": int(source_hz.size),
        "target_num_frequency_points": int(target_hz.size),
        "source_start_Hz": float(source_hz[0]),
        "source_stop_Hz": float(source_hz[-1]),
        "target_start_Hz": float(target_hz[0]),
        "target_stop_Hz": float(target_hz[-1]),
    }
    return (
        TouchstoneData(
            path=data.path,
            n_ports=data.n_ports,
            frequency_hz=target_hz.astype(np.float64),
            s_complex=interpolated,
            reference_ohm=data.reference_ohm,
            option_line=f"{data.option_line}; interpolated {source_hz.size}->{target_hz.size} linear_real_imag",
        ),
        interpolation,
    )


def collect_ads_results(dataset_dir: Path, limit: int | None = None) -> list[dict]:
    jobs = find_job_manifests(dataset_dir)
    if limit is not None:
        jobs = jobs[:limit]
    if not jobs:
        raise FileNotFoundError(f"No ads_job.json files found under {Path(dataset_dir).resolve() / 'designs'}")

    rows: list[dict] = []
    results: list[dict] = []
    for job_json in jobs:
        job = _read_json(job_json)
        metadata = _read_json(job_json.parent / "metadata.json")
        setup_status = _read_json(job_json.parent / "ads_momentum_setup_status.json")
        run_status = _read_json(job_json.parent / "ads_momentum_run_status.json")
        touchstone_candidates = _touchstone_candidates(job_json, job)
        citi_candidates = _citifile_candidates(job_json, job)
        ads_dataset_candidates = _ads_dataset_candidates(job_json, job)
        design_id = str(job.get("design_id", job_json.parent.name))
        base_row = {
            "design_id": design_id,
            "metadata_path": str((job_json.parent / "metadata.json").resolve()),
            "setup_status": setup_status.get("status", ""),
            "run_status": run_status.get("status", ""),
            "sim_success": False,
            "source_format": "",
            "touchstone_path": "",
            "citifile_path": "",
            "ads_dataset_path": "",
            "npz_path": "",
            "raw_npz_path": "",
            "qc_path": "",
            "num_frequency_points": "",
            "raw_num_frequency_points": "",
            "interpolated_to_frequency_plan": "",
            "passivity_flag": "",
            "max_singular_value": "",
            "reciprocity_error": "",
            "finite_values": "",
            "min_S11_dB": "",
            "max_S21_dB": "",
            "distribution": metadata.get("distribution", ""),
        }
        if not touchstone_candidates and not citi_candidates and not ads_dataset_candidates:
            payload = base_row | {
                "status": "no_sparameter_file_found",
                "candidate_roots_checked": [
                    str((job_json.parent / "ads_results").resolve()),
                    str(Path(job.get("simulation_dir", job_json.parent / "ads_simulation")).resolve()),
                    str((job_json.parent / "ads_workspace" / "data").resolve()),
                ],
            }
            _write_json(job_json.parent / "ads_result_collect_status.json", payload)
            rows.append(base_row)
            results.append(payload)
            continue

        if touchstone_candidates:
            source_format = "touchstone"
            source_path = touchstone_candidates[0]
        elif citi_candidates:
            source_format = "citifile"
            source_path = citi_candidates[0]
        else:
            source_format = "ads_dataset"
            source_path = ads_dataset_candidates[0]
        try:
            if source_format == "touchstone":
                data = read_touchstone(source_path)
            elif source_format == "citifile":
                data = read_momentum_citifile(source_path)
            else:
                data = read_ads_dataset(source_path)
            raw_data = data
            target_hz = _target_frequency_grid_hz(job, metadata)
            data, interpolation = _interpolate_to_frequency_grid(raw_data, target_hz)
            qc = evaluate_sparameters(data.s_complex)
            npz_path = job_json.parent / "sparameters.npz"
            raw_npz_path = ""
            if interpolation.get("applied"):
                raw_path = job_json.parent / "sparameters_raw.npz"
                np.savez_compressed(
                    raw_path,
                    freq_Hz=raw_data.frequency_hz,
                    s_real=raw_data.s_complex.real.astype(np.float32),
                    s_imag=raw_data.s_complex.imag.astype(np.float32),
                    s_mag_db=raw_data.s_mag_db.astype(np.float32),
                    s_phase_rad=raw_data.s_phase_rad.astype(np.float32),
                )
                raw_npz_path = str(raw_path.resolve())
            np.savez_compressed(
                npz_path,
                freq_Hz=data.frequency_hz,
                s_real=data.s_complex.real.astype(np.float32),
                s_imag=data.s_complex.imag.astype(np.float32),
                s_mag_db=data.s_mag_db.astype(np.float32),
                s_phase_rad=data.s_phase_rad.astype(np.float32),
            )
            qc_payload = data.summary() | qc.as_dict() | {
                "interpolation": interpolation,
                "raw_num_frequency_points": int(raw_data.frequency_hz.size),
                "raw_npz_path": raw_npz_path,
            }
            _write_json(job_json.parent / "sparameter_qc.json", qc_payload)
            s_db = data.s_mag_db
            row = base_row | {
                "sim_success": True,
                "source_format": source_format,
                "touchstone_path": str(source_path) if source_format == "touchstone" else "",
                "citifile_path": str(source_path) if source_format == "citifile" else "",
                "ads_dataset_path": str(source_path) if source_format == "ads_dataset" else "",
                "npz_path": str(npz_path.resolve()),
                "raw_npz_path": raw_npz_path,
                "qc_path": str((job_json.parent / "sparameter_qc.json").resolve()),
                "num_frequency_points": int(data.frequency_hz.size),
                "raw_num_frequency_points": int(raw_data.frequency_hz.size),
                "interpolated_to_frequency_plan": bool(interpolation.get("applied")),
                "passivity_flag": qc.passivity_flag,
                "max_singular_value": f"{qc.max_singular_value:.8g}",
                "reciprocity_error": f"{qc.reciprocity_error:.8g}",
                "finite_values": qc.finite_values,
                "min_S11_dB": f"{float(np.min(s_db[:, 0, 0])):.8g}",
                "max_S21_dB": f"{float(np.max(s_db[:, 1, 0])):.8g}" if data.n_ports >= 2 else "",
            }
            payload = row | {"status": "sparameters_collected", "interpolation": interpolation}
        except Exception as exc:
            row = base_row | {
                "source_format": source_format,
                "touchstone_path": str(source_path) if source_format == "touchstone" else "",
                "citifile_path": str(source_path) if source_format == "citifile" else "",
                "ads_dataset_path": str(source_path) if source_format == "ads_dataset" else "",
            }
            payload = row | {"status": "sparameter_parse_failed", "error": str(exc)}
        _write_json(job_json.parent / "ads_result_collect_status.json", payload)
        rows.append(row)
        results.append(payload)

    _write_index(Path(dataset_dir).resolve() / "ads_results_index.csv", rows)
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect ADS Touchstone outputs into per-design NPZ files and QC JSON.")
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--limit", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results = collect_ads_results(args.dataset_dir, limit=args.limit)
    ok = all(result.get("status") == "sparameters_collected" for result in results)
    print(json.dumps({"count": len(results), "ok": ok, "results": results}, indent=2))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
