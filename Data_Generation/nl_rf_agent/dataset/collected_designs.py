from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from nl_rf_agent.ads_interface.build_layout_batch import find_job_manifests
from nl_rf_agent.geometry.pixel_grid import PixelGridSpec


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_result_index(dataset_dir: Path) -> dict[str, dict[str, str]]:
    index_path = dataset_dir / "ads_results_index.csv"
    if not index_path.exists():
        return {}
    with index_path.open("r", encoding="utf-8", newline="") as handle:
        return {row["design_id"]: row for row in csv.DictReader(handle)}


def _truthy(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def successful_design_dirs(dataset_dir: Path) -> list[Path]:
    rows = _read_result_index(dataset_dir)
    design_dirs: list[Path] = []
    for job_json in find_job_manifests(dataset_dir):
        design_id = job_json.parent.name
        row = rows.get(design_id, {})
        result_path = Path(
            row.get("npz_path") or job_json.parent / "sparameters.npz"
        )
        if _truthy(row.get("sim_success", False)) and result_path.exists():
            design_dirs.append(job_json.parent)
    if design_dirs:
        return design_dirs

    # Supports small tests and manually assembled result directories.
    return [
        job_json.parent
        for job_json in find_job_manifests(dataset_dir)
        if (job_json.parent / "sparameters.npz").exists()
    ]


def _make_template_masks(
    metadata: dict[str, Any], image_shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    geometry = metadata.get("geometry", {})
    try:
        spec = PixelGridSpec(**geometry)
        feed_rows = spec.feed_contact_rows()
    except Exception:
        feed_rows = metadata.get("topology", {}).get("feed_contact_rows", [])

    feed_mask = np.zeros(image_shape, dtype=np.uint8)
    port_mask = np.zeros(image_shape, dtype=np.uint8)
    for row in feed_rows:
        if 0 <= int(row) < image_shape[0]:
            feed_mask[int(row), :] = 1
            port_mask[int(row), 0] = 1
            port_mask[int(row), -1] = 1
    return feed_mask, port_mask


def load_collected_design(design_dir: Path) -> dict[str, Any]:
    metadata = _read_json(design_dir / "metadata.json")
    qc = _read_json(design_dir / "sparameter_qc.json")
    collect_status = _read_json(design_dir / "ads_result_collect_status.json")
    image = np.load(design_dir / "image_binary.npy").astype(np.uint8)
    with np.load(design_dir / "sparameters.npz") as data:
        freq_hz = data["freq_Hz"].astype(np.float64)
        s_real = data["s_real"].astype(np.float32)
        s_imag = data["s_imag"].astype(np.float32)
        s_mag_db = data["s_mag_db"].astype(np.float32)
        s_phase_rad = data["s_phase_rad"].astype(np.float32)
    feed_mask, port_mask = _make_template_masks(metadata, image.shape)
    return {
        "design_id": metadata.get("design_id", design_dir.name),
        "metadata": metadata,
        "qc": qc,
        "collect_status": collect_status,
        "image": image,
        "feed_mask": feed_mask,
        "port_mask": port_mask,
        "freq_hz": freq_hz,
        "s_real": s_real,
        "s_imag": s_imag,
        "s_mag_db": s_mag_db,
        "s_phase_rad": s_phase_rad,
        "design_dir": design_dir,
    }
