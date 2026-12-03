from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from nl_rf_agent.geometry.pixel_grid import PixelGridSpec, geometry_to_tokens, rectangles_to_svg
from nl_rf_agent.geometry.primitive_generators import generate_valid_geometries


DEFAULT_CONFIG = Path("configs/dataset_2port_ro4003c.json")


@dataclass(frozen=True)
class DatasetGenerationSummary:
    name: str
    created_utc: str
    count: int
    output_dir: str
    config_path: str
    ads_status: str
    balance_distributions: bool


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_index(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _make_ads_job(
    *,
    design_id: str,
    design_dir: Path,
    config: dict[str, Any],
    grid_spec: PixelGridSpec,
    rectangles: list[dict[str, float]],
) -> dict[str, Any]:
    freq = config["frequency"]
    return {
        "design_id": design_id,
        "status": "layout_manifest_ready",
        "note": (
            "This manifest contains physical rectangles and stackup metadata. "
            "An ADS workspace/EM setup still needs to write Momentum input files "
            "before adsMomWrapper can simulate it."
        ),
        "workspace_dir": str((design_dir / "ads_workspace").resolve()),
        "simulation_dir": str((design_dir / "ads_simulation").resolve()),
        "library": "rf_pixel_dataset",
        "cell": design_id,
        "layout_view": "layout",
        "em_setup": "momentum_coarse",
        "project_name": "proj",
        "substrate": config["substrate"] | {"ads_substrate_name": "ro4003c_0p508mm"},
        "geometry": {
            "units": "mm",
            "grid": grid_spec.as_dict(),
            "metal_layer": "cond:drawing",
            "pixel_rectangles": rectangles,
            "feed_rectangles": grid_spec.feed_rectangles_mm(),
            "port_locations": grid_spec.port_locations_mm(),
        },
        "frequency_plan": {
            "start_Hz": float(freq["start_GHz"]) * 1e9,
            "stop_Hz": float(freq["stop_GHz"]) * 1e9,
            "points": int(freq["points"]),
        },
        "expected_outputs": {
            "momentum_inputs": ["proj.ltd", "proj.sti", "proj.opt", "proj_a", "proj.prt", "proj.pin", "proj.cfg"],
            "citifile": "proj.cti",
            "dataset": f"{design_id}.ds",
            "touchstone": f"{design_id}.s2p",
        },
    }


def generate_dataset(
    config_path: Path,
    out_dir: Path,
    count: int,
    seed: int,
    balance_distributions: bool | None = None,
) -> DatasetGenerationSummary:
    config = _load_config(config_path)
    geom_cfg = config["geometry"]
    constraint_cfg = config["constraints"]
    gen_cfg = config["generation"]
    balance = bool(gen_cfg.get("balance_distributions", False)) if balance_distributions is None else balance_distributions
    grid_spec = PixelGridSpec(**geom_cfg)
    topology_kwargs = {
        "fill_ratio_min": float(constraint_cfg["fill_ratio_min"]),
        "fill_ratio_max": float(constraint_cfg["fill_ratio_max"]),
        "require_left_right_path": bool(constraint_cfg["require_left_right_path"]),
        "feed_contact_rows": grid_spec.feed_contact_rows()
        if bool(constraint_cfg.get("require_feed_aligned_path", True))
        else None,
        "require_feed_launch_contact": bool(constraint_cfg.get("require_feed_launch_contact", False)),
        "feed_launch_contact_all_rows": bool(constraint_cfg.get("feed_launch_contact_all_rows", True)),
        "allow_isolated_metal": bool(constraint_cfg["allow_isolated_metal"]),
        "allow_corner_only_contacts": bool(constraint_cfg["allow_corner_only_contacts"]),
        "min_metal_run_px": int(constraint_cfg["min_metal_run_px"]),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    designs = generate_valid_geometries(
        count=count,
        grid_n=grid_spec.grid_n,
        seed=seed,
        distributions=gen_cfg["distributions"],
        topology_kwargs=topology_kwargs,
        force_feed_launch_contact=bool(constraint_cfg.get("force_feed_launch_pixels", False)),
        max_attempts_per_design=int(gen_cfg.get("max_attempts_per_design", 1000)),
        balance_distributions=balance,
    )

    index_rows: list[dict[str, Any]] = []
    created_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    for idx, design in enumerate(designs):
        design_id = f"{idx:012d}"
        design_dir = out_dir / "designs" / design_id
        design_dir.mkdir(parents=True, exist_ok=True)

        rectangles = grid_spec.metal_rectangles_mm(design.image)
        all_copper_rectangles = rectangles + [
            {k: v for k, v in feed.items() if k.endswith("_mm")} for feed in grid_spec.feed_rectangles_mm()
        ]

        np.save(design_dir / "image_binary.npy", design.image)
        _write_text(design_dir / "geometry_tokens.txt", geometry_to_tokens(design.image))
        _write_text(design_dir / "layout_preview.svg", rectangles_to_svg(all_copper_rectangles, grid_spec))

        metadata = {
            "design_id": design_id,
            "created_utc": created_utc,
            "dataset_name": config["name"],
            "template_type": config["template_type"],
            "ports": config["ports"],
            "distribution": design.distribution,
            "generation_attempt": design.attempt,
            "generation_balanced_distributions": balance,
            "topology": design.topology,
            "geometry": grid_spec.as_dict(),
            "substrate": config["substrate"],
            "frequency": config["frequency"],
        }
        _write_json(design_dir / "metadata.json", metadata)

        ads_job = _make_ads_job(
            design_id=design_id,
            design_dir=design_dir,
            config=config,
            grid_spec=grid_spec,
            rectangles=rectangles,
        )
        _write_json(design_dir / "ads_job.json", ads_job)

        index_rows.append(
            {
                "design_id": design_id,
                "port_count": config["ports"],
                "template_type": config["template_type"],
                "grid_N": grid_spec.grid_n,
                "frequency_start_GHz": config["frequency"]["start_GHz"],
                "frequency_stop_GHz": config["frequency"]["stop_GHz"],
                "num_freq_points": config["frequency"]["points"],
                "substrate": config["substrate"]["name"],
                "metal_fill_ratio": f"{design.topology['fill_ratio']:.6f}",
                "topology_valid": design.topology["valid"],
                "drc_valid": design.topology["valid"],
                "sim_success": False,
                "distribution": design.distribution,
                "file_path": str((design_dir / "metadata.json").resolve()),
            }
        )

    _write_index(out_dir / "dataset_index.csv", index_rows)
    summary = DatasetGenerationSummary(
        name=config["name"],
        created_utc=created_utc,
        count=count,
        output_dir=str(out_dir.resolve()),
        config_path=str(config_path.resolve()),
        ads_status="pending_ads_workspace_and_momentum_run",
        balance_distributions=balance,
    )
    _write_json(out_dir / "dataset_manifest.json", asdict(summary) | {"config": config})
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate local pixel geometry artifacts for ADS dataset creation.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=Path("datasets/pixel_ro4003c_2port_v0"))
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--balance-distributions",
        action="store_true",
        help="Generate accepted designs with balanced counts across configured distributions.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = generate_dataset(args.config, args.out, args.count, args.seed, args.balance_distributions)
    print(json.dumps(asdict(summary), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
