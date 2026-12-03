#!/usr/bin/env python3
"""Build Task 1 inference datasets from RFbench raw_data_20260604.h5.

Task 1 predicts primitive layout geometry from a structured RF/S-parameter
analysis spec. The spec is derived from llm_prompt_analysis_json, but only keeps
RF behavior fields. Geometry descriptors are intentionally excluded from the
model input.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import h5py
import numpy as np


TASK1_ROOT = Path(__file__).resolve().parents[1]
RFBENCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_H5 = RFBENCH_ROOT / "raw_data_20260604.h5"
DEFAULT_TASK1_CSV = TASK1_ROOT / "dataset" / "task1.csv"
DEFAULT_T1B_CSV = TASK1_ROOT / "dataset" / "t1b.csv"

SPEC_KEYS = (
    "response_type",
    "freq_min_GHz",
    "freq_max_GHz",
    "min_freq_GHz",
    "min_S21_db",
    "peak_freq_GHz",
    "peak_S21_db",
    "median_S21_db",
    "passband_center_GHz",
    "passband_width_GHz",
    "frequency_windows",
    "sample_points",
    "point_sets",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract RF-only structured Task 1/1.2 specs from "
            "llm_prompt_analysis_json."
        )
    )
    parser.add_argument(
        "--raw-h5",
        type=Path,
        default=DEFAULT_RAW_H5,
        help=f"Input raw_data_20260604.h5. Default: {DEFAULT_RAW_H5}",
    )
    parser.add_argument(
        "--task1-csv",
        type=Path,
        default=DEFAULT_TASK1_CSV,
        help=f"Output Task 1 CSV. Default: {DEFAULT_TASK1_CSV}",
    )
    parser.add_argument(
        "--task1-2-csv",
        type=Path,
        default=DEFAULT_T1B_CSV,
        help=f"Output T1b CSV. Default: {DEFAULT_T1B_CSV}",
    )
    parser.add_argument(
        "--limit-designs",
        type=int,
        default=None,
        help="Optional cap on number of source designs for quick test builds.",
    )
    parser.add_argument(
        "--pretty-json",
        action="store_true",
        help="Write indented JSON specs instead of compact one-line JSON.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing output files.",
    )
    return parser.parse_args()


def decode_h5_text(value: object) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8")
    return str(value)


def read_category_names(h5_file: h5py.File) -> list[str]:
    if "category_names" in h5_file:
        return [decode_h5_text(value) for value in h5_file["category_names"][()]]
    return sorted(h5_file["categories"].keys())


def sample_id_from_design_id(design_id: str) -> str:
    return f"task1_{design_id}"


def ensure_outputs_can_be_written(paths: list[Path], overwrite: bool) -> None:
    existing = [path for path in paths if path.exists()]
    if existing and not overwrite:
        joined = "\n".join(str(path) for path in existing)
        raise FileExistsError(f"Output file(s) already exist; pass --overwrite:\n{joined}")
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)


def sanitize_for_strict_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: sanitize_for_strict_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize_for_strict_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def task1_spec_from_analysis(raw_analysis_json: str, pretty_json: bool) -> tuple[str, str]:
    analysis = json.loads(raw_analysis_json)
    missing = [key for key in SPEC_KEYS if key not in analysis]
    if missing:
        raise ValueError(f"llm_prompt_analysis_json is missing required keys: {missing}")

    spec = {key: sanitize_for_strict_json(analysis[key]) for key in SPEC_KEYS}
    response_type = spec["response_type"]
    if not isinstance(response_type, str):
        raise ValueError("llm_prompt_analysis_json response_type must be a string.")

    json_kwargs: dict[str, Any] = {
        "ensure_ascii": True,
        "allow_nan": False,
    }
    if pretty_json:
        json_kwargs["indent"] = 2
        json_kwargs["sort_keys"] = False
    else:
        json_kwargs["separators"] = (",", ":")

    return json.dumps(spec, **json_kwargs), response_type


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def build_dataset(args: argparse.Namespace) -> int:
    raw_h5 = args.raw_h5.resolve()
    task1_csv = args.task1_csv.resolve()
    t1b_csv = args.t1b_csv.resolve()

    if not raw_h5.exists():
        raise FileNotFoundError(f"Input raw HDF5 not found: {raw_h5}")
    ensure_outputs_can_be_written(
        [task1_csv, t1b_csv],
        overwrite=args.overwrite,
    )

    rows: list[dict[str, object]] = []
    specs: list[str] = []
    sample_ids: list[str] = []
    design_ids: list[str] = []
    categories: list[str] = []
    response_types: list[str] = []
    source_category_indices: list[int] = []
    source_design_indices: list[int] = []

    with h5py.File(raw_h5, "r") as raw_file:
        category_names = read_category_names(raw_file)
        stop_after = args.limit_designs
        seen_sample_ids: set[str] = set()

        for category_index, category in enumerate(category_names):
            group = raw_file["categories"][category]
            if "llm_prompt_analysis_json" not in group:
                raise ValueError(
                    f"{category}: missing llm_prompt_analysis_json. "
                    "Use raw_data_20260604.h5 or another file with Task 1 analysis specs."
                )

            count = int(group["design_ids"].shape[0])
            for source_index in range(count):
                if stop_after is not None and len(rows) >= stop_after:
                    break

                design_id = decode_h5_text(group["design_ids"][source_index])
                sample_id = sample_id_from_design_id(design_id)
                if sample_id in seen_sample_ids:
                    raise ValueError(f"Duplicate Task 1 sample_id generated: {sample_id}")
                seen_sample_ids.add(sample_id)

                raw_analysis_json = decode_h5_text(
                    group["llm_prompt_analysis_json"][source_index]
                )
                spec, response_type = task1_spec_from_analysis(
                    raw_analysis_json,
                    pretty_json=args.pretty_json,
                )

                design_index = len(rows)
                row = {
                    "spec": spec,
                    "sample_id": sample_id,
                    "design_id": design_id,
                    "category": category,
                    "response_type": response_type,
                    "design_index": design_index,
                    "source_category_index": category_index,
                    "source_design_index": source_index,
                }
                rows.append(row)
                specs.append(spec)
                sample_ids.append(sample_id)
                design_ids.append(design_id)
                categories.append(category)
                response_types.append(response_type)
                source_category_indices.append(category_index)
                source_design_indices.append(source_index)

            if stop_after is not None and len(rows) >= stop_after:
                break

    task1_fieldnames = [
        "spec",
        "sample_id",
        "design_id",
        "category",
        "response_type",
        "design_index",
        "source_category_index",
        "source_design_index",
    ]
    t1b_fieldnames = [
        "spec",
        "category",
        "sample_id",
        "design_id",
        "response_type",
        "design_index",
        "source_category_index",
        "source_design_index",
    ]
    write_csv(task1_csv, task1_fieldnames, rows)
    write_csv(t1b_csv, t1b_fieldnames, rows)

    print(f"samples: {len(rows)}")
    print(f"spec keys: {', '.join(SPEC_KEYS)}")
    print(f"wrote {task1_csv}")
    print(f"wrote {t1b_csv}")
    return 0


def main() -> int:
    return build_dataset(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
