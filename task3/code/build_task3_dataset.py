#!/usr/bin/env python3
"""Build Task 3 CSV datasets from RFbench raw_data.h5.

Task 3 predicts raw two-port S-parameter sweeps from either primitive geometry
text or a layout image. The inputs are the same design IDs/layouts used by
Task 6, with an added requested frequency list. The ground-truth CSV mirrors
the prediction output groups:

- gt_smagdb_sphase: s_mag_db and s_phase_rad
- gt_sreal_simg: s_real and s_imag
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from pathlib import Path

import h5py
import numpy as np


TASK3_ROOT = Path(__file__).resolve().parents[1]
RFBENCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_H5 = RFBENCH_ROOT / "raw_data.h5"
DEFAULT_TASK2_IMAGE_DIR = RFBENCH_ROOT / "task2" / "dataset" / "images"
DEFAULT_TASK3_1_CSV = TASK3_ROOT / "dataset" / "task3_1.csv"
DEFAULT_TASK3_2_CSV = TASK3_ROOT / "dataset" / "task3_2.csv"
DEFAULT_GROUND_TRUTH_CSV = TASK3_ROOT / "dataset" / "task3_ground_truth.csv"
DEFAULT_IMAGE_DIR = TASK3_ROOT / "dataset" / "images"

S_PARAMETER_ORDER = (
    ("S11", 0, 0),
    ("S12", 0, 1),
    ("S21", 1, 0),
    ("S22", 1, 1),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract Task 3 primitive/image inputs and raw S-parameter ground "
            "truth from raw_data.h5."
        )
    )
    parser.add_argument(
        "--raw-h5",
        type=Path,
        default=DEFAULT_RAW_H5,
        help=f"Input raw_data.h5. Default: {DEFAULT_RAW_H5}",
    )
    parser.add_argument(
        "--task2-image-dir",
        type=Path,
        default=DEFAULT_TASK2_IMAGE_DIR,
        help=f"Existing Task 2 PNG image directory. Default: {DEFAULT_TASK2_IMAGE_DIR}",
    )
    parser.add_argument(
        "--task3-1-csv",
        type=Path,
        default=DEFAULT_TASK3_1_CSV,
        help=f"Output Task 3.1 CSV. Default: {DEFAULT_TASK3_1_CSV}",
    )
    parser.add_argument(
        "--task3-2-csv",
        type=Path,
        default=DEFAULT_TASK3_2_CSV,
        help=f"Output Task 3.2 CSV. Default: {DEFAULT_TASK3_2_CSV}",
    )
    parser.add_argument(
        "--ground-truth-csv",
        type=Path,
        default=DEFAULT_GROUND_TRUTH_CSV,
        help=f"Output ground-truth CSV. Default: {DEFAULT_GROUND_TRUTH_CSV}",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=DEFAULT_IMAGE_DIR,
        help=f"Directory for neutral Task 3 PNG images. Default: {DEFAULT_IMAGE_DIR}",
    )
    parser.add_argument(
        "--frequency-indices",
        default=None,
        help=(
            "Optional comma-separated source frequency indices. Defaults to all "
            "frequency points."
        ),
    )
    parser.add_argument(
        "--frequency-ghz",
        default=None,
        help=(
            "Optional comma-separated desired frequencies in GHz. Each value is "
            "snapped to the nearest source grid point."
        ),
    )
    parser.add_argument(
        "--freq-decimals",
        type=int,
        default=6,
        help="Decimal places for frequency_ghz JSON lists. Default: 6.",
    )
    parser.add_argument(
        "--value-decimals",
        type=int,
        default=6,
        help="Decimal places for ground-truth S-parameter values. Default: 6.",
    )
    parser.add_argument(
        "--link-mode",
        choices=("copy", "hardlink", "symlink"),
        default="copy",
        help="How to materialize Task 3 images from Task 2 PNG files. Default: copy.",
    )
    parser.add_argument(
        "--limit-designs",
        type=int,
        default=None,
        help="Optional cap on number of source designs for quick test builds.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing CSV files and neutral image links.",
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


def parse_int_list(raw_value: str) -> list[int]:
    values = [value.strip() for value in raw_value.split(",") if value.strip()]
    if not values:
        raise ValueError("--frequency-indices was provided but no indices were found.")
    return [int(value) for value in values]


def parse_float_list(raw_value: str) -> list[float]:
    values = [value.strip() for value in raw_value.split(",") if value.strip()]
    if not values:
        raise ValueError("--frequency-ghz was provided but no frequencies were found.")
    return [float(value) for value in values]


def resolve_frequency_indices(
    freq_hz: np.ndarray,
    frequency_indices: str | None,
    frequency_ghz: str | None,
) -> np.ndarray:
    if frequency_indices and frequency_ghz:
        raise ValueError("Use only one of --frequency-indices or --frequency-ghz.")

    if frequency_indices:
        indices = parse_int_list(frequency_indices)
    elif frequency_ghz:
        source_ghz = freq_hz / 1e9
        indices = [
            int(np.argmin(np.abs(source_ghz - desired_ghz)))
            for desired_ghz in parse_float_list(frequency_ghz)
        ]
    else:
        indices = list(range(int(freq_hz.size)))

    bad = [index for index in indices if index < 0 or index >= int(freq_hz.size)]
    if bad:
        raise ValueError(
            f"Invalid frequency indices {bad}; valid range is 0..{freq_hz.size - 1}."
        )
    if len(set(indices)) != len(indices):
        raise ValueError(f"Duplicate frequency indices after snapping: {indices}")
    return np.asarray(indices, dtype=np.int32)


def json_list(values: np.ndarray, decimals: int) -> str:
    rounded = [round(float(value), decimals) for value in values]
    return json.dumps(rounded, ensure_ascii=True, separators=(",", ":"))


def sparameter_group_json(
    frequency_ghz: np.ndarray,
    first_name: str,
    first_values: np.ndarray,
    second_name: str,
    second_values: np.ndarray,
    freq_decimals: int,
    value_decimals: int,
) -> str:
    payload: dict[str, object] = {
        "frequency_ghz": [round(float(value), freq_decimals) for value in frequency_ghz],
        first_name: {},
        second_name: {},
    }
    for label, row, col in S_PARAMETER_ORDER:
        payload[first_name][label] = [
            round(float(value), value_decimals) for value in first_values[:, row, col]
        ]
        payload[second_name][label] = [
            round(float(value), value_decimals) for value in second_values[:, row, col]
        ]
    return json.dumps(payload, ensure_ascii=True, separators=(",", ":"))


def sample_id_from_design_id(design_id: str) -> str:
    return f"task3_{design_id}"


def response_type_for_design(group: h5py.Group, source_index: int) -> str:
    if "llm_prompt_analysis_json" not in group:
        return ""
    raw_analysis = decode_h5_text(group["llm_prompt_analysis_json"][source_index])
    analysis = json.loads(raw_analysis)
    response_type = analysis.get("response_type")
    return response_type if isinstance(response_type, str) else ""


def ensure_outputs_can_be_written(
    file_paths: list[Path],
    image_dir: Path,
    overwrite: bool,
) -> None:
    existing_files = [path for path in file_paths if path.exists()]
    if existing_files and not overwrite:
        joined = "\n".join(str(path) for path in existing_files)
        raise FileExistsError(f"Output file(s) already exist; pass --overwrite:\n{joined}")

    image_dir_exists = image_dir.exists()
    existing_entries = list(image_dir.iterdir()) if image_dir_exists else []
    if existing_entries and not overwrite:
        raise FileExistsError(
            f"Image directory is not empty; pass --overwrite:\n{image_dir}"
        )

    for path in file_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
    if image_dir_exists and overwrite:
        shutil.rmtree(image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)


def materialize_image(source: Path, destination: Path, mode: str) -> str:
    if destination.exists() or destination.is_symlink():
        destination.unlink()

    if mode == "copy":
        shutil.copy2(source, destination)
        return "copy"

    if mode == "hardlink":
        os.link(source, destination)
        return "hardlink"

    relative_source = os.path.relpath(source, destination.parent)
    destination.symlink_to(relative_source)
    return "symlink"


def open_csv_writer(path: Path, fieldnames: list[str]) -> tuple[object, csv.DictWriter]:
    csv_file = path.open("w", encoding="utf-8", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()
    return csv_file, writer


def build_dataset(args: argparse.Namespace) -> int:
    raw_h5 = args.raw_h5.resolve()
    task2_image_dir = args.task2_image_dir.resolve()
    task3_1_csv = args.task3_1_csv.resolve()
    task3_2_csv = args.task3_2_csv.resolve()
    ground_truth_csv = args.ground_truth_csv.resolve()
    image_dir = args.image_dir.resolve()

    if not raw_h5.exists():
        raise FileNotFoundError(f"Input raw HDF5 not found: {raw_h5}")
    if not task2_image_dir.exists():
        raise FileNotFoundError(
            f"Task 2 image directory not found: {task2_image_dir}. "
            "Run task2/code/build_task2_dataset.py first."
        )
    ensure_outputs_can_be_written(
        [task3_1_csv, task3_2_csv, ground_truth_csv],
        image_dir=image_dir,
        overwrite=args.overwrite,
    )

    task3_1_fieldnames = [
        "primitives",
        "sample_id",
        "design_id",
        "category",
        "frequency_ghz",
        "frequency_count",
    ]
    task3_2_fieldnames = [
        "input",
        "sample_id",
        "design_id",
        "category",
        "frequency_ghz",
        "frequency_count",
    ]
    ground_truth_fieldnames = [
        "design_id",
        "sample_id",
        "category",
        "response_type",
        "frequency_ghz",
        "frequency_count",
        "gt_smagdb_sphase",
        "gt_sreal_simg",
    ]

    image_counts = {"copy": 0, "hardlink": 0, "symlink": 0}
    sample_count = 0

    task3_1_file, task3_1_writer = open_csv_writer(task3_1_csv, task3_1_fieldnames)
    task3_2_file, task3_2_writer = open_csv_writer(task3_2_csv, task3_2_fieldnames)
    gt_file, gt_writer = open_csv_writer(ground_truth_csv, ground_truth_fieldnames)
    try:
        with h5py.File(raw_h5, "r") as raw_file:
            category_names = read_category_names(raw_file)
            first_group = raw_file["categories"][category_names[0]]
            freq_hz = np.asarray(first_group["freq_Hz"][()], dtype=np.float64)
            selected_indices = resolve_frequency_indices(
                freq_hz=freq_hz,
                frequency_indices=args.frequency_indices,
                frequency_ghz=args.frequency_ghz,
            )
            selected_freq_ghz = freq_hz[selected_indices] / 1e9
            selected_freq_json = json_list(selected_freq_ghz, args.freq_decimals)

            stop_after = args.limit_designs
            seen_sample_ids: set[str] = set()
            for category in category_names:
                group = raw_file["categories"][category]
                category_freq_hz = np.asarray(group["freq_Hz"][()], dtype=np.float64)
                if not np.array_equal(freq_hz, category_freq_hz):
                    raise ValueError(
                        f"{category}: frequency grid differs from first category."
                    )

                count = int(group["design_ids"].shape[0])
                for source_index in range(count):
                    if stop_after is not None and sample_count >= stop_after:
                        break

                    design_id = decode_h5_text(group["design_ids"][source_index])
                    sample_id = sample_id_from_design_id(design_id)
                    response_type = response_type_for_design(group, source_index)
                    if sample_id in seen_sample_ids:
                        raise ValueError(
                            f"Duplicate Task 3 sample_id generated: {sample_id}"
                        )
                    seen_sample_ids.add(sample_id)

                    primitives = decode_h5_text(group["svg"][source_index])
                    if "image_filenames" in group:
                        source_image_filename = decode_h5_text(
                            group["image_filenames"][source_index]
                        )
                    else:
                        source_image_filename = f"{category}__{design_id}.png"
                    source_image = task2_image_dir / source_image_filename
                    if not source_image.exists():
                        raise FileNotFoundError(f"Missing Task 2 image: {source_image}")

                    neutral_image = image_dir / f"{sample_id}.png"
                    image_mode = materialize_image(source_image, neutral_image, args.link_mode)
                    image_counts[image_mode] += 1
                    relative_image = neutral_image.relative_to(task3_2_csv.parent).as_posix()

                    row_base = {
                        "sample_id": sample_id,
                        "design_id": design_id,
                        "category": category,
                        "frequency_ghz": selected_freq_json,
                        "frequency_count": int(selected_indices.size),
                    }
                    task3_1_writer.writerow({"primitives": primitives, **row_base})
                    task3_2_writer.writerow({"input": relative_image, **row_base})

                    s_mag_db = np.asarray(
                        group["s_mag_db"][source_index],
                        dtype=np.float32,
                    )[selected_indices]
                    s_phase_rad = np.asarray(
                        group["s_phase_rad"][source_index],
                        dtype=np.float32,
                    )[selected_indices]
                    s_real = np.asarray(
                        group["s_real"][source_index],
                        dtype=np.float32,
                    )[selected_indices]
                    s_imag = np.asarray(
                        group["s_imag"][source_index],
                        dtype=np.float32,
                    )[selected_indices]

                    gt_writer.writerow(
                        {
                            **row_base,
                            "response_type": response_type,
                            "gt_smagdb_sphase": sparameter_group_json(
                                frequency_ghz=selected_freq_ghz,
                                first_name="s_mag_db",
                                first_values=s_mag_db,
                                second_name="s_phase_rad",
                                second_values=s_phase_rad,
                                freq_decimals=args.freq_decimals,
                                value_decimals=args.value_decimals,
                            ),
                            "gt_sreal_simg": sparameter_group_json(
                                frequency_ghz=selected_freq_ghz,
                                first_name="s_real",
                                first_values=s_real,
                                second_name="s_imag",
                                second_values=s_imag,
                                freq_decimals=args.freq_decimals,
                                value_decimals=args.value_decimals,
                            ),
                        }
                    )

                    sample_count += 1

                if stop_after is not None and sample_count >= stop_after:
                    break
    finally:
        task3_1_file.close()
        task3_2_file.close()
        gt_file.close()

    print(f"samples: {sample_count}")
    print(f"frequency points: {selected_indices.size}")
    print(f"image files: {image_counts}")
    print(f"wrote {task3_1_csv}")
    print(f"wrote {task3_2_csv}")
    print(f"wrote {ground_truth_csv}")
    print(f"wrote images to {image_dir}")
    return 0


def main() -> int:
    return build_dataset(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
