#!/usr/bin/env python3
"""Build Task 7 CSV datasets from RFbench raw_data_20260604.h5.

Task 7 predicts the RF response_type from S-parameter data only. It is a
curve-understanding task: the input CSV contains S-parameter magnitude/phase
samples, while the ground-truth CSV keeps the response_type label and design
metadata for evaluation.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np


TASK7_ROOT = Path(__file__).resolve().parents[1]
RFBENCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_H5 = RFBENCH_ROOT / "raw_data_20260604.h5"
DEFAULT_TASK7_CSV = TASK7_ROOT / "dataset" / "task7.csv"
DEFAULT_GROUND_TRUTH_CSV = TASK7_ROOT / "dataset" / "task7_ground_truth.csv"

S_PARAMETER_ORDER = (
    ("S11", 0, 0),
    ("S12", 0, 1),
    ("S21", 1, 0),
    ("S22", 1, 1),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract Task 7 S-parameter inputs and response_type ground truth "
            "from raw_data_20260604.h5."
        )
    )
    parser.add_argument(
        "--raw-h5",
        type=Path,
        default=DEFAULT_RAW_H5,
        help=f"Input raw_data_20260604.h5. Default: {DEFAULT_RAW_H5}",
    )
    parser.add_argument(
        "--task7-csv",
        type=Path,
        default=DEFAULT_TASK7_CSV,
        help=f"Output Task 7 CSV. Default: {DEFAULT_TASK7_CSV}",
    )
    parser.add_argument(
        "--ground-truth-csv",
        type=Path,
        default=DEFAULT_GROUND_TRUTH_CSV,
        help=f"Output ground-truth CSV. Default: {DEFAULT_GROUND_TRUTH_CSV}",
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
        help="Decimal places for S-parameter values. Default: 6.",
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
        help="Replace existing output CSV files.",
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


def sparameter_json(
    frequency_ghz: np.ndarray,
    s_mag_db: np.ndarray,
    s_phase_rad: np.ndarray,
    freq_decimals: int,
    value_decimals: int,
) -> str:
    payload: dict[str, object] = {
        "frequency_ghz": [round(float(value), freq_decimals) for value in frequency_ghz],
        "s_mag_db": {},
        "s_phase_rad": {},
    }
    for label, row, col in S_PARAMETER_ORDER:
        payload["s_mag_db"][label] = [
            round(float(value), value_decimals) for value in s_mag_db[:, row, col]
        ]
        payload["s_phase_rad"][label] = [
            round(float(value), value_decimals) for value in s_phase_rad[:, row, col]
        ]
    return json.dumps(payload, ensure_ascii=True, separators=(",", ":"))


def sample_id_from_design_id(design_id: str) -> str:
    return f"task7_{design_id}"


def response_type_for_design(group: h5py.Group, source_index: int) -> str:
    if "llm_prompt_analysis_json" not in group:
        raise ValueError(
            "Task 7 requires llm_prompt_analysis_json with response_type labels. "
            "Use raw_data_20260604.h5 or another file with that field."
        )
    raw_analysis = decode_h5_text(group["llm_prompt_analysis_json"][source_index])
    analysis = json.loads(raw_analysis)
    response_type = analysis.get("response_type")
    if not isinstance(response_type, str) or not response_type:
        raise ValueError(f"Missing response_type at index {source_index}.")
    return response_type


def ensure_outputs_can_be_written(paths: list[Path], overwrite: bool) -> None:
    existing = [path for path in paths if path.exists()]
    if existing and not overwrite:
        joined = "\n".join(str(path) for path in existing)
        raise FileExistsError(f"Output file(s) already exist; pass --overwrite:\n{joined}")
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)


def open_csv_writer(path: Path, fieldnames: list[str]) -> tuple[object, csv.DictWriter]:
    csv_file = path.open("w", encoding="utf-8", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()
    return csv_file, writer


def build_dataset(args: argparse.Namespace) -> int:
    raw_h5 = args.raw_h5.resolve()
    task7_csv = args.task7_csv.resolve()
    ground_truth_csv = args.ground_truth_csv.resolve()

    if not raw_h5.exists():
        raise FileNotFoundError(f"Input raw HDF5 not found: {raw_h5}")
    ensure_outputs_can_be_written([task7_csv, ground_truth_csv], args.overwrite)

    task7_fieldnames = [
        "sparameters",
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
    ]

    sample_count = 0
    task7_file, task7_writer = open_csv_writer(task7_csv, task7_fieldnames)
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
                    if sample_id in seen_sample_ids:
                        raise ValueError(
                            f"Duplicate Task 7 sample_id generated: {sample_id}"
                        )
                    seen_sample_ids.add(sample_id)

                    response_type = response_type_for_design(group, source_index)
                    s_mag_db = np.asarray(
                        group["s_mag_db"][source_index],
                        dtype=np.float32,
                    )[selected_indices]
                    s_phase_rad = np.asarray(
                        group["s_phase_rad"][source_index],
                        dtype=np.float32,
                    )[selected_indices]
                    sparameters = sparameter_json(
                        frequency_ghz=selected_freq_ghz,
                        s_mag_db=s_mag_db,
                        s_phase_rad=s_phase_rad,
                        freq_decimals=args.freq_decimals,
                        value_decimals=args.value_decimals,
                    )
                    row_base = {
                        "sample_id": sample_id,
                        "design_id": design_id,
                        "category": category,
                        "frequency_ghz": selected_freq_json,
                        "frequency_count": int(selected_indices.size),
                    }
                    task7_writer.writerow({"sparameters": sparameters, **row_base})
                    gt_writer.writerow({**row_base, "response_type": response_type})
                    sample_count += 1

                if stop_after is not None and sample_count >= stop_after:
                    break
    finally:
        task7_file.close()
        gt_file.close()

    print(f"samples: {sample_count}")
    print(f"frequency points: {selected_indices.size}")
    print(f"wrote {task7_csv}")
    print(f"wrote {ground_truth_csv}")
    return 0


def main() -> int:
    return build_dataset(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
