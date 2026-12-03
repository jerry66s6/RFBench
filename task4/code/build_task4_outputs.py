#!/usr/bin/env python3
"""Build Task 4 simulator-output CSVs from the matched Task 1 ADS HDF5.

Task 4 closes the loop from Task 1 generated primitive layouts to ADS
Momentum.  The input HDF5 contains only simulations that produced an ADS
dataset, so this builder reconstructs the complete matched 250-design panel
for every model and writes explicit failure rows when no S-parameters exist.

The public ``design_id`` is always the original 12-digit Task 1 design ID.
The HDF5 ``val_*`` identifier is retained separately as
``generated_design_id`` so results can be joined to both the Task 1 spec and
the simulator artifacts without conflating the two ID spaces.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import h5py
import numpy as np


TASK4_ROOT = Path(__file__).resolve().parents[1]
RFBENCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_H5 = RFBENCH_ROOT / "T1_raw_data.h5"
DEFAULT_DATASET_CSV = TASK4_ROOT / "dataset" / "task4.csv"
DEFAULT_OUTPUT_DIR = TASK4_ROOT / "output"

EXPECTED_MODELS = (
    "AnalogLLM",
    "Claude",
    "GPT5.4mini",
    "Llama",
    "Qwen3",
    "Qwen3 GRPO",
    "Qwen3 SFT",
)
MODEL_OUTPUT_FILENAMES = {
    model: f"{model} task4.csv" for model in EXPECTED_MODELS
}
S_PARAMETER_ORDER = (
    ("S11", 0, 0),
    ("S12", 0, 1),
    ("S21", 1, 0),
    ("S22", 1, 1),
)
OUTPUT_FIELDS = (
    "sample_id",
    "design_id",
    "category",
    "response_type",
    "selection_index",
    "matched_group_id",
    "model",
    "generated_design_id",
    "simulation_success",
    "failure_reason",
    "design_spec",
    "frequency_ghz",
    "sim_smagdb_sphase",
    "sim_sreal_simg",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build seven matched Task 4 ADS-result CSVs from T1_raw_data.h5."
    )
    parser.add_argument(
        "--raw-h5",
        type=Path,
        default=DEFAULT_RAW_H5,
        help=f"Solved Task 1 ADS HDF5. Default: {DEFAULT_RAW_H5}",
    )
    parser.add_argument(
        "--dataset-csv",
        type=Path,
        default=DEFAULT_DATASET_CSV,
        help=f"Matched 250-design Task 4 manifest. Default: {DEFAULT_DATASET_CSV}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for the seven model CSVs. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing Task 4 dataset/output CSVs.",
    )
    return parser.parse_args()


def decode_text(value: object) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8")
    return str(value)


def compact_json(payload: Any) -> str:
    return json.dumps(
        payload,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
    )


def norm_design_id(value: str) -> str:
    text = str(value or "").strip()
    return text.zfill(12) if text.isdigit() else text


def read_task1_specs(repo_root: Path) -> dict[str, dict[str, str]]:
    specs: dict[str, dict[str, str]] = {}
    for rel in ("task1/dataset/task1.csv", "task1/missing_dataset/task1.csv"):
        path = repo_root / rel
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                design_id = norm_design_id(row.get("design_id", ""))
                if not design_id:
                    continue
                previous = specs.get(design_id)
                if previous is not None and previous.get("spec") != row.get("spec"):
                    raise ValueError(f"Conflicting Task 1 specs for design_id {design_id}")
                specs.setdefault(design_id, row)
    return specs


def read_h5_rows(raw_h5: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with h5py.File(raw_h5, "r") as h5_file:
        if "category_names" in h5_file:
            categories = [decode_text(value) for value in h5_file["category_names"][()]]
        else:
            categories = sorted(h5_file["categories"].keys())

        for category in categories:
            group = h5_file["categories"][category]
            frequency_ghz = np.asarray(group["freq_Hz"], dtype=np.float64) / 1e9
            for source_index in range(int(group["design_ids"].shape[0])):
                metadata = json.loads(decode_text(group["metadata_json"][source_index]))
                model = decode_text(group["models"][source_index])
                selection_index = int(metadata["matched_selection_index"])
                rows.append(
                    {
                        "category": category,
                        "model": model,
                        "selection_index": selection_index,
                        "matched_group_id": decode_text(
                            group["matched_group_ids"][source_index]
                        ),
                        "source_design_id": norm_design_id(
                            decode_text(group["source_design_ids"][source_index])
                        ),
                        "generated_design_id": decode_text(
                            group["design_ids"][source_index]
                        ),
                        "response_type": decode_text(
                            group["response_types"][source_index]
                        ),
                        "frequency_ghz": frequency_ghz,
                        "s_mag_db": np.asarray(
                            group["s_mag_db"][source_index], dtype=np.float64
                        ),
                        "s_phase_rad": np.asarray(
                            group["s_phase_rad"][source_index], dtype=np.float64
                        ),
                        "s_real": np.asarray(
                            group["s_real"][source_index], dtype=np.float64
                        ),
                        "s_imag": np.asarray(
                            group["s_imag"][source_index], dtype=np.float64
                        ),
                    }
                )
    return rows


def build_selection_panel(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_index: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_index[int(row["selection_index"])].append(row)

    if set(by_index) != set(range(250)):
        missing = sorted(set(range(250)) - set(by_index))
        extra = sorted(set(by_index) - set(range(250)))
        raise ValueError(f"Expected selection indices 0..249; missing={missing}, extra={extra}")

    panel: list[dict[str, Any]] = []
    for selection_index in range(250):
        group_rows = by_index[selection_index]
        design_ids = {row["source_design_id"] for row in group_rows}
        categories = {row["category"] for row in group_rows}
        response_types = {row["response_type"] for row in group_rows}
        group_ids = {row["matched_group_id"] for row in group_rows}
        if not (
            len(design_ids) == len(categories) == len(response_types) == len(group_ids) == 1
        ):
            raise ValueError(
                f"Inconsistent matched metadata for selection_index={selection_index}"
            )
        panel.append(
            {
                "selection_index": selection_index,
                "matched_group_id": next(iter(group_ids)),
                "design_id": next(iter(design_ids)),
                "category": next(iter(categories)),
                "response_type": next(iter(response_types)),
            }
        )

    category_counts: dict[str, int] = defaultdict(int)
    for row in panel:
        category_counts[str(row["category"])] += 1
    if sorted(category_counts.values()) != [50, 50, 50, 50, 50]:
        raise ValueError(f"Expected 50 selections per category, found {dict(category_counts)}")
    return panel


def infer_generated_id_templates(
    rows: list[dict[str, Any]],
) -> dict[str, tuple[int, str]]:
    templates: dict[str, tuple[int, str]] = {}
    pattern = re.compile(r"^val_(\d+)_([a-z0-9_]+)$")
    for model in EXPECTED_MODELS:
        candidates: set[tuple[int, str]] = set()
        for row in rows:
            if row["model"] != model:
                continue
            match = pattern.match(str(row["generated_design_id"]))
            if match is None:
                raise ValueError(
                    f"Unexpected generated design ID: {row['generated_design_id']}"
                )
            offset = int(match.group(1)) - int(row["selection_index"])
            candidates.add((offset, match.group(2)))
        if len(candidates) != 1:
            raise ValueError(f"Could not infer a stable generated-ID template for {model}")
        templates[model] = next(iter(candidates))
    return templates


def sparameter_json(
    frequency_ghz: np.ndarray,
    first_name: str,
    first_values: np.ndarray,
    second_name: str,
    second_values: np.ndarray,
) -> str:
    payload: dict[str, Any] = {
        "frequency_ghz": [round(float(value), 9) for value in frequency_ghz],
        first_name: {},
        second_name: {},
    }
    for label, row, col in S_PARAMETER_ORDER:
        payload[first_name][label] = [
            round(float(value), 8) for value in first_values[:, row, col]
        ]
        payload[second_name][label] = [
            round(float(value), 8) for value in second_values[:, row, col]
        ]
    return compact_json(payload)


def write_csv(
    path: Path,
    fieldnames: tuple[str, ...] | list[str],
    rows: list[dict[str, Any]],
    overwrite: bool,
) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_outputs(args: argparse.Namespace) -> None:
    raw_h5 = args.raw_h5.resolve()
    if not raw_h5.exists():
        raise FileNotFoundError(f"Task 4 HDF5 not found: {raw_h5}")

    specs = read_task1_specs(RFBENCH_ROOT)
    h5_rows = read_h5_rows(raw_h5)
    panel = build_selection_panel(h5_rows)
    templates = infer_generated_id_templates(h5_rows)
    solved_by_model_index = {
        (str(row["model"]), int(row["selection_index"])): row for row in h5_rows
    }
    if len(solved_by_model_index) != len(h5_rows):
        raise ValueError("Duplicate model/selection rows found in Task 4 HDF5")

    dataset_rows: list[dict[str, Any]] = []
    for selection in panel:
        design_id = str(selection["design_id"])
        spec_row = specs.get(design_id)
        if spec_row is None:
            raise ValueError(f"No Task 1 spec found for selected design_id {design_id}")
        if str(spec_row.get("category", "")) != str(selection["category"]):
            raise ValueError(f"Category mismatch for selected design_id {design_id}")
        dataset_rows.append(
            {
                "sample_id": f"task4_{design_id}",
                "design_id": design_id,
                "category": selection["category"],
                "response_type": selection["response_type"],
                "selection_index": selection["selection_index"],
                "matched_group_id": selection["matched_group_id"],
                "design_spec": spec_row["spec"],
            }
        )

    dataset_fields = [
        "sample_id",
        "design_id",
        "category",
        "response_type",
        "selection_index",
        "matched_group_id",
        "design_spec",
    ]
    write_csv(
        args.dataset_csv.resolve(),
        dataset_fields,
        dataset_rows,
        overwrite=args.overwrite,
    )

    for model in EXPECTED_MODELS:
        offset, suffix = templates[model]
        model_rows: list[dict[str, Any]] = []
        for dataset_row in dataset_rows:
            selection_index = int(dataset_row["selection_index"])
            solved = solved_by_model_index.get((model, selection_index))
            generated_design_id = f"val_{offset + selection_index:06d}_{suffix}"
            row: dict[str, Any] = {
                **dataset_row,
                "model": model,
                "generated_design_id": generated_design_id,
                "simulation_success": int(solved is not None),
                "failure_reason": "" if solved is not None else "no_ads_dataset",
                "frequency_ghz": "",
                "sim_smagdb_sphase": "",
                "sim_sreal_simg": "",
            }
            if solved is not None:
                if solved["generated_design_id"] != generated_design_id:
                    raise ValueError(
                        f"Generated-ID mismatch for {model} selection {selection_index}"
                    )
                frequency_ghz = solved["frequency_ghz"]
                row["frequency_ghz"] = compact_json(
                    [round(float(value), 9) for value in frequency_ghz]
                )
                row["sim_smagdb_sphase"] = sparameter_json(
                    frequency_ghz,
                    "s_mag_db",
                    solved["s_mag_db"],
                    "s_phase_rad",
                    solved["s_phase_rad"],
                )
                row["sim_sreal_simg"] = sparameter_json(
                    frequency_ghz,
                    "s_real",
                    solved["s_real"],
                    "s_imag",
                    solved["s_imag"],
                )
            model_rows.append(row)

        output_path = args.output_dir.resolve() / MODEL_OUTPUT_FILENAMES[model]
        write_csv(output_path, list(OUTPUT_FIELDS), model_rows, overwrite=args.overwrite)
        solved_count = sum(int(row["simulation_success"]) for row in model_rows)
        print(f"{output_path}: rows=250, simulated={solved_count}, failed={250 - solved_count}")

    print(f"{args.dataset_csv.resolve()}: rows=250 (50 per category)")


def main() -> int:
    build_outputs(parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
