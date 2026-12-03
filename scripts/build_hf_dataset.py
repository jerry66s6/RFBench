#!/usr/bin/env python3
"""Build the RFBench Hugging Face dataset from the raw ADS Momentum H5 stores.

The 10,000-design corpus is stored in two raw H5 files (6,744 + 3,256
designs). This script merges them, attaches the structural feature flags and
RF response labels, assigns the official design-disjoint train/test split, and
writes Parquet shards plus the fixed evaluation panels and split ID lists.

Every quality-control check reported in the paper is re-run before writing.
Raw H5 attributes (which hold machine-local paths) are not copied.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Array2D, Array3D, Dataset, Features, Image, List, Value
from PIL import Image as PILImage

CATEGORIES = [
    "edge_connected_random",
    "microstrip_primitives",
    "rot180",
    "symmetric_lr",
    "symmetric_tb",
]
FEATURE_FLAGS = [
    "feed_to_feed_connected",
    "random_walk_backbone",
    "rf_center_trace",
    "stub_resonator_features",
    "left_right_symmetry",
    "top_bottom_symmetry",
    "rotation_180_symmetry",
    "random_fill_texture",
    "balanced_mirrored_structure",
    "diagonal_connected_blocks",
]
RESPONSE_TYPES = {
    "broadband_through",
    "broadband_attenuating",
    "lowpass",
    "bandpass",
    "bandstop_notch",
    "resonant_or_shaped",
}
PANEL_FILES = [
    "task1_ground_truth.csv",
    "task2a_ground_truth.csv",
    "task2b_ground_truth.csv",
    "task3_ground_truth.csv",
    "task4_ground_truth.csv",
    "task5_ground_truth.csv",
    "task6_ground_truth.csv",
    "task7_ground_truth.csv",
]
SPLIT_FILES = [
    "official_test_ids.txt",
    "surrogate_train_ids.txt",
    "surrogate_val_ids.txt",
    "rl_1000_ids.txt",
    "task5_400_ids.txt",
    "task5_eval_100_ids.txt",
    "split_summary.json",
]
MAG_DB_TOLERANCE = 1e-5

FEATURES = Features(
    {
        "design_id": Value("string"),
        "category": Value("string"),
        "response_type": Value("string"),
        **{flag: Value("bool") for flag in FEATURE_FLAGS},
        "image": Image(),
        "primitives": Value("string"),
        "grid": Array2D(shape=(16, 16), dtype="uint8"),
        "frequency_hz": List(Value("float64"), length=201),
        "s_real": Array3D(shape=(201, 2, 2), dtype="float32"),
        "s_imag": Array3D(shape=(201, 2, 2), dtype="float32"),
        "s_mag_db": Array3D(shape=(201, 2, 2), dtype="float32"),
        "s_phase_rad": Array3D(shape=(201, 2, 2), dtype="float32"),
    }
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-h5", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--task6-labels",
        type=Path,
        nargs="+",
        required=True,
        help="task6_ground_truth.csv files covering all 10,000 designs.",
    )
    parser.add_argument(
        "--task7-labels",
        type=Path,
        nargs="+",
        required=True,
        help="task7_ground_truth.csv files covering all 10,000 designs.",
    )
    parser.add_argument(
        "--panel-dir",
        type=Path,
        required=True,
        help="Directory with the official evaluation panels (task*_ground_truth.csv).",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        required=True,
        help="Directory with official_test_ids.txt and the adaptation split ID lists.",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def decode_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def read_csv_rows(paths: list[Path]) -> list[dict[str, str]]:
    csv.field_size_limit(sys.maxsize)
    rows: list[dict[str, str]] = []
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def grid_from_tokens(tokens: str) -> np.ndarray:
    lines = [line for line in tokens.splitlines() if line and not line.startswith("<")]
    return np.array([[int(ch) for ch in line] for line in lines], dtype=np.uint8)


def load_labels(
    task6_paths: list[Path], task7_paths: list[Path]
) -> tuple[dict[str, dict[str, bool]], dict[str, str]]:
    flags: dict[str, dict[str, bool]] = {}
    for row in read_csv_rows(task6_paths):
        if row["design_id"] in flags:
            raise ValueError(f"Duplicate T6 label for {row['design_id']}")
        flags[row["design_id"]] = {flag: row[flag] == "true" for flag in FEATURE_FLAGS}

    response_types: dict[str, str] = {}
    for row in read_csv_rows(task7_paths):
        if row["design_id"] in response_types:
            raise ValueError(f"Duplicate T7 label for {row['design_id']}")
        if row["response_type"] not in RESPONSE_TYPES:
            raise ValueError(f"Unknown response_type {row['response_type']!r}")
        response_types[row["design_id"]] = row["response_type"]
    return flags, response_types


def load_designs(raw_paths: list[Path]) -> tuple[list[dict[str, object]], np.ndarray]:
    designs: list[dict[str, object]] = []
    reference_freq: np.ndarray | None = None
    for path in raw_paths:
        with h5py.File(path, "r") as h5_file:
            for category in CATEGORIES:
                group = h5_file[f"categories/{category}"]
                freq = group["freq_Hz"][()]
                if reference_freq is None:
                    reference_freq = freq
                elif not np.array_equal(freq, reference_freq):
                    raise ValueError(f"{path}:{category} uses a different frequency grid")
                arrays = {
                    name: group[name][()]
                    for name in ("s_real", "s_imag", "s_mag_db", "s_phase_rad", "image_binary")
                }
                for index, raw_id in enumerate(group["design_ids"][()]):
                    designs.append(
                        {
                            "design_id": decode_text(raw_id),
                            "category": category,
                            "image_bytes": bytes(group["image"][index]),
                            "primitives": decode_text(group["svg"][index]),
                            "geometry_tokens": decode_text(group["geometry_tokens"][index]),
                            "grid": arrays["image_binary"][index, 0],
                            **{
                                name: arrays[name][index]
                                for name in ("s_real", "s_imag", "s_mag_db", "s_phase_rad")
                            },
                        }
                    )
    assert reference_freq is not None
    return designs, reference_freq


def check_corpus(
    designs: list[dict[str, object]],
    freq: np.ndarray,
    flags: dict[str, dict[str, bool]],
    response_types: dict[str, str],
    test_ids: set[str],
) -> dict[str, object]:
    ids = [design["design_id"] for design in designs]
    report: dict[str, object] = {}

    if len(ids) != 10_000 or len(set(ids)) != 10_000:
        raise ValueError(f"Expected 10,000 unique design IDs, found {len(set(ids))}/{len(ids)}")
    per_category = Counter(design["category"] for design in designs)
    if set(per_category.values()) != {2_000}:
        raise ValueError(f"Unbalanced categories: {dict(per_category)}")
    if len({design["primitives"] for design in designs}) != 10_000:
        raise ValueError("Primitive geometries are not all distinct")

    if freq.shape != (201,) or freq[0] != 1e9 or freq[-1] != 10e9:
        raise ValueError(f"Unexpected frequency grid {freq[0]}..{freq[-1]} ({freq.shape})")

    max_mag_error = 0.0
    for design in designs:
        real, imag = design["s_real"], design["s_imag"]
        if not all(np.isfinite(design[name]).all() for name in ("s_real", "s_imag", "s_mag_db", "s_phase_rad")):
            raise ValueError(f"Non-finite S-parameters in {design['design_id']}")
        recomputed = 20.0 * np.log10(np.hypot(real.astype(np.float64), imag.astype(np.float64)))
        max_mag_error = max(max_mag_error, float(np.abs(recomputed - design["s_mag_db"]).max()))
        if not np.array_equal(grid_from_tokens(design["geometry_tokens"]), design["grid"]):
            raise ValueError(f"Occupancy grid and geometry tokens disagree for {design['design_id']}")
    if max_mag_error > MAG_DB_TOLERANCE:
        raise ValueError(f"Magnitude recomputation error {max_mag_error:.3g} dB exceeds tolerance")

    missing_flags = set(ids) - set(flags)
    missing_types = set(ids) - set(response_types)
    if missing_flags or missing_types:
        raise ValueError(
            f"Missing labels: {len(missing_flags)} T6, {len(missing_types)} T7 (e.g. "
            f"{sorted(missing_flags | missing_types)[:3]})"
        )
    if not test_ids <= set(ids) or len(test_ids) != 1_000:
        raise ValueError("Official test IDs are not a 1,000-design subset of the corpus")
    test_per_category = Counter(d["category"] for d in designs if d["design_id"] in test_ids)
    if set(test_per_category.values()) != {200}:
        raise ValueError(f"Unbalanced test split: {dict(test_per_category)}")

    report["designs"] = len(ids)
    report["per_category"] = dict(sorted(per_category.items()))
    report["test_per_category"] = dict(sorted(test_per_category.items()))
    report["max_mag_db_recompute_error"] = max_mag_error
    report["response_types"] = dict(sorted(Counter(response_types[i] for i in ids).items()))
    report["response_types_test"] = dict(
        sorted(Counter(response_types[i] for i in ids if i in test_ids).items())
    )
    return report


def check_panels_agree(
    panel_dir: Path,
    flags: dict[str, dict[str, bool]],
    response_types: dict[str, str],
    test_ids: set[str],
) -> None:
    task6_panel = read_csv_rows([panel_dir / "task6_ground_truth.csv"])
    task7_panel = read_csv_rows([panel_dir / "task7_ground_truth.csv"])
    for rows in (task6_panel, task7_panel):
        if {row["design_id"] for row in rows} != test_ids:
            raise ValueError("Evaluation panel IDs differ from official_test_ids.txt")
    for row in task6_panel:
        expected = {flag: row[flag] == "true" for flag in FEATURE_FLAGS}
        if flags[row["design_id"]] != expected:
            raise ValueError(f"T6 flags differ from the evaluation panel for {row['design_id']}")
    for row in task7_panel:
        if response_types[row["design_id"]] != row["response_type"]:
            raise ValueError(f"T7 label differs from the evaluation panel for {row['design_id']}")


def to_records(
    designs: list[dict[str, object]],
    freq: np.ndarray,
    flags: dict[str, dict[str, bool]],
    response_types: dict[str, str],
):
    freq_list = freq.tolist()
    for design in sorted(designs, key=lambda d: d["design_id"]):
        PILImage.open(io.BytesIO(design["image_bytes"])).verify()
        yield {
            "design_id": design["design_id"],
            "category": design["category"],
            "response_type": response_types[design["design_id"]],
            **flags[design["design_id"]],
            "image": {"bytes": design["image_bytes"], "path": f"{design['design_id']}.png"},
            "primitives": design["primitives"],
            "grid": design["grid"],
            "frequency_hz": freq_list,
            "s_real": design["s_real"],
            "s_imag": design["s_imag"],
            "s_mag_db": design["s_mag_db"],
            "s_phase_rad": design["s_phase_rad"],
        }


def main() -> int:
    args = parse_args()
    test_ids = set(read_ids(args.splits_dir / "official_test_ids.txt"))
    flags, response_types = load_labels(args.task6_labels, args.task7_labels)
    designs, freq = load_designs(args.raw_h5)
    report = check_corpus(designs, freq, flags, response_types, test_ids)
    check_panels_agree(args.panel_dir, flags, response_types, test_ids)

    data_dir = args.out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for split, keep in (("train", lambda d: d["design_id"] not in test_ids),
                        ("test", lambda d: d["design_id"] in test_ids)):
        subset = [design for design in designs if keep(design)]
        dataset = Dataset.from_generator(
            to_records,
            features=FEATURES,
            gen_kwargs={
                "designs": subset,
                "freq": freq,
                "flags": flags,
                "response_types": response_types,
            },
        )
        dataset.to_parquet(str(data_dir / f"{split}-00000-of-00001.parquet"))
        report[f"{split}_rows"] = len(dataset)

    # Panels are stored as Parquet with every column kept as the exact CSV text,
    # so design IDs keep their leading zeros and values match the evaluator input.
    (args.out_dir / "benchmark").mkdir(exist_ok=True)
    for name in PANEL_FILES:
        table = pa.Table.from_pylist(read_csv_rows([args.panel_dir / name]))
        pq.write_table(table, args.out_dir / "benchmark" / name.replace(".csv", ".parquet"))
    (args.out_dir / "splits").mkdir(exist_ok=True)
    for name in SPLIT_FILES:
        shutil.copy2(args.splits_dir / name, args.out_dir / "splits" / name)

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
