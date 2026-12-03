#!/usr/bin/env python3
"""Build Task 6 inference datasets from RFbench raw_data.h5.

Task 6 predicts the dataset category and structural feature flags from either
primitive geometry text or a layout image. The image CSV uses design-ID-based
neutral image names copied from the Task 2 PNG files.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
from pathlib import Path

import h5py
import numpy as np


TASK6_ROOT = Path(__file__).resolve().parents[1]
RFBENCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_H5 = RFBENCH_ROOT / "raw_data.h5"
DEFAULT_TASK2_IMAGE_DIR = RFBENCH_ROOT / "task2" / "dataset" / "images"
DEFAULT_TASK6_1_CSV = TASK6_ROOT / "dataset" / "task6_1.csv"
DEFAULT_TASK6_2_CSV = TASK6_ROOT / "dataset" / "task6_2.csv"
DEFAULT_GROUND_TRUTH_CSV = TASK6_ROOT / "dataset" / "task6_ground_truth.csv"
DEFAULT_IMAGE_DIR = TASK6_ROOT / "dataset" / "images"

FEATURE_COLUMNS = [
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

FEATURE_TARGETS = {
    "edge_connected_random": {
        "feed_to_feed_connected": True,
        "random_walk_backbone": True,
        "rf_center_trace": False,
        "stub_resonator_features": False,
        "left_right_symmetry": False,
        "top_bottom_symmetry": False,
        "rotation_180_symmetry": False,
        "random_fill_texture": True,
        "balanced_mirrored_structure": False,
        "diagonal_connected_blocks": False,
    },
    "microstrip_primitives": {
        "feed_to_feed_connected": True,
        "random_walk_backbone": False,
        "rf_center_trace": True,
        "stub_resonator_features": True,
        "left_right_symmetry": False,
        "top_bottom_symmetry": False,
        "rotation_180_symmetry": False,
        "random_fill_texture": False,
        "balanced_mirrored_structure": False,
        "diagonal_connected_blocks": False,
    },
    "rot180": {
        "feed_to_feed_connected": True,
        "random_walk_backbone": True,
        "rf_center_trace": False,
        "stub_resonator_features": False,
        "left_right_symmetry": False,
        "top_bottom_symmetry": False,
        "rotation_180_symmetry": True,
        "random_fill_texture": True,
        "balanced_mirrored_structure": True,
        "diagonal_connected_blocks": False,
    },
    "symmetric_lr": {
        "feed_to_feed_connected": True,
        "random_walk_backbone": True,
        "rf_center_trace": False,
        "stub_resonator_features": False,
        "left_right_symmetry": True,
        "top_bottom_symmetry": False,
        "rotation_180_symmetry": False,
        "random_fill_texture": True,
        "balanced_mirrored_structure": True,
        "diagonal_connected_blocks": False,
    },
    "symmetric_tb": {
        "feed_to_feed_connected": True,
        "random_walk_backbone": True,
        "rf_center_trace": False,
        "stub_resonator_features": False,
        "left_right_symmetry": False,
        "top_bottom_symmetry": True,
        "rotation_180_symmetry": False,
        "random_fill_texture": True,
        "balanced_mirrored_structure": True,
        "diagonal_connected_blocks": False,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract Task 6 primitive/image inputs and feature/category ground "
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
        "--task6-1-csv",
        type=Path,
        default=DEFAULT_TASK6_1_CSV,
        help=f"Output Task 6.1 CSV. Default: {DEFAULT_TASK6_1_CSV}",
    )
    parser.add_argument(
        "--task6-2-csv",
        type=Path,
        default=DEFAULT_TASK6_2_CSV,
        help=f"Output Task 6.2 CSV. Default: {DEFAULT_TASK6_2_CSV}",
    )
    parser.add_argument(
        "--ground-truth-csv",
        type=Path,
        default=DEFAULT_GROUND_TRUTH_CSV,
        help=f"Output answer key CSV. Default: {DEFAULT_GROUND_TRUTH_CSV}",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=DEFAULT_IMAGE_DIR,
        help=f"Directory for neutral image links. Default: {DEFAULT_IMAGE_DIR}",
    )
    parser.add_argument(
        "--link-mode",
        choices=("copy", "hardlink", "symlink"),
        default="copy",
        help="How to materialize Task 6 images from Task 2 PNG files. Default: copy.",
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


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def bool_string(value: bool) -> str:
    return "true" if value else "false"


def sample_id_from_design_id(design_id: str) -> str:
    return f"task6_{design_id}"


def build_dataset(args: argparse.Namespace) -> int:
    raw_h5 = args.raw_h5.resolve()
    task2_image_dir = args.task2_image_dir.resolve()
    task6_1_csv = args.task6_1_csv.resolve()
    task6_2_csv = args.task6_2_csv.resolve()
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
        [task6_1_csv, task6_2_csv, ground_truth_csv],
        image_dir=image_dir,
        overwrite=args.overwrite,
    )

    task6_1_rows: list[dict[str, object]] = []
    task6_2_rows: list[dict[str, object]] = []
    ground_truth_rows: list[dict[str, object]] = []
    image_counts = {"copy": 0, "hardlink": 0, "symlink": 0}

    with h5py.File(raw_h5, "r") as raw_file:
        category_names = read_category_names(raw_file)
        missing_features = sorted(set(category_names) - set(FEATURE_TARGETS))
        if missing_features:
            raise ValueError(f"Missing feature targets for categories: {missing_features}")

        stop_after = args.limit_designs
        sample_count = 0
        seen_sample_ids: set[str] = set()
        for category in category_names:
            group = raw_file["categories"][category]
            count = int(group["design_ids"].shape[0])

            for source_index in range(count):
                if stop_after is not None and sample_count >= stop_after:
                    break

                design_id = decode_h5_text(group["design_ids"][source_index])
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

                sample_id = sample_id_from_design_id(design_id)
                if sample_id in seen_sample_ids:
                    raise ValueError(f"Duplicate Task 6 sample_id generated: {sample_id}")
                seen_sample_ids.add(sample_id)

                neutral_filename = f"{sample_id}.png"
                neutral_image = image_dir / neutral_filename
                image_mode = materialize_image(source_image, neutral_image, args.link_mode)
                image_counts[image_mode] += 1
                relative_image = neutral_image.relative_to(task6_2_csv.parent).as_posix()

                task6_1_rows.append(
                    {
                        "primitives": primitives,
                        "sample_id": sample_id,
                        "design_id": design_id,
                    }
                )
                task6_2_rows.append(
                    {
                        "input": relative_image,
                        "sample_id": sample_id,
                        "design_id": design_id,
                    }
                )

                feature_targets = FEATURE_TARGETS[category]
                ground_truth_row: dict[str, object] = {
                    "sample_id": sample_id,
                    "design_id": design_id,
                    "category": category,
                }
                for feature in FEATURE_COLUMNS:
                    ground_truth_row[feature] = bool_string(feature_targets[feature])
                ground_truth_rows.append(ground_truth_row)

                sample_count += 1

            if stop_after is not None and sample_count >= stop_after:
                break

    task6_1_fieldnames = ["primitives", "sample_id", "design_id"]
    task6_2_fieldnames = ["input", "sample_id", "design_id"]
    ground_truth_fieldnames = ["sample_id", "design_id", "category", *FEATURE_COLUMNS]

    write_csv(task6_1_csv, task6_1_fieldnames, task6_1_rows)
    write_csv(task6_2_csv, task6_2_fieldnames, task6_2_rows)
    write_csv(ground_truth_csv, ground_truth_fieldnames, ground_truth_rows)

    print(f"samples: {len(ground_truth_rows)}")
    print(f"image files: {image_counts}")
    print(f"wrote {task6_1_csv}")
    print(f"wrote {task6_2_csv}")
    print(f"wrote {ground_truth_csv}")
    print(f"wrote images to {image_dir}")
    return 0


def main() -> int:
    return build_dataset(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
