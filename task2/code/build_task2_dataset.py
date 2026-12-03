#!/usr/bin/env python3
"""Build Task 2 inference datasets from RFbench raw_data.h5.

Task 2 predicts binary geometry tokens from either primitive geometry text
or layout images. The raw file stores the same target geometry in two forms:
``geometry_tokens`` as tagged text and ``image_binary`` as a 1x16x16 mask.
This builder validates that they match, then writes plain 0/1 token grids.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import h5py
import numpy as np


TASK2_ROOT = Path(__file__).resolve().parents[1]
RFBENCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_H5 = RFBENCH_ROOT / "raw_data.h5"
DEFAULT_OUTPUT_H5 = TASK2_ROOT / "dataset" / "task2.h5"
DEFAULT_TASK2A_CSV = TASK2_ROOT / "dataset" / "task2a.csv"
DEFAULT_TASK2B_CSV = TASK2_ROOT / "dataset" / "task2b.csv"
DEFAULT_IMAGE_DIR = TASK2_ROOT / "dataset" / "images"

TEXT_DTYPE = h5py.string_dtype(encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract Task 2 primitive/image inputs and plain binary geometry "
            "targets from raw_data.h5."
        )
    )
    parser.add_argument(
        "--raw-h5",
        type=Path,
        default=DEFAULT_RAW_H5,
        help=f"Input raw_data.h5. Default: {DEFAULT_RAW_H5}",
    )
    parser.add_argument(
        "--output-h5",
        type=Path,
        default=DEFAULT_OUTPUT_H5,
        help=f"Output compact HDF5. Default: {DEFAULT_OUTPUT_H5}",
    )
    parser.add_argument(
        "--task2a-csv",
        type=Path,
        default=DEFAULT_TASK2A_CSV,
        help=f"Output Task 2a CSV. Default: {DEFAULT_TASK2A_CSV}",
    )
    parser.add_argument(
        "--task2b-csv",
        type=Path,
        default=DEFAULT_TASK2B_CSV,
        help=f"Output Task 2b CSV. Default: {DEFAULT_TASK2B_CSV}",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=DEFAULT_IMAGE_DIR,
        help=f"Directory for exported Task 2b PNG images. Default: {DEFAULT_IMAGE_DIR}",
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
        help="Replace existing CSV/HDF5 files and overwrite matching PNG files.",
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


def geometry_token_to_flat(token: str) -> str:
    lines = [
        line.strip()
        for line in token.strip().splitlines()
        if line.strip() and not line.strip().startswith("<")
    ]
    flat = "".join(lines)
    if not flat or any(char not in "01" for char in flat):
        raise ValueError("geometry_tokens must contain only 0/1 rows between tags.")
    return flat


def image_binary_to_lines(image_binary: np.ndarray) -> list[str]:
    if image_binary.ndim != 3 or image_binary.shape[0] != 1:
        raise ValueError(f"Expected image_binary shape (1, rows, cols), got {image_binary.shape}.")
    mask = image_binary[0].astype(np.uint8, copy=False)
    unique_values = set(np.unique(mask).astype(int).tolist())
    if not unique_values.issubset({0, 1}):
        raise ValueError(f"image_binary must contain only 0/1 values, got {sorted(unique_values)}.")
    return ["".join(str(int(value)) for value in row) for row in mask]


def sample_id(category: str, design_id: str) -> str:
    return f"{category}__{design_id}"


def ensure_outputs_can_be_written(
    file_paths: list[Path],
    image_dir: Path,
    overwrite: bool,
) -> None:
    existing_files = [path for path in file_paths if path.exists()]
    if existing_files and not overwrite:
        joined = "\n".join(str(path) for path in existing_files)
        raise FileExistsError(f"Output file(s) already exist; pass --overwrite:\n{joined}")

    existing_images = list(image_dir.glob("*.png")) if image_dir.exists() else []
    if existing_images and not overwrite:
        raise FileExistsError(
            f"Image directory already contains PNG files; pass --overwrite:\n{image_dir}"
        )

    for path in file_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def create_text_dataset(group: h5py.Group, name: str, values: list[str]) -> h5py.Dataset:
    return group.create_dataset(
        name,
        data=np.asarray(values, dtype=object),
        dtype=TEXT_DTYPE,
    )


def build_dataset(args: argparse.Namespace) -> int:
    raw_h5 = args.raw_h5.resolve()
    output_h5 = args.output_h5.resolve()
    task2a_csv = args.task2a_csv.resolve()
    task2b_csv = args.task2b_csv.resolve()
    image_dir = args.image_dir.resolve()

    if not raw_h5.exists():
        raise FileNotFoundError(f"Input raw HDF5 not found: {raw_h5}")
    ensure_outputs_can_be_written(
        [output_h5, task2a_csv, task2b_csv],
        image_dir=image_dir,
        overwrite=args.overwrite,
    )

    task2a_rows: list[dict[str, object]] = []
    task2b_rows: list[dict[str, object]] = []
    sample_ids: list[str] = []
    design_ids: list[str] = []
    categories: list[str] = []
    primitives: list[str] = []
    image_paths: list[str] = []
    image_filenames: list[str] = []
    target_tokens: list[str] = []
    target_token_flats: list[str] = []
    image_binaries: list[np.ndarray] = []
    source_category_indices: list[int] = []
    source_design_indices: list[int] = []

    rows = 0
    cols = 0
    mismatches = 0

    with h5py.File(raw_h5, "r") as raw_file:
        category_names = read_category_names(raw_file)
        stop_after = args.limit_designs

        for category_index, category in enumerate(category_names):
            group = raw_file["categories"][category]
            count = int(group["design_ids"].shape[0])

            for source_index in range(count):
                if stop_after is not None and len(sample_ids) >= stop_after:
                    break

                design_id = decode_h5_text(group["design_ids"][source_index])
                sid = sample_id(category, design_id)
                primitive_text = decode_h5_text(group["svg"][source_index])
                image_binary = np.asarray(group["image_binary"][source_index], dtype=np.uint8)
                token_lines = image_binary_to_lines(image_binary)
                token = "\n".join(token_lines)
                token_flat = "".join(token_lines)

                geometry_token = decode_h5_text(group["geometry_tokens"][source_index])
                geometry_flat = geometry_token_to_flat(geometry_token)
                if geometry_flat != token_flat:
                    mismatches += 1
                    raise ValueError(
                        f"{sid}: geometry_tokens does not match flattened image_binary."
                    )

                if rows == 0 and cols == 0:
                    rows = image_binary.shape[1]
                    cols = image_binary.shape[2]
                elif (rows, cols) != (image_binary.shape[1], image_binary.shape[2]):
                    raise ValueError(
                        f"{sid}: inconsistent token shape {image_binary.shape[1:]}; "
                        f"expected {(rows, cols)}."
                    )

                if "image_filenames" in group:
                    image_filename = decode_h5_text(group["image_filenames"][source_index])
                else:
                    image_filename = f"{sid}.png"
                image_path = image_dir / image_filename
                image_path.write_bytes(bytes(group["image"][source_index]))
                relative_image_path = image_path.relative_to(task2b_csv.parent).as_posix()

                row_base = {
                    "sample_id": sid,
                    "design_id": design_id,
                    "category": category,
                    "design_index": len(sample_ids),
                    "source_index": source_index,
                    "image_filename": image_filename,
                    "target_token": token,
                    "target_token_flat": token_flat,
                }
                task2a_rows.append({"primitives": primitive_text, **row_base})
                task2b_rows.append({"input": relative_image_path, **row_base})

                sample_ids.append(sid)
                design_ids.append(design_id)
                categories.append(category)
                primitives.append(primitive_text)
                image_paths.append(relative_image_path)
                image_filenames.append(image_filename)
                target_tokens.append(token)
                target_token_flats.append(token_flat)
                image_binaries.append(image_binary)
                source_category_indices.append(category_index)
                source_design_indices.append(source_index)

            if stop_after is not None and len(sample_ids) >= stop_after:
                break

    with h5py.File(output_h5, "w") as output_file:
        output_file.attrs["schema_version"] = "rfbench_task2_dataset_v1"
        output_file.attrs["source_h5"] = str(raw_h5)
        output_file.attrs["count"] = len(sample_ids)
        output_file.attrs["rows"] = rows
        output_file.attrs["cols"] = cols
        output_file.attrs["target_token_format"] = "plain 0/1 rows, no GEOM tags"
        output_file.attrs["validated_geometry_token_matches_image_binary"] = True
        output_file.attrs["geometry_image_binary_mismatches"] = mismatches
        output_file.attrs["task2a_input_column"] = "primitives"
        output_file.attrs["task2b_input_column"] = "input"

        create_text_dataset(output_file, "sample_id", sample_ids)
        create_text_dataset(output_file, "design_id", design_ids)
        create_text_dataset(output_file, "category", categories)
        create_text_dataset(output_file, "primitives", primitives)
        create_text_dataset(output_file, "image_path", image_paths)
        create_text_dataset(output_file, "image_filename", image_filenames)
        create_text_dataset(output_file, "target_token", target_tokens)
        create_text_dataset(output_file, "target_token_flat", target_token_flats)
        output_file.create_dataset(
            "image_binary",
            data=np.stack(image_binaries).astype(np.uint8, copy=False),
            compression="gzip",
            compression_opts=4,
        )
        output_file.create_dataset(
            "source_category_index",
            data=np.asarray(source_category_indices, dtype=np.int32),
        )
        output_file.create_dataset(
            "source_design_index",
            data=np.asarray(source_design_indices, dtype=np.int32),
        )

    task2a_fieldnames = [
        "primitives",
        "sample_id",
        "design_id",
        "category",
        "design_index",
        "source_index",
        "image_filename",
        "target_token",
        "target_token_flat",
    ]
    task2b_fieldnames = [
        "input",
        "sample_id",
        "design_id",
        "category",
        "design_index",
        "source_index",
        "image_filename",
        "target_token",
        "target_token_flat",
    ]
    write_csv(task2a_csv, task2a_fieldnames, task2a_rows)
    write_csv(task2b_csv, task2b_fieldnames, task2b_rows)

    print(f"designs: {len(sample_ids)}")
    print(f"token shape: {rows}x{cols}")
    print("geometry_tokens/image_binary mismatches: 0")
    print(f"wrote {output_h5}")
    print(f"wrote {task2a_csv}")
    print(f"wrote {task2b_csv}")
    print(f"wrote PNG images to {image_dir}")
    return 0


def main() -> int:
    return build_dataset(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
