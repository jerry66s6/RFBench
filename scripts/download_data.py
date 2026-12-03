#!/usr/bin/env python3
"""Download the RFBench evaluation data from Hugging Face into the repository layout.

Writes:
  evaluation/ground_truth/task*_ground_truth.csv   official evaluation panels
  data/images/<category>__<design_id>.png           the 1,000 held-out layout images
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

REPO_ID = "Jerry1030/RFBench"
ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-id", default=REPO_ID)
    parser.add_argument("--revision", default=None, help="Dataset branch, tag or commit.")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root to populate.")
    return parser.parse_args()


def write_panels(snapshot: Path, root: Path) -> int:
    out_dir = root / "evaluation" / "ground_truth"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted((snapshot / "benchmark").glob("*.parquet"))
    for path in paths:
        table = pq.read_table(path)
        with (out_dir / f"{path.stem}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=table.column_names)
            writer.writeheader()
            writer.writerows(table.to_pylist())
    return len(paths)


def write_test_images(snapshot: Path, root: Path) -> int:
    out_dir = root / "data" / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for path in sorted((snapshot / "data").glob("test-*.parquet")):
        table = pq.read_table(path, columns=["design_id", "category", "image"])
        for row in table.to_pylist():
            name = f"{row['category']}__{row['design_id']}.png"
            (out_dir / name).write_bytes(row["image"]["bytes"])
            count += 1
    return count


def main() -> int:
    args = parse_args()
    snapshot = Path(
        snapshot_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            revision=args.revision,
            allow_patterns=["benchmark/*.parquet", "data/test-*.parquet"],
        )
    )
    panels = write_panels(snapshot, args.root)
    images = write_test_images(snapshot, args.root)
    print(f"Wrote {panels} evaluation panels and {images} images.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
