#!/usr/bin/env python3
"""Validate that an RFbench GRPO folder is self-contained for RunPod."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


EXPECTED_ROWS = {
    "rfbench_grpo_train.parquet": 11_000,
    "rfbench_grpo_eval.parquet": 24_100,
}

REQUIRED_GROUND_TRUTH = {
    "task1": ("target_spec", "gold_primitives"),
    "task2a": ("target_token",),
    "task2b": ("target_token",),
    "task3_1_response_type": ("response_type",),
    "task3_2_response_type": ("response_type",),
    "task3_1_sreal_simg": ("frequency_ghz", "s_real", "s_imag"),
    "task3_2_sreal_simg": ("frequency_ghz", "s_real", "s_imag"),
    "task5": ("target_spec", "current_design", "current_sparameters", "should_improve", "current_design_id"),
    "task6_1": ("category", "detected_features"),
    "task6_2": ("category", "detected_features"),
    "task7": ("response_type",),
}


def parse_args() -> argparse.Namespace:
    default_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=default_root)
    return parser.parse_args()


def require_value(mapping: dict[str, Any], key: str, context: str) -> None:
    if mapping.get(key) is None:
        raise ValueError(f"Missing ground-truth field {key!r} in {context}")


def main() -> None:
    args = parse_args()
    root = args.repo_root.resolve()
    rl_root = root / "Reinforcement_learning"
    parquet_dir = rl_root / "data" / "parquet"
    surrogate = rl_root / "outputs" / "surrogate" / "best_surrogate_real_imag.pt"

    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow is required to validate the GRPO bundle") from exc

    if not surrogate.is_file():
        raise FileNotFoundError(f"Surrogate checkpoint missing: {surrogate}")

    report: dict[str, Any] = {"surrogate_checkpoint": str(surrogate), "datasets": {}}
    all_image_paths: set[str] = set()

    for filename, expected_rows in EXPECTED_ROWS.items():
        path = parquet_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"GRPO parquet missing: {path}")
        table = pq.read_table(path)
        if table.num_rows != expected_rows:
            raise ValueError(f"{filename}: expected {expected_rows} rows, found {table.num_rows}")
        if "images" not in table.column_names:
            raise ValueError(f"{filename}: images column is missing")

        task_counts: Counter[str] = Counter()
        image_references = 0
        for row in table.to_pylist():
            task = row["data_source"]
            task_counts[task] += 1
            ground_truth = row["reward_model"]["ground_truth"]
            context = f"{filename}:{row['extra_info'].get('id')}"
            for key in REQUIRED_GROUND_TRUTH[task]:
                require_value(ground_truth, key, context)

            images = row.get("images") or []
            placeholders = sum(message["content"].count("<image>") for message in row["prompt"])
            if placeholders != len(images):
                raise ValueError(f"Image placeholder/payload mismatch in {context}")
            for payload in images:
                relative_path = Path(payload["image"])
                if not relative_path.parts or relative_path.parts[0] != "Reinforcement_learning":
                    raise ValueError(f"External image path in {context}: {relative_path}")
                if not (root / relative_path).is_file():
                    raise FileNotFoundError(f"Bundled image missing: {root / relative_path}")
                all_image_paths.add(relative_path.as_posix())
                image_references += 1

        report["datasets"][filename] = {
            "rows": table.num_rows,
            "image_references": image_references,
            "task_counts": dict(sorted(task_counts.items())),
        }

    report["unique_bundled_images"] = len(all_image_paths)
    report["ok"] = True
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
