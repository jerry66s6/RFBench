#!/usr/bin/env python3
"""Verify evaluation panels, split exclusions and required sources.

Run `python scripts/download_data.py` first to fetch the panels and images.
"""

from __future__ import annotations

import csv
from collections import Counter
import gzip
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
EXCLUDED_SUFFIXES = {".h5", ".hdf5", ".safetensors", ".parquet", ".log", ".pyc"}
def count_csv(path: Path) -> int:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def official_test_ids() -> set[str]:
    return {
        line.strip()
        for line in (ROOT / "data" / "splits" / "official_test_ids.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    }


def verify_counts() -> None:
    counts = json.loads((ROOT / "data" / "expected_counts.json").read_text())
    for relative, expected in counts["ground_truth"].items():
        actual = count_csv(ROOT / "evaluation" / "ground_truth" / relative)
        if actual != expected:
            raise AssertionError(f"{relative}: expected {expected}, found {actual}")
    for relative, expected in counts.get("audits", {}).items():
        actual = count_csv(ROOT / relative)
        if actual != expected:
            raise AssertionError(f"{relative}: expected {expected}, found {actual}")
    images = list((ROOT / "data" / "images").glob("*.png"))
    if len(images) != counts["images"]:
        raise AssertionError(
            f"Expected {counts['images']} held-out images, found {len(images)}"
        )
    heldout_path = ROOT / "data" / "heldout_1000" / "index.csv"
    with heldout_path.open(encoding="utf-8-sig", newline="") as handle:
        heldout_rows = list(csv.DictReader(handle))
    if len(heldout_rows) != counts["heldout_index_rows"]:
        raise AssertionError("Held-out index row count differs from expected_counts.json")
    if len({row["design_id"] for row in heldout_rows}) != len(heldout_rows):
        raise AssertionError("Held-out index contains duplicate design identifiers")
    category_counts = Counter(row["category"] for row in heldout_rows)
    if set(category_counts.values()) != {200} or len(category_counts) != 5:
        raise AssertionError(f"Held-out categories are not 5 x 200: {category_counts}")
    official_ids = official_test_ids()
    if {row["design_id"] for row in heldout_rows} != official_ids:
        raise AssertionError("Held-out index differs from official_test_ids.txt")
    for row in heldout_rows:
        image_path = ROOT / "data" / "images" / row["image_filename"]
        if not image_path.is_file():
            raise AssertionError(f"Missing held-out image: {row['image_filename']}")

    test_path = ROOT / "RFbench_sft" / "data_converted" / "test.jsonl.gz"
    sft_test_examples = 0
    with gzip.open(test_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            sft_test_examples += 1
            row = json.loads(line)
            image = row.get("image")
            if not image:
                continue
            expected = f"../data/images/{row['category']}__{row['design_id']}.png"
            if image != expected:
                raise AssertionError(
                    f"Noncanonical SFT image reference for {row['id']}: {image}"
                )
            if not (ROOT / "RFbench_sft" / image).resolve().is_file():
                raise AssertionError(f"Missing SFT image for {row['id']}: {image}")
    if sft_test_examples != counts["sft_test_examples"]:
        raise AssertionError(
            "Compressed SFT test example count differs from expected_counts.json"
        )


def verify_panel_payloads() -> None:
    ground_truth = ROOT / "evaluation" / "ground_truth"
    official_ids = official_test_ids()
    filenames = (
        "task1_ground_truth.csv",
        "task2a_ground_truth.csv",
        "task2b_ground_truth.csv",
        "task3_ground_truth.csv",
        "task6_ground_truth.csv",
        "task7_ground_truth.csv",
    )
    rows_by_file = {
        filename: read_csv_rows(ground_truth / filename) for filename in filenames
    }
    for filename, rows in rows_by_file.items():
        design_ids = {row["design_id"] for row in rows}
        if len(rows) != 1000 or design_ids != official_ids:
            raise AssertionError(
                f"{filename} does not contain the exact official 1,000-design panel"
            )

    required_spec_keys = {
        "response_type",
        "freq_min_GHz",
        "freq_max_GHz",
        "frequency_windows",
        "sample_points",
        "point_sets",
    }
    for row in rows_by_file["task1_ground_truth.csv"]:
        spec = json.loads(row["spec"])
        if not required_spec_keys.issubset(spec):
            raise AssertionError(f"Incomplete T1 specification: {row['design_id']}")

    for filename in ("task2a_ground_truth.csv", "task2b_ground_truth.csv"):
        for row in rows_by_file[filename]:
            token_rows = row["target_token"].strip().splitlines()
            if (
                len(token_rows) != 16
                or any(len(line) != 16 or set(line) - {"0", "1"} for line in token_rows)
            ):
                raise AssertionError(
                    f"Invalid 16 x 16 target in {filename}: {row['design_id']}"
                )
            if filename == "task2a_ground_truth.csv" and not row["primitives"].strip():
                raise AssertionError(f"Missing layout primitives: {row['design_id']}")
            if filename == "task2b_ground_truth.csv":
                expected = f"{row['category']}__{row['design_id']}.png"
                if row["image_filename"] != expected:
                    raise AssertionError(
                        f"Noncanonical T2b image name: {row['design_id']}"
                    )

    s_names = {"S11", "S12", "S21", "S22"}
    representations = {
        "gt_smagdb_sphase": ("s_mag_db", "s_phase_rad"),
        "gt_sreal_simg": ("s_real", "s_imag"),
    }
    for row in rows_by_file["task3_ground_truth.csv"]:
        frequency = json.loads(row["frequency_ghz"])
        if (
            int(row["frequency_count"]) != 201
            or len(frequency) != 201
            or not math.isclose(float(frequency[0]), 1.0)
            or not math.isclose(float(frequency[-1]), 10.0)
        ):
            raise AssertionError(f"Invalid T3 frequency grid: {row['design_id']}")
        for field, groups in representations.items():
            payload = json.loads(row[field])
            if payload.get("frequency_ghz") != frequency:
                raise AssertionError(
                    f"T3 frequency mismatch in {field}: {row['design_id']}"
                )
            for group in groups:
                values_by_s = payload.get(group, {})
                if set(values_by_s) != s_names:
                    raise AssertionError(
                        f"Missing T3 channels in {field}/{group}: {row['design_id']}"
                    )
                for s_name, values in values_by_s.items():
                    if len(values) != 201 or any(
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(float(value))
                        for value in values
                    ):
                        raise AssertionError(
                            f"Invalid T3 values in {field}/{group}/{s_name}: "
                            f"{row['design_id']}"
                        )

    task5_rows = read_csv_rows(ground_truth / "task5_ground_truth.csv")
    task5_ids = {
        line.strip()
        for line in (ROOT / "data" / "splits" / "task5_eval_100_ids.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    }
    if (
        len(task5_rows) != 100
        or {row["design_id"] for row in task5_rows} != task5_ids
        or {row["current_design_id"] for row in task5_rows} != task5_ids
        or len({row["sample_id"] for row in task5_rows}) != 100
    ):
        raise AssertionError(
            "T5 does not contain the exact 100-design panel with unique sample IDs"
        )
    positives = 0
    for row in task5_rows:
        if not row["design"].strip():
            raise AssertionError(f"Missing T5 design: {row['design_id']}")
        improve = row["should_improve"].strip().lower()
        if improve not in {"true", "false"}:
            raise AssertionError(f"Invalid T5 label: {row['design_id']}")
        positives += improve == "true"
        spec = json.loads(row["spec"])
        if not required_spec_keys.issubset(spec):
            raise AssertionError(f"Incomplete T5 specification: {row['design_id']}")
        response = json.loads(row["sparameters"])
        frequency = response.get("frequency_ghz", [])
        if len(frequency) != 201:
            raise AssertionError(f"Invalid T5 frequency grid: {row['design_id']}")
        for group in ("s_mag_db", "s_phase_rad"):
            values_by_s = response.get(group, {})
            if set(values_by_s) != s_names:
                raise AssertionError(
                    f"Missing T5 channels in {group}: {row['design_id']}"
                )
            for s_name, values in values_by_s.items():
                if len(values) != 201 or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                    for value in values
                ):
                    raise AssertionError(
                        f"Invalid T5 values in {group}/{s_name}: {row['design_id']}"
                    )
    if positives != 64:
        raise AssertionError(f"T5 label balance changed: expected 64 positives, found {positives}")


def verify_required_sources() -> None:
    required = (
        "task1/code/build_task1_dataset.py",
        "task1/code/prompt_t1a.py",
        "task1/code/prompt_t1b.py",
        "task2/code/build_task2_dataset.py",
        "task2/code/prompt_t2a.py",
        "task2/code/prompt_t2b.py",
        "task3/code/build_task3_dataset.py",
        "task3/code/prompt_t3a.py",
        "task3/code/prompt_t3b.py",
        "task4/code/build_task4_outputs.py",
        "task5/code/build_task5_dataset.py",
        "task5/code/prompt_t5.py",
        "task6/code/build_task6_dataset.py",
        "task6/code/prompt_t6a.py",
        "task6/code/prompt_t6b.py",
        "task7/code/build_task7_dataset.py",
        "task7/code/prompt_t7.py",
        "evaluation/evaluate_metrics.py",
        "evaluation/rfbench_eval/task5.py",
        "evaluation/rfbench_eval/task5_improvement.py",
        "evaluation/verify_task5_improvement.py",
        "Reinforcement_learning/src/rewards/parse_outputs.py",
        "Reinforcement_learning/src/rewards/reward_router.py",
        "Reinforcement_learning/src/utils/build_verl_parquet.py",
        "RFbench_sft/scripts/build_sft_dataset.py",
        "RFbench_sft/scripts/train_lora_sft.py",
        "Data_Generation/configs/dataset_2port_ro4003c.json",
        "Data_Generation/nl_rf_agent/dataset/generate_designs.py",
        "Data_Generation/nl_rf_agent/dataset/quality_control.py",
    )
    missing = [relative for relative in required if not (ROOT / relative).is_file()]
    if missing:
        raise AssertionError(f"Required source files are missing: {missing}")


def main() -> None:
    verify_counts()
    verify_panel_payloads()
    verify_required_sources()
    print("Data and panel checks passed.")


if __name__ == "__main__":
    main()
