#!/usr/bin/env python3
"""Verify packaged Task 5 paired ADS improvement metrics and summaries."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import median
from typing import Any, Iterable


S_KEYS = ("S11", "S12", "S21", "S22")
THRESHOLDS_DB = (1.0, 2.0, 3.0)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def number(row: dict[str, str], field: str) -> float | None:
    value = row.get(field, "").strip()
    return float(value) if value else None


def finite_mean(values: Iterable[float | None]) -> float | None:
    finite = [
        float(value)
        for value in values
        if value is not None and math.isfinite(float(value))
    ]
    return sum(finite) / len(finite) if finite else None


def finite_median(values: Iterable[float | None]) -> float | None:
    finite = [
        float(value)
        for value in values
        if value is not None and math.isfinite(float(value))
    ]
    return median(finite) if finite else None


def threshold_label(threshold: float) -> str:
    return f"{threshold:g}"


def assert_close(actual: str, expected: Any, context: str) -> None:
    if isinstance(expected, str):
        if actual != expected:
            raise AssertionError(
                f"{context}: expected {expected!r}, found {actual!r}"
            )
        return
    if expected is None:
        if actual != "":
            raise AssertionError(f"{context}: expected blank, found {actual!r}")
        return
    if actual == "" or not math.isclose(
        float(actual),
        float(expected),
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise AssertionError(
            f"{context}: expected {expected!r}, found {actual!r}"
        )


def verify_detail_rows(rows: list[dict[str, str]]) -> None:
    seen: set[tuple[str, str]] = set()
    for row in rows:
        key = (row["output_group"], row["subset_id"])
        if key in seen:
            raise AssertionError(f"Duplicate Task 5 redesign candidate: {key}")
        seen.add(key)
        if row["simulation_attempted"] != "1":
            raise AssertionError(f"Unattempted row in Stage B metrics: {key}")
        if row["simulation_success"] == "0":
            if row["improvement_evaluable"] != "0" or not row["evaluation_error"]:
                raise AssertionError(f"Invalid failed-simulation record: {key}")
            continue
        if row["simulation_success"] != "1" or row["improvement_evaluable"] != "1":
            raise AssertionError(f"Invalid simulation flags: {key}")
        if row["evaluation_error"]:
            raise AssertionError(f"Unexpected evaluation error for {key}")

        original = number(row, "original_specification_error_db")
        improved = number(row, "improved_specification_error_db")
        delta = number(row, "delta_specification_error_db")
        if original is None or improved is None or delta is None:
            raise AssertionError(f"Missing primary paired metric: {key}")
        if not math.isclose(delta, original - improved, rel_tol=1e-12, abs_tol=1e-12):
            raise AssertionError(f"Incorrect delta specification error: {key}")
        expected_success = int(delta > 0.0)
        if int(row["improvement_success"]) != expected_success:
            raise AssertionError(f"Incorrect improvement-success flag: {key}")

        value_count = int(row["specification_landmark_value_count"])
        partition_count = sum(
            int(row[field])
            for field in (
                "improved_landmark_value_count",
                "worsened_landmark_value_count",
                "tied_landmark_value_count",
            )
        )
        if value_count != partition_count:
            raise AssertionError(f"Landmark-value counts do not reconcile: {key}")
        passivity_rate = number(row, "improved_passivity_valid_frequency_rate")
        if passivity_rate is None or not 0.0 <= passivity_rate <= 1.0:
            raise AssertionError(f"Invalid passivity rate: {key}")


def summarize(
    rows: list[dict[str, str]],
    *,
    total_panel: int,
    gt_positive_count: int,
) -> dict[str, Any]:
    evaluable = [row for row in rows if row["improvement_evaluable"] == "1"]
    attempts = len(rows)
    simulation_successes = len(evaluable)
    successes = sum(int(row["improvement_success"]) for row in evaluable)
    original_mean = finite_mean(
        number(row, "original_specification_error_db") for row in evaluable
    )
    improved_mean = finite_mean(
        number(row, "improved_specification_error_db") for row in evaluable
    )
    result: dict[str, Any] = {
        "stage_b_scope": "stage_a_true_positive_redesigns",
        "stage_b_primary_metric": (
            "all-S landmark MAE in dB; delta=original-improved; positive is better"
        ),
        "stage_b_true_positive_candidates": attempts,
        "stage_b_simulation_successes": simulation_successes,
        "stage_b_simulation_failures": attempts - simulation_successes,
        "stage_b_simulation_run_rate": simulation_successes / attempts,
        "stage_b_improvement_successes": successes,
        "stage_b_improvement_worsenings": sum(
            int(row["improvement_worsened"]) for row in evaluable
        ),
        "stage_b_improvement_ties": sum(
            int(row["improvement_tie"]) for row in evaluable
        ),
        "improvement_success_rate_evaluable": successes / simulation_successes,
        "improvement_success_rate_true_positive_candidates": successes / attempts,
        "end_to_end_improvement_success_rate_gt_positive": (
            successes / gt_positive_count
        ),
        "end_to_end_improvement_success_rate_all_100": successes / total_panel,
        "mean_original_specification_error_db": original_mean,
        "mean_improved_specification_error_db": improved_mean,
        "mean_delta_specification_error_db": finite_mean(
            number(row, "delta_specification_error_db") for row in evaluable
        ),
        "median_delta_specification_error_db": finite_median(
            number(row, "delta_specification_error_db") for row in evaluable
        ),
        "aggregate_relative_specification_error_reduction": (
            (original_mean - improved_mean) / original_mean
            if original_mean is not None
            and improved_mean is not None
            and original_mean > 0.0
            else None
        ),
        "mean_pairwise_relative_specification_error_reduction": finite_mean(
            number(row, "relative_specification_error_reduction")
            for row in evaluable
        ),
        "mean_landmark_value_improvement_rate": finite_mean(
            number(row, "landmark_value_improvement_rate") for row in evaluable
        ),
        "mean_original_s21_specification_error_db": finite_mean(
            number(row, "original_s21_specification_error_db") for row in evaluable
        ),
        "mean_improved_s21_specification_error_db": finite_mean(
            number(row, "improved_s21_specification_error_db") for row in evaluable
        ),
        "mean_delta_s21_specification_error_db": finite_mean(
            number(row, "delta_s21_specification_error_db") for row in evaluable
        ),
        "median_delta_s21_specification_error_db": finite_median(
            number(row, "delta_s21_specification_error_db") for row in evaluable
        ),
        "s21_improvement_success_rate_evaluable": finite_mean(
            number(row, "s21_improvement_success") for row in evaluable
        ),
        "improved_passivity_all_frequencies_rate": finite_mean(
            int(
                float(row["improved_passivity_valid_frequency_rate"])
                >= 1.0
            )
            for row in evaluable
        ),
        "mean_improved_passivity_valid_frequency_rate": finite_mean(
            number(row, "improved_passivity_valid_frequency_rate")
            for row in evaluable
        ),
        "mean_improved_max_singular_value": finite_mean(
            number(row, "improved_max_singular_value") for row in evaluable
        ),
        "mean_improved_complex_reciprocity_mae": finite_mean(
            number(row, "improved_complex_reciprocity_mae") for row in evaluable
        ),
    }
    for key in S_KEYS:
        for state in ("original", "improved", "delta"):
            field = f"{state}_{key}_specification_error_db"
            result[f"mean_{field}"] = finite_mean(
                number(row, field) for row in evaluable
            )
    for threshold in THRESHOLDS_DB:
        label = threshold_label(threshold)
        for state in ("original", "improved", "delta"):
            field = f"{state}_landmark_within_{label}db_rate"
            result[f"mean_{field}"] = finite_mean(
                number(row, field) for row in evaluable
            )
        for scope in ("spec", "s21_spec"):
            for state in ("original", "improved"):
                field = f"{state}_strict_{scope}_success_within_{label}db"
                result[f"{field}_rate_evaluable"] = finite_mean(
                    number(row, field) for row in evaluable
                )
    return result


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics",
        type=Path,
        default=root / "evaluation" / "reported_results"
        / "task5_100_improvement_metrics.csv",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=root / "evaluation" / "reported_results"
        / "task5_100_sample_summary.csv",
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=root / "evaluation" / "ground_truth" / "task5_ground_truth.csv",
    )
    args = parser.parse_args()

    metric_rows = read_rows(args.metrics)
    summary_rows = {
        row["output_group"]: row for row in read_rows(args.summary)
    }
    ground_truth_rows = read_rows(args.ground_truth)
    total_panel = len(ground_truth_rows)
    gt_positive_count = sum(
        str(row.get("should_improve", "")).strip().lower()
        in {"1", "true", "yes", "y"}
        for row in ground_truth_rows
    )
    if total_panel != 100 or gt_positive_count != 64:
        raise AssertionError(
            "Task 5 ground truth must contain 100 cases with 64 positives."
        )

    verify_detail_rows(metric_rows)
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in metric_rows:
        grouped.setdefault(row["output_group"], []).append(row)
    if {group: len(rows) for group, rows in grouped.items()} != {
        "AnalogLLM_T5": 63,
        "Claude_T5": 64,
        "GPT54mini_T5": 56,
        "Llama_T5": 64,
        "Qwen3_GRPO_T5": 52,
        "Qwen3_SFT_T5": 50,
        "Qwen3_T5": 44,
    }:
        raise AssertionError("Unexpected Task 5 Stage B candidate counts.")

    for group, rows in sorted(grouped.items()):
        expected = summarize(
            rows,
            total_panel=total_panel,
            gt_positive_count=gt_positive_count,
        )
        reported = summary_rows[group]
        for field, value in expected.items():
            assert_close(reported.get(field, ""), value, f"{group}/{field}")
    print(
        "Task 5 Stage B verification passed for 393 redesign candidates "
        "and 378 paired ADS simulations."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
