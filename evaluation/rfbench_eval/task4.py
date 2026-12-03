from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any, Iterable

from .common import (
    REFERENCE_MATCH_COLUMNS_TO_DROP,
    S_KEYS,
    drop_columns,
    index_reference,
    lookup_reference,
    mean,
    norm_design_id,
    output_group_fields,
    output_summary_key,
    parse_float,
    parse_json_object,
    read_csv,
    write_csv,
)


def _finite_float_list(value: Any, expected_count: int) -> list[float] | None:
    if not isinstance(value, list) or len(value) != expected_count:
        return None
    parsed: list[float] = []
    for item in value:
        number = parse_float(item)
        if number is None or not math.isfinite(number):
            return None
        parsed.append(number)
    return parsed


def _parse_mag_sweep(
    raw: str,
    expected_count: int,
) -> tuple[list[float] | None, dict[str, list[float]] | None, str]:
    obj = parse_json_object(raw)
    if not isinstance(obj, dict):
        return None, None, "not_json_object"
    frequencies = _finite_float_list(obj.get("frequency_ghz"), expected_count)
    if frequencies is None:
        return None, None, "frequency_length_mismatch"
    branch = obj.get("s_mag_db")
    if not isinstance(branch, dict):
        return None, None, "missing_s_mag_db"
    values: dict[str, list[float]] = {}
    for key in S_KEYS:
        parsed = _finite_float_list(branch.get(key), expected_count)
        if parsed is None:
            return None, None, f"s_mag_db_{key}_length_mismatch"
        values[key] = parsed
    return frequencies, values, ""


def _pearson(a: list[float], b: list[float]) -> float | None:
    if len(a) != len(b) or len(a) < 2:
        return None
    mean_a = sum(a) / len(a)
    mean_b = sum(b) / len(b)
    da = [value - mean_a for value in a]
    db = [value - mean_b for value in b]
    denominator = math.sqrt(sum(value * value for value in da) * sum(value * value for value in db))
    if denominator <= 0:
        return None
    return sum(x * y for x, y in zip(da, db)) / denominator


def _rmse(errors: Iterable[float]) -> float | None:
    values = list(errors)
    if not values:
        return None
    return math.sqrt(sum(value * value for value in values) / len(values))


def _nearest_frequency_index(frequencies: list[float], target: float) -> int | None:
    if not frequencies:
        return None
    index = min(range(len(frequencies)), key=lambda i: abs(frequencies[i] - target))
    return index if abs(frequencies[index] - target) <= 1e-6 else None


def _curve_metrics(
    simulated: dict[str, list[float]],
    target: dict[str, list[float]],
    thresholds: tuple[float, ...],
) -> dict[str, Any]:
    errors_by_key = {
        key: [abs(pred - ref) for pred, ref in zip(simulated[key], target[key])]
        for key in S_KEYS
    }
    all_errors = [error for key in S_KEYS for error in errors_by_key[key]]
    s21_errors = errors_by_key["S21"]
    result: dict[str, Any] = {
        "target_curve_magnitude_db_mae_overall": mean(all_errors),
        "target_curve_magnitude_db_rmse_overall": _rmse(all_errors),
        "target_s21_curve_mae_db": mean(s21_errors),
        "target_s21_curve_rmse_db": _rmse(s21_errors),
        "target_s21_curve_pearson": _pearson(simulated["S21"], target["S21"]),
    }
    for key in S_KEYS:
        result[f"target_curve_magnitude_db_mae_{key}"] = mean(errors_by_key[key])
    for threshold in thresholds:
        result[f"target_s21_curve_within_{threshold:g}db_point_rate"] = mean(
            int(error <= threshold) for error in s21_errors
        )
    return result


def _spec_metrics(
    spec: dict[str, Any],
    frequencies: list[float],
    simulated: dict[str, list[float]],
    thresholds: tuple[float, ...],
) -> tuple[dict[str, Any], str]:
    sample_points = spec.get("sample_points")
    if not isinstance(sample_points, list) or not sample_points:
        return {}, "missing_spec_sample_points"

    landmark_errors: list[float] = []
    landmark_errors_by_key: dict[str, list[float]] = {key: [] for key in S_KEYS}
    for point in sample_points:
        if not isinstance(point, dict):
            return {}, "invalid_spec_sample_point"
        target_frequency = parse_float(point.get("freq_GHz"))
        if target_frequency is None:
            return {}, "missing_spec_sample_frequency"
        frequency_index = _nearest_frequency_index(frequencies, target_frequency)
        if frequency_index is None:
            return {}, "spec_sample_frequency_not_on_grid"
        for key in S_KEYS:
            target_value = parse_float(point.get(f"{key}_mag_db"))
            if target_value is None or not math.isfinite(target_value):
                return {}, f"missing_spec_{key}_sample_value"
            error = abs(simulated[key][frequency_index] - target_value)
            landmark_errors.append(error)
            landmark_errors_by_key[key].append(error)

    s21_landmark_errors = landmark_errors_by_key["S21"]

    sim_s21 = simulated["S21"]
    min_index = min(range(len(sim_s21)), key=sim_s21.__getitem__)
    peak_index = max(range(len(sim_s21)), key=sim_s21.__getitem__)
    sorted_s21 = sorted(sim_s21)
    midpoint = len(sorted_s21) // 2
    sim_median = (
        sorted_s21[midpoint]
        if len(sorted_s21) % 2
        else (sorted_s21[midpoint - 1] + sorted_s21[midpoint]) / 2.0
    )
    feature_targets = {
        "min_s21_db_abs_error": (sim_s21[min_index], spec.get("min_S21_db")),
        "peak_s21_db_abs_error": (sim_s21[peak_index], spec.get("peak_S21_db")),
        "median_s21_db_abs_error": (sim_median, spec.get("median_S21_db")),
        "min_frequency_ghz_abs_error": (
            frequencies[min_index],
            spec.get("min_freq_GHz"),
        ),
        "peak_frequency_ghz_abs_error": (
            frequencies[peak_index],
            spec.get("peak_freq_GHz"),
        ),
    }

    result: dict[str, Any] = {
        "spec_landmark_value_count": len(landmark_errors),
        "spec_landmark_mae_db": mean(landmark_errors),
        "spec_landmark_rmse_db": _rmse(landmark_errors),
        "spec_s21_landmark_mae_db": mean(s21_landmark_errors),
        "spec_s21_landmark_rmse_db": _rmse(s21_landmark_errors),
    }
    for key in S_KEYS:
        key_errors = landmark_errors_by_key[key]
        result[f"spec_landmark_mae_db_{key}"] = mean(key_errors)
        result[f"spec_landmark_rmse_db_{key}"] = _rmse(key_errors)
    for metric_name, (actual, raw_target) in feature_targets.items():
        target = parse_float(raw_target)
        result[metric_name] = abs(actual - target) if target is not None else None
    for threshold in thresholds:
        result[f"spec_landmark_within_{threshold:g}db_point_rate"] = mean(
            int(error <= threshold) for error in landmark_errors
        )
        result[f"spec_s21_landmark_within_{threshold:g}db_point_rate"] = mean(
            int(error <= threshold) for error in s21_landmark_errors
        )
        result[f"strict_spec_success_within_{threshold:g}db"] = int(
            all(error <= threshold for error in landmark_errors)
        )
        result[f"strict_s21_spec_success_within_{threshold:g}db"] = int(
            all(error <= threshold for error in s21_landmark_errors)
        )
        for key in S_KEYS:
            key_errors = landmark_errors_by_key[key]
            result[f"spec_{key}_landmark_within_{threshold:g}db_point_rate"] = mean(
                int(error <= threshold) for error in key_errors
            )
            result[f"strict_{key}_spec_success_within_{threshold:g}db"] = int(
                all(error <= threshold for error in key_errors)
            )
    return result, ""


def _truthy(value: object) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "y"}


def _build_summary_rows(
    grouped_rows: dict[str, list[dict[str, Any]]],
    thresholds: tuple[float, ...],
    include_category: bool = False,
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for _, rows in sorted(grouped_rows.items()):
        evaluable = [row for row in rows if row.get("spec_evaluable") == 1]
        summary: dict[str, Any] = {
            **output_group_fields(rows),
            **({"category": rows[0].get("category", "")} if include_category else {}),
            "total_designs": len(rows),
            "unique_design_ids": len(
                {str(row.get("design_id", "")) for row in rows if row.get("design_id")}
            ),
            "simulation_successes": sum(int(row.get("simulation_success", 0)) for row in rows),
            "simulation_failures": sum(1 for row in rows if not row.get("simulation_success")),
            "simulation_run_rate": mean(row.get("simulation_success", 0) for row in rows),
            "spec_evaluable_simulations": len(evaluable),
            "mean_spec_landmark_mae_db": mean(
                row.get("spec_landmark_mae_db") for row in evaluable
            ),
            "mean_spec_s21_landmark_mae_db": mean(
                row.get("spec_s21_landmark_mae_db") for row in evaluable
            ),
            "mean_target_s21_curve_mae_db": mean(
                row.get("target_s21_curve_mae_db") for row in evaluable
            ),
            "mean_target_s21_curve_rmse_db": mean(
                row.get("target_s21_curve_rmse_db") for row in evaluable
            ),
            "mean_target_s21_curve_pearson": mean(
                row.get("target_s21_curve_pearson") for row in evaluable
            ),
            "mean_min_s21_db_abs_error": mean(
                row.get("min_s21_db_abs_error") for row in evaluable
            ),
            "mean_peak_s21_db_abs_error": mean(
                row.get("peak_s21_db_abs_error") for row in evaluable
            ),
            "mean_median_s21_db_abs_error": mean(
                row.get("median_s21_db_abs_error") for row in evaluable
            ),
            "mean_min_frequency_ghz_abs_error": mean(
                row.get("min_frequency_ghz_abs_error") for row in evaluable
            ),
            "mean_peak_frequency_ghz_abs_error": mean(
                row.get("peak_frequency_ghz_abs_error") for row in evaluable
            ),
        }
        for key in S_KEYS:
            summary[f"mean_spec_landmark_mae_db_{key}"] = mean(
                row.get(f"spec_landmark_mae_db_{key}") for row in evaluable
            )
            summary[f"mean_target_curve_magnitude_db_mae_{key}"] = mean(
                row.get(f"target_curve_magnitude_db_mae_{key}") for row in evaluable
            )
        for threshold in thresholds:
            for prefix in ("spec_landmark", "spec_s21_landmark"):
                key = f"{prefix}_within_{threshold:g}db_point_rate"
                summary[f"mean_{key}"] = mean(row.get(key) for row in evaluable)
            for prefix in ("strict_spec_success", "strict_s21_spec_success"):
                key = f"{prefix}_within_{threshold:g}db"
                successes = sum(int(row.get(key, 0)) for row in rows)
                summary[f"{key}_count"] = successes
                summary[f"{key}_rate_all_designs"] = successes / len(rows) if rows else None
                summary[f"{key}_rate_simulated"] = (
                    successes / len(evaluable) if evaluable else None
                )
            curve_key = f"target_s21_curve_within_{threshold:g}db_point_rate"
            summary[f"mean_{curve_key}"] = mean(row.get(curve_key) for row in evaluable)
            for key in S_KEYS:
                point_key = f"spec_{key}_landmark_within_{threshold:g}db_point_rate"
                summary[f"mean_{point_key}"] = mean(
                    row.get(point_key) for row in evaluable
                )
                strict_key = f"strict_{key}_spec_success_within_{threshold:g}db"
                successes = sum(int(row.get(strict_key, 0)) for row in rows)
                summary[f"{strict_key}_count"] = successes
                summary[f"{strict_key}_rate_all_designs"] = (
                    successes / len(rows) if rows else None
                )
                summary[f"{strict_key}_rate_simulated"] = (
                    successes / len(evaluable) if evaluable else None
                )
        summaries.append(summary)
    return summaries


def evaluate_task4(
    repo_root: Path,
    results_dir: Path,
    thresholds: tuple[float, ...],
    ground_truth_dir: Path | None = None,
) -> dict[str, Any]:
    task4_ref_rows = read_csv(
        (ground_truth_dir / "task4_ground_truth.csv")
        if ground_truth_dir is not None
        else (repo_root / "task4/dataset/task4.csv")
    )
    target_curve_rows = read_csv(
        (ground_truth_dir / "task3_ground_truth.csv")
        if ground_truth_dir is not None
        else (repo_root / "task3/dataset/task3_ground_truth.csv")
    )
    task4_ref_index = index_reference(task4_ref_rows)
    target_curve_index = index_reference(target_curve_rows)

    per_sample: list[dict[str, Any]] = []
    grouped_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    category_grouped_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in sorted((repo_root / "task4/output").glob("*.csv")):
        rows = read_csv(path)
        for row_index, row in enumerate(rows, start=1):
            design_id = norm_design_id(row.get("design_id", ""))
            ref = lookup_reference(row, task4_ref_index)
            target_ref = lookup_reference(row, target_curve_index)
            claimed_success = _truthy(row.get("simulation_success"))
            detail: dict[str, Any] = {
                "output_file": path.name,
                "row_index": row_index,
                "sample_id": row.get("sample_id", ""),
                "design_id": design_id,
                "category": row.get("category", ""),
                "response_type": row.get("response_type", ""),
                "selection_index": row.get("selection_index", ""),
                "matched_group_id": row.get("matched_group_id", ""),
                "generated_design_id": row.get("generated_design_id", ""),
                "matched_reference": int(ref is not None and target_ref is not None),
                "simulation_success": int(claimed_success),
                "failure_reason": row.get("failure_reason", ""),
                "complete_sparameter_result": 0,
                "spec_evaluable": 0,
                "evaluation_error": "",
            }
            if ref is None or target_ref is None:
                detail["evaluation_error"] = "unmatched_reference"
            elif not claimed_success:
                detail["evaluation_error"] = row.get("failure_reason", "") or "simulation_failed"
            elif not str(row.get("sim_smagdb_sphase") or "").strip():
                detail["evaluation_error"] = "simulated_response_not_provided"
            else:
                target_obj = parse_json_object(target_ref.get("gt_smagdb_sphase", ""))
                target_frequencies_raw = (
                    target_obj.get("frequency_ghz") if isinstance(target_obj, dict) else None
                )
                expected_count = (
                    len(target_frequencies_raw)
                    if isinstance(target_frequencies_raw, list)
                    else int(target_ref.get("frequency_count") or 0)
                )
                sim_freq, sim_mag, sim_error = _parse_mag_sweep(
                    row.get("sim_smagdb_sphase", ""), expected_count
                )
                target_freq, target_mag, target_error = _parse_mag_sweep(
                    target_ref.get("gt_smagdb_sphase", ""), expected_count
                )
                if sim_mag is None or target_mag is None or sim_freq is None or target_freq is None:
                    detail["evaluation_error"] = sim_error or target_error
                elif any(abs(a - b) > 1e-6 for a, b in zip(sim_freq, target_freq)):
                    detail["evaluation_error"] = "frequency_grid_mismatch"
                else:
                    spec = parse_json_object(ref.get("design_spec", ""))
                    if not isinstance(spec, dict):
                        detail["evaluation_error"] = "invalid_design_spec"
                    else:
                        spec_result, spec_error = _spec_metrics(
                            spec, sim_freq, sim_mag, thresholds
                        )
                        if spec_error:
                            detail["evaluation_error"] = spec_error
                        else:
                            detail.update(
                                {
                                    "complete_sparameter_result": 1,
                                    "spec_evaluable": 1,
                                    **_curve_metrics(sim_mag, target_mag, thresholds),
                                    **spec_result,
                                }
                            )
            per_sample.append(detail)
            group_key = output_summary_key(path.name)
            grouped_rows[group_key].append(detail)
            category_grouped_rows[f"{group_key}|{detail['category']}"].append(detail)

    summaries = _build_summary_rows(grouped_rows, thresholds)
    category_summaries = _build_summary_rows(
        category_grouped_rows,
        thresholds,
        include_category=True,
    )
    write_csv(
        results_dir / "task4_metrics.csv",
        drop_columns(per_sample, REFERENCE_MATCH_COLUMNS_TO_DROP),
    )
    write_csv(
        results_dir / "task4_summary.csv",
        drop_columns(summaries, REFERENCE_MATCH_COLUMNS_TO_DROP),
    )
    write_csv(
        results_dir / "task4_category_summary.csv",
        drop_columns(category_summaries, REFERENCE_MATCH_COLUMNS_TO_DROP),
    )
    return {
        "summary": summaries,
        "category_summary": category_summaries,
        "per_sample_rows": len(per_sample),
        "thresholds_db": list(thresholds),
        "specification_metrics": {
            "landmarks": "All S11/S12/S21/S22 values in Task 1 spec.sample_points.",
            "target_curve": "Comparison with the original source-design 201-point magnitude response; this is a diagnostic proxy for the structured Task 1 target, not an assertion that inverse designs must reproduce phase or geometry.",
            "strict_success": "Every explicitly listed spec landmark is within the named dB threshold; ADS failures remain failures in the all-design denominator.",
        },
    }
