from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any

from .common import (
    REFERENCE_MATCH_COLUMNS_TO_DROP,
    RESPONSE_TYPES,
    S_KEYS,
    classification_metrics,
    drop_columns,
    index_reference,
    lookup_reference,
    mean,
    norm_design_id,
    normalize_response_type,
    official_sft_test_design_ids,
    output_group_fields,
    output_summary_key,
    parse_float,
    parse_json_object,
    read_csv,
    write_csv,
)


def to_float_list(values: Any) -> list[float] | None:
    if not isinstance(values, list):
        return None
    result: list[float] = []
    for value in values:
        number = parse_float(value)
        if number is None or not math.isfinite(number):
            return None
        result.append(number)
    return result


def validate_sparam_object(obj: Any, expected_count: int) -> tuple[dict[str, dict[str, list[float]]] | None, str]:
    if not isinstance(obj, dict):
        return None, "not_json_object"
    freq = to_float_list(obj.get("frequency_ghz"))
    if freq is None or len(freq) != expected_count:
        return None, "frequency_length_mismatch"
    parsed: dict[str, dict[str, list[float]]] = {}
    for branch in ("s_real", "s_imag"):
        branch_obj = obj.get(branch)
        if not isinstance(branch_obj, dict):
            return None, f"missing_{branch}"
        parsed[branch] = {}
        for key in S_KEYS:
            values = to_float_list(branch_obj.get(key))
            if values is None or len(values) != expected_count:
                return None, f"{branch}_{key}_length_mismatch"
            parsed[branch][key] = values
    return parsed, ""


def validate_mag_object(obj: Any, expected_count: int) -> dict[str, list[float]] | None:
    if not isinstance(obj, dict):
        return None
    branch = obj.get("s_mag_db")
    if not isinstance(branch, dict):
        return None
    result: dict[str, list[float]] = {}
    for key in S_KEYS:
        values = to_float_list(branch.get(key))
        if values is None or len(values) != expected_count:
            return None
        result[key] = values
    return result


def complex_abs(real: float, imag: float) -> float:
    return math.hypot(real, imag)


def magnitude_db(real: float, imag: float) -> float:
    return 20.0 * math.log10(max(complex_abs(real, imag), 1e-12))


def largest_singular_value_2x2(
    s11: complex,
    s12: complex,
    s21: complex,
    s22: complex,
) -> float:
    """Largest singular value of a complex 2x2 matrix without a NumPy dependency."""
    frobenius_sq = (
        abs(s11) ** 2 + abs(s12) ** 2 + abs(s21) ** 2 + abs(s22) ** 2
    )
    determinant_sq = abs(s11 * s22 - s12 * s21) ** 2
    discriminant = max(frobenius_sq * frobenius_sq - 4.0 * determinant_sq, 0.0)
    return math.sqrt(max(0.5 * (frobenius_sq + math.sqrt(discriminant)), 0.0))


def _complex_value(
    sparams: dict[str, dict[str, list[float]]],
    key: str,
    frequency_index: int,
) -> complex:
    return complex(
        sparams["s_real"][key][frequency_index],
        sparams["s_imag"][key][frequency_index],
    )


def _ads_ground_truth_diagnostics(
    ref_index: dict[str, dict[str, str]],
    design_ids: set[str],
) -> dict[str, float]:
    max_positive_passivity_residual = 0.0
    max_sigma = 0.0
    max_reciprocity_residual = 0.0
    evaluated_matrices = 0
    seen_rows: set[int] = set()
    for ref in ref_index.values():
        row_identity = id(ref)
        if row_identity in seen_rows:
            continue
        seen_rows.add(row_identity)
        design_id = norm_design_id(ref.get("design_id", ""))
        if design_id not in design_ids:
            continue
        obj = parse_json_object(ref.get("gt_sreal_simg", ""))
        freq = obj.get("frequency_ghz") if isinstance(obj, dict) else []
        expected_count = len(freq) if isinstance(freq, list) else 0
        sparams, _ = validate_sparam_object(obj, expected_count)
        if sparams is None:
            continue
        for k in range(expected_count):
            s11 = _complex_value(sparams, "S11", k)
            s12 = _complex_value(sparams, "S12", k)
            s21 = _complex_value(sparams, "S21", k)
            s22 = _complex_value(sparams, "S22", k)
            sigma_max = largest_singular_value_2x2(s11, s12, s21, s22)
            max_sigma = max(max_sigma, sigma_max)
            max_positive_passivity_residual = max(
                max_positive_passivity_residual,
                sigma_max - 1.0,
            )
            max_reciprocity_residual = max(
                max_reciprocity_residual,
                abs(s12 - s21),
            )
            evaluated_matrices += 1
    if evaluated_matrices != len(design_ids) * 201:
        raise ValueError(
            "Expected complete ADS ground truth for "
            f"{len(design_ids) * 201} matrices, found {evaluated_matrices}"
        )
    return {
        "passivity_epsilon_ads": max(max_positive_passivity_residual, 0.0),
        "ads_gt_max_sigma": max_sigma,
        "ads_gt_max_complex_reciprocity_residual": max_reciprocity_residual,
    }


def sparam_curve_metrics(
    pred: dict[str, dict[str, list[float]]],
    gt: dict[str, dict[str, list[float]]],
    gt_mag_db: dict[str, list[float]] | None,
    thresholds: tuple[float, ...],
    passivity_epsilon: float,
) -> dict[str, Any]:
    real_errors: list[float] = []
    imag_errors: list[float] = []
    complex_errors: list[float] = []
    mag_errors_by_key: dict[str, list[float]] = {key: [] for key in S_KEYS}
    for key in S_KEYS:
        for pr, pi, gr, gi in zip(
            pred["s_real"][key],
            pred["s_imag"][key],
            gt["s_real"][key],
            gt["s_imag"][key],
        ):
            real_errors.append(abs(pr - gr))
            imag_errors.append(abs(pi - gi))
            complex_errors.append(math.hypot(pr - gr, pi - gi))
            pred_db = magnitude_db(pr, pi)
            if gt_mag_db is not None:
                gt_db = gt_mag_db[key][len(mag_errors_by_key[key])]
            else:
                gt_db = magnitude_db(gr, gi)
            mag_errors_by_key[key].append(abs(pred_db - gt_db))

    all_mag_errors = [error for values in mag_errors_by_key.values() for error in values]
    frequency_count = len(pred["s_real"]["S11"])
    passivity_valid: list[int] = []
    passivity_violations: list[float] = []
    reciprocity_errors: list[float] = []
    derivative_errors: list[float] = []
    for k in range(frequency_count):
        predicted_values = {
            key: _complex_value(pred, key, k)
            for key in S_KEYS
        }
        sigma_max = largest_singular_value_2x2(
            predicted_values["S11"],
            predicted_values["S12"],
            predicted_values["S21"],
            predicted_values["S22"],
        )
        passivity_valid.append(int(sigma_max <= 1.0 + passivity_epsilon))
        passivity_violations.append(max(0.0, sigma_max * sigma_max - 1.0))
        reciprocity_errors.append(
            abs(predicted_values["S12"] - predicted_values["S21"])
        )
        if k + 1 < frequency_count:
            for key in S_KEYS:
                pred_delta = _complex_value(pred, key, k + 1) - predicted_values[key]
                gt_delta = _complex_value(gt, key, k + 1) - _complex_value(gt, key, k)
                derivative_errors.append(abs(pred_delta - gt_delta))

    metrics: dict[str, Any] = {
        "real_component_mae": mean(real_errors),
        "imaginary_component_mae": mean(imag_errors),
        "complex_mae": mean(complex_errors),
        "magnitude_db_mae_overall": mean(all_mag_errors),
        "magnitude_db_rmse_overall": math.sqrt(mean(error * error for error in all_mag_errors) or 0.0),
        "passivity_valid_frequency_rate": mean(passivity_valid),
        "passivity_mean_violation": mean(passivity_violations),
        "complex_reciprocity_mae": mean(reciprocity_errors),
        "spectral_derivative_mae": mean(derivative_errors),
    }
    for key in S_KEYS:
        values = mag_errors_by_key[key]
        metrics[f"magnitude_db_mae_{key}"] = mean(values)
        metrics[f"magnitude_db_rmse_{key}"] = math.sqrt(mean(error * error for error in values) or 0.0)
    for threshold in thresholds:
        metrics[f"within_{threshold:g}db_point_rate"] = (
            sum(1 for error in all_mag_errors if error <= threshold) / len(all_mag_errors)
            if all_mag_errors
            else None
        )
        metrics[f"within_{threshold:g}db_sample_rate"] = int(
            (metrics["magnitude_db_mae_overall"] or math.inf) <= threshold
        )
    return metrics


def build_task3_reference(
    repo_root: Path,
    ground_truth_dir: Path | None = None,
) -> dict[str, dict[str, str]]:
    rows: list[dict[str, str]] = []
    if ground_truth_dir is not None:
        rows.extend(read_csv(ground_truth_dir / "task3_ground_truth.csv"))
    else:
        for rel in (
            "task3/dataset/task3_ground_truth.csv",
            "task3/missing_dataset/task3_ground_truth.csv",
        ):
            rows.extend(read_csv(repo_root / rel))
    return index_reference(rows)


def _build_task3_summary_rows(
    grouped_rows: dict[str, list[dict[str, Any]]],
    thresholds: tuple[float, ...],
    ads_diagnostics: dict[str, float],
    subset_name: str = "",
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for _group_key, file_rows in sorted(grouped_rows.items()):
        complete_metric_rows = [
            row for row in file_rows if row.get("complete_sparameter_prediction") == 1
        ]
        response_pairs = [
            (str(row.get("gt_response_type", "")), str(row.get("pred_response_type", "")))
            for row in file_rows
            if row.get("response_type_evaluable")
        ]
        class_metrics = classification_metrics(response_pairs, RESPONSE_TYPES)
        summary: dict[str, Any] = {
            **output_group_fields(file_rows),
            "subset": subset_name,
            "subset_design_count": len(
                {str(row.get("design_id", "")) for row in file_rows if row.get("design_id")}
            )
            if subset_name
            else "",
            "total_samples": len(file_rows),
            "matched_reference_rows": sum(int(row.get("matched_reference", 0)) for row in file_rows),
            "unmatched_reference_rows": sum(
                1 for row in file_rows if not row.get("matched_reference")
            ),
            "complete_evaluable_sparameter_predictions": len(complete_metric_rows),
            "incomplete_predictions": sum(
                1
                for row in file_rows
                if row.get("matched_reference") and row.get("complete_sparameter_prediction") != 1
            ),
            "invalid_response_type_prediction_rows": sum(
                1
                for row in file_rows
                if row.get("matched_reference") and not row.get("pred_response_type_valid")
            ),
            "real_component_mae": mean(row["real_component_mae"] for row in complete_metric_rows),
            "imaginary_component_mae": mean(
                row["imaginary_component_mae"] for row in complete_metric_rows
            ),
            "complex_mae": mean(row["complex_mae"] for row in complete_metric_rows),
            "passivity_valid_frequency_rate": mean(
                row["passivity_valid_frequency_rate"] for row in complete_metric_rows
            ),
            "passivity_mean_violation": mean(
                row["passivity_mean_violation"] for row in complete_metric_rows
            ),
            "complex_reciprocity_mae": mean(
                row["complex_reciprocity_mae"] for row in complete_metric_rows
            ),
            "spectral_derivative_mae": mean(
                row["spectral_derivative_mae"] for row in complete_metric_rows
            ),
            **ads_diagnostics,
            "magnitude_db_mae_overall": mean(
                row["magnitude_db_mae_overall"] for row in complete_metric_rows
            ),
            "magnitude_db_rmse_overall": math.sqrt(
                mean(
                    row["magnitude_db_rmse_overall"] * row["magnitude_db_rmse_overall"]
                    for row in complete_metric_rows
                )
                or 0.0
            )
            if complete_metric_rows
            else None,
            "response_type_accuracy": class_metrics["accuracy"],
            "response_type_macro_f1": class_metrics["macro_f1"],
            "response_type_evaluable_samples": class_metrics["evaluable_samples"],
            "response_type_confusion_matrix_json": json.dumps(
                class_metrics["confusion_matrix"],
                sort_keys=True,
            ),
        }
        for key in S_KEYS:
            summary[f"magnitude_db_mae_{key}"] = mean(
                row[f"magnitude_db_mae_{key}"] for row in complete_metric_rows
            )
        for threshold in thresholds:
            summary[f"within_{threshold:g}db_point_rate"] = mean(
                row[f"within_{threshold:g}db_point_rate"] for row in complete_metric_rows
            )
            summary[f"within_{threshold:g}db_sample_rate"] = mean(
                row[f"within_{threshold:g}db_sample_rate"] for row in complete_metric_rows
            )
        summaries.append(summary)
    return summaries


def _task3_design_ids_from_1000_outputs(
    per_sample: list[dict[str, Any]],
) -> tuple[set[str], list[str]]:
    by_output_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_sample:
        by_output_file[str(row.get("output_file", ""))].append(row)

    candidate_sets: list[set[str]] = []
    source_files: list[str] = []
    for output_file, rows in sorted(by_output_file.items()):
        design_ids = {str(row.get("design_id", "")) for row in rows if row.get("design_id")}
        if len(rows) == 1000 and len(design_ids) == 1000:
            candidate_sets.append(design_ids)
            source_files.append(output_file)
    if not candidate_sets:
        return set(), []
    return set.intersection(*candidate_sets), source_files


def evaluate_task3(
    repo_root: Path,
    results_dir: Path,
    response_by_design: dict[str, str],
    thresholds: tuple[float, ...],
    ground_truth_dir: Path | None = None,
) -> dict[str, Any]:
    ref_index = build_task3_reference(repo_root, ground_truth_dir=ground_truth_dir)
    ads_diagnostics = _ads_ground_truth_diagnostics(
        ref_index,
        official_sft_test_design_ids(repo_root),
    )
    passivity_epsilon = ads_diagnostics["passivity_epsilon_ads"]
    per_sample: list[dict[str, Any]] = []
    grouped_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for path in sorted((repo_root / "task3/output").glob("*.csv")):
        rows = read_csv(path)

        for row_index, row in enumerate(rows, start=1):
            ref = lookup_reference(row, ref_index)
            if ref is None:
                detail = {
                    "output_file": path.name,
                    "row_index": row_index,
                    "sample_id": row.get("sample_id", ""),
                    "design_id": norm_design_id(row.get("design_id", "")),
                    "matched_reference": 0,
                    "complete_sparameter_prediction": 0,
                    "sparameter_error": "unmatched_reference",
                }
                per_sample.append(detail)
                grouped_rows[output_summary_key(path.name)].append(detail)
                continue

            design_id = norm_design_id(ref.get("design_id") or row.get("design_id", ""))
            expected_count = int(ref.get("frequency_count") or 0)
            if expected_count <= 0:
                gt_json = parse_json_object(ref.get("gt_sreal_simg", ""))
                freq = gt_json.get("frequency_ghz") if isinstance(gt_json, dict) else []
                expected_count = len(freq) if isinstance(freq, list) else 0

            pred_obj = parse_json_object(row.get("pred_sreal_simg", ""))
            gt_obj = parse_json_object(ref.get("gt_sreal_simg", ""))
            gt_mag_obj = parse_json_object(ref.get("gt_smagdb_sphase", ""))
            pred_freq = pred_obj.get("frequency_ghz") if isinstance(pred_obj, dict) else []
            pred_frequency_count = len(pred_freq) if isinstance(pred_freq, list) else 0
            pred_sparams, pred_error = validate_sparam_object(pred_obj, expected_count)
            gt_sparams, gt_error = validate_sparam_object(gt_obj, expected_count)
            gt_mag = validate_mag_object(gt_mag_obj, expected_count)

            gt_response = normalize_response_type(ref.get("response_type") or "")
            if not gt_response and design_id:
                gt_response = response_by_design.get(design_id, "")
            pred_response = normalize_response_type(row.get("pred_response_type") or "")

            detail: dict[str, Any] = {
                "output_file": path.name,
                "row_index": row_index,
                "sample_id": row.get("sample_id", ""),
                "design_id": design_id,
                "matched_reference": 1,
                "expected_frequency_count": expected_count,
                "pred_frequency_count": pred_frequency_count,
                "frequency_ghz": ref.get("frequency_ghz", ""),
                "pred_frequency_ghz": row.get("frequency_ghz", ""),
                "pred_response_type": pred_response,
                "gt_response_type": gt_response,
                "response_type_evaluable": int(bool(gt_response)),
                "response_type_correct": int(bool(gt_response) and gt_response == pred_response),
                "pred_response_type_valid": int(pred_response in RESPONSE_TYPES),
            }

            if pred_sparams is None or gt_sparams is None:
                detail.update(
                    {
                        "complete_sparameter_prediction": 0,
                        "sparameter_error": pred_error or gt_error,
                    }
                )
            else:
                detail.update(
                    {
                        "complete_sparameter_prediction": 1,
                        "sparameter_error": "",
                        **sparam_curve_metrics(
                            pred_sparams,
                            gt_sparams,
                            gt_mag,
                            thresholds,
                            passivity_epsilon,
                        ),
                    }
                )
            per_sample.append(detail)
            grouped_rows[output_summary_key(path.name)].append(detail)

    summaries = _build_task3_summary_rows(
        grouped_rows,
        thresholds,
        ads_diagnostics,
    )

    subset_design_ids, subset_source_files = _task3_design_ids_from_1000_outputs(per_sample)
    subset_rows = [
        row for row in per_sample if str(row.get("design_id", "")) in subset_design_ids
    ]
    subset_grouped_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in subset_rows:
        subset_grouped_rows[output_summary_key(str(row.get("output_file", "")))].append(row)
    subset_summary = _build_task3_summary_rows(
        subset_grouped_rows,
        thresholds,
        ads_diagnostics,
        subset_name="task3_1000_design_ids",
    )
    subset_id_rows = [
        {
            "design_id": design_id,
            "subset": "task3_1000_design_ids",
            "source_output_files": ";".join(subset_source_files),
        }
        for design_id in sorted(subset_design_ids)
    ]

    write_csv(
        results_dir / "task3_sparameter_metrics.csv",
        drop_columns(per_sample, REFERENCE_MATCH_COLUMNS_TO_DROP),
    )
    write_csv(
        results_dir / "task3_summary.csv",
        drop_columns(summaries, REFERENCE_MATCH_COLUMNS_TO_DROP),
    )
    write_csv(results_dir / "task3_1000_design_ids.csv", subset_id_rows)
    write_csv(
        results_dir / "task3_1000_design_metrics.csv",
        drop_columns(subset_rows, REFERENCE_MATCH_COLUMNS_TO_DROP),
    )
    write_csv(
        results_dir / "task3_1000_design_summary.csv",
        drop_columns(subset_summary, REFERENCE_MATCH_COLUMNS_TO_DROP),
    )
    return {
        "summary": summaries,
        "per_sample_rows": len(per_sample),
        "subset_1000_design_ids": {
            "design_ids": len(subset_design_ids),
            "per_sample_rows": len(subset_rows),
            "summary": subset_summary,
            "source_output_files": subset_source_files,
        },
    }
