"""Reusable Task 5 paired specification-improvement metrics.

The repository ships derived per-design ADS metrics rather than proprietary
solver projects. This module exposes the calculation once frequency-aligned
S-parameter magnitude sweeps have been loaded.
"""

from __future__ import annotations

import math
from typing import Any


S_KEYS = ("S11", "S12", "S21", "S22")
DEFAULT_THRESHOLDS_DB = (1.0, 2.0, 3.0)


def _nearest_frequency_index(
    frequencies: list[float],
    target: float,
) -> int:
    if not frequencies:
        raise ValueError("empty_frequency_grid")
    index = min(
        range(len(frequencies)),
        key=lambda item: abs(frequencies[item] - target),
    )
    if abs(frequencies[index] - target) > 1e-6:
        raise ValueError("spec_sample_frequency_not_on_grid")
    return index


def _landmark_errors(
    spec: dict[str, Any],
    frequencies: list[float],
    magnitude_db: dict[str, list[float]],
) -> tuple[list[float], dict[str, list[float]]]:
    sample_points = spec.get("sample_points")
    if not isinstance(sample_points, list) or not sample_points:
        raise ValueError("missing_spec_sample_points")
    if any(key not in magnitude_db for key in S_KEYS):
        raise ValueError("missing_sparameter_channel")
    if any(len(magnitude_db[key]) != len(frequencies) for key in S_KEYS):
        raise ValueError("sparameter_length_mismatch")

    by_key: dict[str, list[float]] = {key: [] for key in S_KEYS}
    all_errors: list[float] = []
    for point in sample_points:
        if not isinstance(point, dict):
            raise ValueError("invalid_spec_sample_point")
        target_frequency = float(point["freq_GHz"])
        index = _nearest_frequency_index(frequencies, target_frequency)
        for key in S_KEYS:
            target = float(point[f"{key}_mag_db"])
            actual = float(magnitude_db[key][index])
            if not math.isfinite(target) or not math.isfinite(actual):
                raise ValueError("nonfinite_landmark_value")
            error = abs(actual - target)
            by_key[key].append(error)
            all_errors.append(error)
    return all_errors, by_key


def _mean(values: list[float]) -> float:
    if not values:
        raise ValueError("empty_metric")
    return sum(values) / len(values)


def specification_landmark_metrics(
    spec: dict[str, Any],
    frequencies: list[float],
    magnitude_db: dict[str, list[float]],
    thresholds_db: tuple[float, ...] = DEFAULT_THRESHOLDS_DB,
) -> dict[str, Any]:
    """Score one response against the explicit all-S Task 5 landmarks."""

    all_errors, errors_by_key = _landmark_errors(
        spec,
        frequencies,
        magnitude_db,
    )
    result: dict[str, Any] = {
        "specification_landmark_value_count": len(all_errors),
        "specification_error_db": _mean(all_errors),
        "s21_specification_error_db": _mean(errors_by_key["S21"]),
    }
    for key in S_KEYS:
        result[f"{key}_specification_error_db"] = _mean(errors_by_key[key])
    for threshold in thresholds_db:
        label = f"{threshold:g}"
        result[f"landmark_within_{label}db_rate"] = _mean(
            [float(error <= threshold) for error in all_errors]
        )
        result[f"strict_spec_success_within_{label}db"] = int(
            all(error <= threshold for error in all_errors)
        )
        result[f"strict_s21_spec_success_within_{label}db"] = int(
            all(error <= threshold for error in errors_by_key["S21"])
        )
    return result


def paired_specification_improvement_metrics(
    spec: dict[str, Any],
    original_frequencies: list[float],
    original_magnitude_db: dict[str, list[float]],
    improved_frequencies: list[float],
    improved_magnitude_db: dict[str, list[float]],
    thresholds_db: tuple[float, ...] = DEFAULT_THRESHOLDS_DB,
) -> dict[str, Any]:
    """Return paired errors and positive-is-better Task 5 deltas."""

    original = specification_landmark_metrics(
        spec,
        original_frequencies,
        original_magnitude_db,
        thresholds_db,
    )
    improved = specification_landmark_metrics(
        spec,
        improved_frequencies,
        improved_magnitude_db,
        thresholds_db,
    )
    original_error = original["specification_error_db"]
    improved_error = improved["specification_error_db"]
    delta = original_error - improved_error
    result: dict[str, Any] = {
        "original_specification_error_db": original_error,
        "improved_specification_error_db": improved_error,
        "delta_specification_error_db": delta,
        "relative_specification_error_reduction": (
            delta / original_error if original_error > 0.0 else None
        ),
        "improvement_success": int(delta > 0.0),
        "original_s21_specification_error_db": original[
            "s21_specification_error_db"
        ],
        "improved_s21_specification_error_db": improved[
            "s21_specification_error_db"
        ],
        "delta_s21_specification_error_db": (
            original["s21_specification_error_db"]
            - improved["s21_specification_error_db"]
        ),
    }
    for key in S_KEYS:
        for state, metrics in (("original", original), ("improved", improved)):
            result[f"{state}_{key}_specification_error_db"] = metrics[
                f"{key}_specification_error_db"
            ]
        result[f"delta_{key}_specification_error_db"] = (
            original[f"{key}_specification_error_db"]
            - improved[f"{key}_specification_error_db"]
        )
    for threshold in thresholds_db:
        label = f"{threshold:g}"
        for metric in (
            f"landmark_within_{label}db_rate",
            f"strict_spec_success_within_{label}db",
            f"strict_s21_spec_success_within_{label}db",
        ):
            result[f"original_{metric}"] = original[metric]
            result[f"improved_{metric}"] = improved[metric]
    return result
