"""Score predicted RF responses against target RF/S-parameter spec JSON.

This module intentionally compares only to the provided target spec.  It does
not look up a hidden target design or hidden full target curve for Task5.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np


S_KEYS = ("S11", "S12", "S21", "S22")
S_INDEX = {
    "S11": (0, 0),
    "S12": (0, 1),
    "S21": (1, 0),
    "S22": (1, 1),
}


def parse_json_maybe(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except Exception:
            return value
    return value


def complex_to_mag_db(s_real: np.ndarray, s_imag: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    mag = np.sqrt(np.asarray(s_real, dtype=float) ** 2 + np.asarray(s_imag, dtype=float) ** 2)
    return 20.0 * np.log10(np.maximum(mag, eps))


def sparam_json_to_mag_db(value: Any) -> tuple[np.ndarray, np.ndarray] | None:
    obj = parse_json_maybe(value)
    if not isinstance(obj, dict) or "frequency_ghz" not in obj:
        return None
    freq = np.asarray(obj["frequency_ghz"], dtype=float)
    if "s_mag_db" in obj:
        arr = np.zeros((len(freq), 2, 2), dtype=float)
        for key, idx in S_INDEX.items():
            arr[:, idx[0], idx[1]] = np.asarray(obj["s_mag_db"][key], dtype=float)
        return freq, arr
    if "s_real" in obj and "s_imag" in obj:
        real = np.zeros((len(freq), 2, 2), dtype=float)
        imag = np.zeros((len(freq), 2, 2), dtype=float)
        for key, idx in S_INDEX.items():
            real[:, idx[0], idx[1]] = np.asarray(obj["s_real"][key], dtype=float)
            imag[:, idx[0], idx[1]] = np.asarray(obj["s_imag"][key], dtype=float)
        return freq, complex_to_mag_db(real, imag)
    return None


def _nearest(freq: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(freq - float(target))))


def _clip_score(error: float, scale: float) -> float:
    if not math.isfinite(error):
        return 0.0
    return float(max(0.0, min(1.0, 1.0 - abs(error) / scale)))


def collect_spec_points(spec: dict[str, Any]) -> list[dict[str, Any]]:
    points: list[dict[str, Any]] = []
    for item in spec.get("sample_points", []) or []:
        if isinstance(item, dict):
            points.append(item)
    point_sets = spec.get("point_sets", {}) or {}
    if isinstance(point_sets, dict):
        for values in point_sets.values():
            if isinstance(values, list):
                for item in values:
                    if isinstance(item, dict):
                        points.append(item)
    dedup: dict[tuple[float, tuple[tuple[str, float], ...]], dict[str, Any]] = {}
    for p in points:
        try:
            freq = round(float(p["freq_GHz"]), 6)
        except Exception:
            continue
        vals = []
        for key in ("S11_mag_db", "S12_mag_db", "S21_mag_db", "S22_mag_db"):
            if key in p:
                vals.append((key, round(float(p[key]), 6)))
        dedup[(freq, tuple(vals))] = p
    return list(dedup.values())


def response_features(freq: np.ndarray, mag_db: np.ndarray) -> dict[str, float]:
    s21 = mag_db[:, 1, 0]
    min_idx = int(np.argmin(s21))
    peak_idx = int(np.argmax(s21))
    above = np.where(s21 >= -3.0)[0]
    if len(above):
        pb_center = float((freq[above[0]] + freq[above[-1]]) / 2.0)
        pb_width = float(freq[above[-1]] - freq[above[0]])
    else:
        pb_center = float(freq[peak_idx])
        pb_width = 0.0
    return {
        "min_freq_GHz": float(freq[min_idx]),
        "min_S21_db": float(s21[min_idx]),
        "peak_freq_GHz": float(freq[peak_idx]),
        "peak_S21_db": float(s21[peak_idx]),
        "median_S21_db": float(np.median(s21)),
        "passband_center_GHz": pb_center,
        "passband_width_GHz": pb_width,
    }


def infer_response_type(freq: np.ndarray, mag_db: np.ndarray) -> str:
    s21 = mag_db[:, 1, 0]
    low = float(np.mean(s21[: max(1, len(s21) // 4)]))
    high = float(np.mean(s21[-max(1, len(s21) // 4) :]))
    peak = float(np.max(s21))
    valley = float(np.min(s21))
    median = float(np.median(s21))
    if median > -3.0 and (peak - valley) < 6.0:
        return "broadband_through"
    if median < -10.0 and (peak - valley) < 6.0:
        return "broadband_attenuating"
    if low - high > 8.0:
        return "lowpass"
    if peak - median > 8.0 and low < peak - 5.0 and high < peak - 5.0:
        return "bandpass"
    if median - valley > 8.0:
        return "bandstop_notch"
    return "resonant_or_shaped"


def score_mag_db_against_spec(
    freq_ghz: np.ndarray,
    mag_db: np.ndarray,
    spec_value: Any,
    *,
    point_scale_db: float = 20.0,
    summary_scale_db: float = 15.0,
    freq_scale_ghz: float = 2.0,
) -> dict[str, Any]:
    spec = parse_json_maybe(spec_value)
    if not isinstance(spec, dict):
        return {"score": 0.0, "error": "target spec is not JSON object"}

    freq = np.asarray(freq_ghz, dtype=float)
    mag = np.asarray(mag_db, dtype=float)
    point_scores: list[float] = []
    point_errors: list[float] = []
    for point in collect_spec_points(spec):
        try:
            idx = _nearest(freq, float(point["freq_GHz"]))
        except Exception:
            continue
        for json_key, s_key in (
            ("S11_mag_db", "S11"),
            ("S12_mag_db", "S12"),
            ("S21_mag_db", "S21"),
            ("S22_mag_db", "S22"),
        ):
            if json_key not in point:
                continue
            i, j = S_INDEX[s_key]
            err = float(mag[idx, i, j] - float(point[json_key]))
            point_errors.append(abs(err))
            point_scores.append(_clip_score(err, point_scale_db))

    features = response_features(freq, mag)
    summary_scores: list[float] = []
    summary_errors: dict[str, float] = {}
    for key in ("min_S21_db", "peak_S21_db", "median_S21_db"):
        if key in spec:
            err = features[key] - float(spec[key])
            summary_errors[key] = abs(float(err))
            summary_scores.append(_clip_score(err, summary_scale_db))
    for key in ("min_freq_GHz", "peak_freq_GHz", "passband_center_GHz", "passband_width_GHz"):
        if key in spec:
            err = features[key] - float(spec[key])
            summary_errors[key] = abs(float(err))
            summary_scores.append(_clip_score(err, freq_scale_ghz))

    target_type = spec.get("response_type")
    type_score = None
    if target_type:
        type_score = 1.0 if infer_response_type(freq, mag) == target_type else 0.0

    point_score = float(np.mean(point_scores)) if point_scores else 0.0
    summary_score = float(np.mean(summary_scores)) if summary_scores else 0.0
    if type_score is None:
        score = 0.70 * point_score + 0.30 * summary_score
    else:
        score = 0.65 * point_score + 0.25 * summary_score + 0.10 * type_score
    return {
        "score": float(max(0.0, min(1.0, score))),
        "point_score": point_score,
        "summary_score": summary_score,
        "response_type_score": type_score,
        "mean_point_abs_error_db": float(np.mean(point_errors)) if point_errors else None,
        "summary_abs_errors": summary_errors,
        "features": features,
    }


def score_sparam_json_against_spec(current_sparams: Any, spec_value: Any) -> dict[str, Any]:
    parsed = sparam_json_to_mag_db(current_sparams)
    if parsed is None:
        return {"score": 0.0, "error": "could not parse current s-parameters"}
    freq, mag = parsed
    return score_mag_db_against_spec(freq, mag, spec_value)

