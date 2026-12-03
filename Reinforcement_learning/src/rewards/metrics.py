"""Direct ground-truth metrics for RFbench non-surrogate tasks."""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    from .parse_outputs import (
        parse_binary_grid,
        parse_category_features,
        parse_response_type,
        parse_sparam_segment,
    )
except ImportError:  # pragma: no cover - supports direct script-style imports
    from parse_outputs import (
        parse_binary_grid,
        parse_category_features,
        parse_response_type,
        parse_sparam_segment,
    )


S_KEYS = ("S11", "S12", "S21", "S22")


def binary_f1_iou(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    pred = np.asarray(pred).astype(bool)
    target = np.asarray(target).astype(bool)
    tp = float(np.logical_and(pred, target).sum())
    fp = float(np.logical_and(pred, ~target).sum())
    fn = float(np.logical_and(~pred, target).sum())
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    iou = tp / (tp + fp + fn + 1e-9)
    exact = float(np.array_equal(pred, target))
    return {"precision": precision, "recall": recall, "f1": f1, "iou": iou, "exact": exact}


def task2_reward(solution: str, ground_truth: dict[str, Any]) -> float:
    pred = parse_binary_grid(solution)
    if pred is None:
        return 0.0
    target_token = ground_truth.get("target_token") or ground_truth.get("answer", "")
    target = parse_binary_grid(str(target_token))
    if target is None:
        return 0.0
    if np.array_equal(pred, target):
        return 1.0
    m = binary_f1_iou(pred, target)
    return float(0.75 * m["f1"] + 0.25 * m["exact"])


def response_type_reward(solution: str, ground_truth: dict[str, Any]) -> float:
    pred = parse_response_type(solution)
    target = ground_truth.get("response_type")
    if target is None and isinstance(ground_truth.get("answer"), str):
        target = parse_response_type(ground_truth["answer"])
    if pred is None or target is None:
        return 0.0
    return 1.0 if str(pred) == str(target) else 0.0


def _aligned_mae(pred: list[float], target: list[float]) -> float:
    n = min(len(pred), len(target))
    if n == 0:
        return 100.0
    return float(np.mean(np.abs(np.asarray(pred[:n], dtype=float) - np.asarray(target[:n], dtype=float))))


def task3_sreal_simg_reward(solution: str, ground_truth: dict[str, Any]) -> float:
    pred = parse_sparam_segment(solution)
    if pred is None:
        return 0.0
    target = ground_truth
    maes: list[float] = []
    for branch in ("s_real", "s_imag"):
        if branch not in pred or branch not in target:
            return 0.0
        for key in S_KEYS:
            try:
                maes.append(_aligned_mae(pred[branch][key], target[branch][key]))
            except Exception:
                return 0.0
    mae = float(np.mean(maes)) if maes else 100.0
    # Real/imag components are roughly in [-1, 1]; 0.05 MAE is good, 0.25 poor.
    return float(max(0.0, min(1.0, 1.0 - mae / 0.25)))


def task6_reward(solution: str, ground_truth: dict[str, Any]) -> float:
    pred = parse_category_features(solution)
    if pred is None:
        return 0.0
    category_score = 1.0 if pred["category"] == ground_truth.get("category") else 0.0
    gt_features = ground_truth.get("detected_features", {})
    if not isinstance(gt_features, dict) or not gt_features:
        return category_score
    pred_features = pred.get("detected_features", {})
    correct = 0
    total = 0
    for key, target_value in gt_features.items():
        if key in pred_features:
            correct += int(bool(pred_features[key]) == bool(target_value))
        total += 1
    feature_score = correct / max(total, 1)
    return float(0.70 * category_score + 0.30 * feature_score)
