"""VERL-style reward entry point for RFbench GRPO."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
SRC_DIR = THIS_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rewards.metrics import response_type_reward, task2_reward, task3_sreal_simg_reward, task6_reward
from rewards.parse_outputs import parse_task5_output
from rewards.spec_score import complex_to_mag_db, score_mag_db_against_spec, score_sparam_json_against_spec
from rewards.svg_to_binary import primitives_to_binary
from rewards.validity import validate_primitives


_SURROGATE_CACHE: dict[str, Any] = {}


def _load_surrogate(checkpoint_path: str | None) -> Any:
    if not checkpoint_path:
        return None
    checkpoint_path = str(checkpoint_path)
    if checkpoint_path in _SURROGATE_CACHE:
        return _SURROGATE_CACHE[checkpoint_path]
    import torch
    from surrogate.model import SimpleRFSurrogate

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model_config = ckpt.get("model_config", {})
    model = SimpleRFSurrogate(**model_config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    freq = np.asarray(ckpt.get("frequency_ghz", np.linspace(1.0, 10.0, 201)), dtype=float)
    item = {"model": model, "frequency_ghz": freq}
    _SURROGATE_CACHE[checkpoint_path] = item
    return item


def _predict_real_imag(matrix: np.ndarray, checkpoint_path: str | None) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    item = _load_surrogate(checkpoint_path)
    if item is None:
        return None
    import torch

    x = torch.as_tensor(matrix[None, None, :, :], dtype=torch.float32)
    with torch.no_grad():
        y = item["model"](x).cpu().numpy()[0]
    # model output: [2, 201, 2, 2], channel 0 real, channel 1 imag
    return item["frequency_ghz"], y[0], y[1]


def _surrogate_checkpoint(extra_info: dict[str, Any] | None) -> str | None:
    if extra_info:
        for key in ("surrogate_checkpoint", "surrogate_path"):
            if extra_info.get(key):
                return str(extra_info[key])
    return os.environ.get("RFBENCH_SURROGATE_PATH")


def task1_reward(solution: str, ground_truth: dict[str, Any], extra_info: dict[str, Any] | None = None) -> float:
    validity = validate_primitives(solution)
    if not validity["valid"]:
        return float(0.15 * validity.get("score", 0.0))
    pred = _predict_real_imag(validity["matrix"], _surrogate_checkpoint(extra_info))
    if pred is None:
        # Useful for parser-only dry tests before training the surrogate.
        return float(0.30 * validity["score"])
    freq, s_real, s_imag = pred
    mag_db = complex_to_mag_db(s_real, s_imag)
    spec_score = score_mag_db_against_spec(freq, mag_db, ground_truth.get("target_spec"))
    return float(0.25 * validity["score"] + 0.75 * spec_score["score"])


def task5_reward(solution: str, ground_truth: dict[str, Any], extra_info: dict[str, Any] | None = None) -> float:
    parsed = parse_task5_output(solution)
    if parsed is None:
        return 0.0
    should_improve = bool(ground_truth.get("should_improve", False))
    says_yes = parsed["needs_improvement"] == "yes"

    if not says_yes:
        return 1.0 if not should_improve else 0.05

    if not should_improve:
        # Penalize unnecessary redesign.  Small nonzero reward only for obeying JSON.
        return 0.10

    design = "\n".join(parsed["improved_design"])
    validity = validate_primitives(design)
    if not validity["valid"]:
        return float(0.10 + 0.15 * validity.get("score", 0.0))

    pred = _predict_real_imag(validity["matrix"], _surrogate_checkpoint(extra_info))
    if pred is None:
        return float(0.25 * validity["score"])
    freq, s_real, s_imag = pred
    candidate = score_mag_db_against_spec(
        freq,
        complex_to_mag_db(s_real, s_imag),
        ground_truth.get("target_spec"),
    )
    original = score_sparam_json_against_spec(
        ground_truth.get("current_sparameters"),
        ground_truth.get("target_spec"),
    )
    delta = candidate["score"] - original.get("score", 0.0)
    improvement_score = max(0.0, min(1.0, 0.5 + delta))
    return float(0.20 * validity["score"] + 0.55 * candidate["score"] + 0.25 * improvement_score)


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
    **_: Any,
) -> float:
    """Main reward entry point.

    VERL custom reward hooks commonly call a function named compute_score with
    these arguments.  This function also works directly in local tests.
    """
    gt = ground_truth if isinstance(ground_truth, dict) else {"answer": ground_truth}
    task = (extra_info or {}).get("task") or data_source

    if task == "task1":
        return task1_reward(solution_str, gt, extra_info)
    if task == "task5":
        return task5_reward(solution_str, gt, extra_info)
    if task in {"task2a", "task2b"}:
        return task2_reward(solution_str, gt)
    if task.endswith("_response_type") or task == "task7":
        return response_type_reward(solution_str, gt)
    if task.endswith("_sreal_simg"):
        return task3_sreal_simg_reward(solution_str, gt)
    if task in {"task6_1", "task6_2"}:
        return task6_reward(solution_str, gt)
    return 0.0

