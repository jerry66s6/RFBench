#!/usr/bin/env python3
"""Local sanity checks for RFbench RL reward utilities."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rewards.metrics import task2_reward
from rewards.reward_router import compute_score
from rewards.svg_to_binary import primitives_to_binary

def check_rasterizer() -> dict[str, float | int]:
    primitives = 'rect x="-10" y="-1.25" width="20" height="1.25"'
    pred = primitives_to_binary(primitives)
    target = np.zeros((16, 16), dtype=np.uint8)
    target[8, :] = 1
    score = float((pred == target).mean())
    return {
        "samples": 1,
        "mean_cell_accuracy": score,
        "exact_matches": int(score == 1.0),
    }


def main() -> None:
    raster = check_rasterizer()
    if raster["mean_cell_accuracy"] < 0.99:
        raise SystemExit(f"rasterizer check failed: {raster}")

    token = "\n".join(["0" * 16] * 16)
    if task2_reward(token, {"target_token": token}) != 1.0:
        raise SystemExit("Task2 perfect-token reward failed")

    no_improve = json.dumps({"needs_improvement": "no", "improved_design": [], "reasoning": ""})
    score = compute_score("task5", no_improve, {"should_improve": False}, {"task": "task5"})
    if score < 0.99:
        raise SystemExit("Task5 no-improvement reward failed")

    if os.environ.get("RFBENCH_SURROGATE_PATH"):
        print("Surrogate checkpoint is set; reward_router will lazy-load it during GRPO.")
    print(json.dumps({"ok": True, "rasterizer": raster}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
