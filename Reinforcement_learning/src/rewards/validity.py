"""Geometry validity checks used by Task1/Task5 rewards."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

try:
    from .svg_to_binary import PrimitiveParseError, parse_primitives, primitives_to_binary
except ImportError:  # pragma: no cover - supports direct script-style imports
    from svg_to_binary import PrimitiveParseError, parse_primitives, primitives_to_binary


def connected_components(matrix: np.ndarray) -> list[int]:
    arr = np.asarray(matrix).astype(bool)
    seen = np.zeros_like(arr, dtype=bool)
    sizes: list[int] = []
    for r in range(arr.shape[0]):
        for c in range(arr.shape[1]):
            if not arr[r, c] or seen[r, c]:
                continue
            q: deque[tuple[int, int]] = deque([(r, c)])
            seen[r, c] = True
            size = 0
            while q:
                rr, cc = q.popleft()
                size += 1
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = rr + dr, cc + dc
                    if 0 <= nr < arr.shape[0] and 0 <= nc < arr.shape[1] and arr[nr, nc] and not seen[nr, nc]:
                        seen[nr, nc] = True
                        q.append((nr, nc))
            sizes.append(size)
    return sorted(sizes, reverse=True)


def port_summary(value: Any) -> dict[str, Any]:
    ports: list[dict[str, float | str]] = []
    for prim in parse_primitives(value, strict=False):
        if prim.tag != "circle":
            continue
        try:
            ports.append(
                {
                    "id": prim.attrs.get("id", ""),
                    "cx": float(prim.attrs["cx"]),
                    "cy": float(prim.attrs["cy"]),
                    "r": float(prim.attrs["r"]),
                }
            )
        except Exception:
            continue
    left = any(abs(float(p["cx"]) + 15.0) <= 1.5 for p in ports)
    right = any(abs(float(p["cx"]) - 15.0) <= 1.5 for p in ports)
    return {"count": len(ports), "left": left, "right": right, "ports": ports}


def validate_primitives(value: Any) -> dict[str, Any]:
    """Return a validity report with score in [0, 1]."""
    try:
        matrix = primitives_to_binary(value, strict=True)
    except PrimitiveParseError as exc:
        return {"valid": False, "score": 0.0, "error": str(exc), "matrix": None}
    except Exception as exc:
        return {"valid": False, "score": 0.0, "error": f"unexpected parse error: {exc}", "matrix": None}

    ones = int(matrix.sum())
    if ones == 0:
        return {"valid": False, "score": 0.0, "error": "empty geometry", "matrix": matrix}
    if ones > 230:
        return {"valid": False, "score": 0.0, "error": "geometry fills almost all cells", "matrix": matrix}

    comps = connected_components(matrix)
    largest = comps[0] if comps else 0
    largest_ratio = largest / max(ones, 1)
    edge_left = bool(matrix[:, 0].any())
    edge_right = bool(matrix[:, -1].any())
    ports = port_summary(value)

    score = 0.25
    if 4 <= ones <= 180:
        score += 0.20
    if largest_ratio >= 0.65:
        score += 0.20
    elif largest_ratio >= 0.40:
        score += 0.10
    if edge_left and edge_right:
        score += 0.20
    elif edge_left or edge_right:
        score += 0.08
    if ports["left"] and ports["right"]:
        score += 0.15
    elif ports["count"] == 0:
        # Some model outputs omit circles. Do not zero them if geometry reaches edges.
        score += 0.05

    valid = score >= 0.55 and edge_left and edge_right
    return {
        "valid": valid,
        "score": float(max(0.0, min(1.0, score))),
        "error": "",
        "matrix": matrix,
        "occupied_cells": ones,
        "component_sizes": comps,
        "largest_component_ratio": largest_ratio,
        "edge_left": edge_left,
        "edge_right": edge_right,
        "ports": ports,
    }
