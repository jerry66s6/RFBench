"""Convert RFbench primitive rect/circle text to the official 16x16 token grid."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np


GRID_SIZE = 16
CELL = 1.25
X_MIN = -10.0
X_MAX = 10.0
Y_TOP = 8.75
Y_BOTTOM = -11.25
TOL = 1e-6


@dataclass(frozen=True)
class Primitive:
    tag: str
    attrs: dict[str, str]
    raw: str


class PrimitiveParseError(ValueError):
    pass


ATTR_RE = re.compile(r"([A-Za-z_][\w:.-]*)\s*=\s*(['\"])(.*?)\2")
TAG_RE = re.compile(r"<\s*(rect|circle)\b([^>]*)/?>", re.I)
BARE_RE = re.compile(r"^\s*(rect|circle)\b(.*)$", re.I)


def strip_fences(text: str) -> str:
    text = str(text).strip()
    text = re.sub(r"^```(?:json|svg|xml|text)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def primitives_to_text(value: Any) -> str:
    if isinstance(value, list):
        return "\n".join(str(x) for x in value)
    if isinstance(value, dict):
        for key in ("improved_design", "design", "primitives", "svg"):
            if key in value:
                return primitives_to_text(value[key])
        return json.dumps(value)
    text = strip_fences(str(value))
    try:
        parsed = json.loads(text)
    except Exception:
        return text
    if isinstance(parsed, (list, dict)):
        return primitives_to_text(parsed)
    return text


def parse_primitives(value: Any, strict: bool = True) -> list[Primitive]:
    text = primitives_to_text(value)
    primitives: list[Primitive] = []

    for match in TAG_RE.finditer(text):
        tag = match.group(1).lower()
        attrs = {m.group(1): m.group(3) for m in ATTR_RE.finditer(match.group(2))}
        primitives.append(Primitive(tag, attrs, match.group(0)))

    if primitives:
        return primitives

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("<") and not TAG_RE.search(line):
            if strict:
                raise PrimitiveParseError(f"unsupported SVG/XML line: {line[:120]}")
            continue
        match = BARE_RE.match(line)
        if not match:
            if strict:
                raise PrimitiveParseError(f"unsupported primitive line: {line[:120]}")
            continue
        tag = match.group(1).lower()
        attrs = {m.group(1): m.group(3) for m in ATTR_RE.finditer(match.group(2))}
        primitives.append(Primitive(tag, attrs, line))

    if not primitives and strict:
        raise PrimitiveParseError("no rect/circle primitives found")
    return primitives


def _float(attrs: dict[str, str], key: str, raw: str) -> float:
    if key not in attrs:
        raise PrimitiveParseError(f"missing {key} in primitive: {raw}")
    try:
        value = float(attrs[key])
    except Exception as exc:
        raise PrimitiveParseError(f"invalid numeric {key}={attrs[key]!r} in {raw}") from exc
    if not math.isfinite(value):
        raise PrimitiveParseError(f"non-finite numeric {key}={attrs[key]!r} in {raw}")
    return value


def is_background_rect(x: float, y: float, w: float, h: float) -> bool:
    if w <= 0 or h <= 0:
        return False
    if x <= -15.0 + TOL and y <= -12.0 + TOL and w >= 30.0 - TOL and h >= 24.0 - TOL:
        return True
    if x <= X_MIN + TOL and (x + w) >= X_MAX - TOL and y >= Y_TOP - TOL and (y - h) <= Y_BOTTOM + TOL:
        return True
    if w >= 20.0 - TOL and h >= 20.0 - TOL:
        return True
    return False


def _cell_bounds(row: int, col: int) -> tuple[float, float, float, float]:
    left = X_MIN + col * CELL
    right = left + CELL
    top = Y_TOP - row * CELL
    bottom = top - CELL
    return left, right, bottom, top


def _intervals_overlap(a0: float, a1: float, b0: float, b1: float) -> bool:
    return min(a1, b1) - max(a0, b0) > TOL


def rect_to_binary(
    matrix: np.ndarray,
    x: float,
    y: float,
    w: float,
    h: float,
) -> None:
    if w <= 0 or h <= 0:
        raise PrimitiveParseError(f"rect width/height must be positive, got {w}, {h}")
    left = x
    right = x + w
    top = y
    bottom = y - h

    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            cell_left, cell_right, cell_bottom, cell_top = _cell_bounds(row, col)
            if _intervals_overlap(left, right, cell_left, cell_right) and _intervals_overlap(bottom, top, cell_bottom, cell_top):
                matrix[row, col] = 1

    # Official prompt rule: feed rects outside the grid that touch x=-10 or x=10
    # still mark the boundary cell on overlapping rows.
    for row in range(GRID_SIZE):
        _, _, cell_bottom, cell_top = _cell_bounds(row, 0)
        if not _intervals_overlap(bottom, top, cell_bottom, cell_top):
            continue
        if right <= X_MIN + TOL and right >= X_MIN - TOL:
            matrix[row, 0] = 1
        if left >= X_MAX - TOL and left <= X_MAX + TOL:
            matrix[row, GRID_SIZE - 1] = 1


def primitives_to_binary(value: Any, strict: bool = True) -> np.ndarray:
    matrix = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    for prim in parse_primitives(value, strict=strict):
        if prim.tag == "circle":
            # Port markers are not geometry tokens.
            _float(prim.attrs, "cx", prim.raw)
            _float(prim.attrs, "cy", prim.raw)
            _float(prim.attrs, "r", prim.raw)
            continue
        if prim.tag != "rect":
            if strict:
                raise PrimitiveParseError(f"unsupported primitive tag: {prim.tag}")
            continue
        x = _float(prim.attrs, "x", prim.raw)
        y = _float(prim.attrs, "y", prim.raw)
        w = _float(prim.attrs, "width", prim.raw)
        h = _float(prim.attrs, "height", prim.raw)
        if is_background_rect(x, y, w, h):
            continue
        rect_to_binary(matrix, x, y, w, h)
    return matrix


def primitives_to_token(value: Any, strict: bool = True) -> str:
    matrix = primitives_to_binary(value, strict=strict)
    return "\n".join("".join(str(int(x)) for x in row) for row in matrix)

