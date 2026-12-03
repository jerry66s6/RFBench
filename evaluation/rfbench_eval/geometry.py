from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
import re
from typing import Any

from .common import (
    CANVAS_X_MAX,
    CANVAS_X_MIN,
    CANVAS_Y_MAX,
    CANVAS_Y_MIN,
    CATEGORY_TRUE_FEATURES,
    IMPLEMENTED_CATEGORY_FEATURES,
    LEFT_PORT,
    RIGHT_PORT,
    normalize_category,
    parse_float,
    strip_fences,
)


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    width: float
    height: float

    @property
    def x1(self) -> float:
        return min(self.x, self.x + self.width)

    @property
    def x2(self) -> float:
        return max(self.x, self.x + self.width)

    @property
    def y1(self) -> float:
        return min(self.y, self.y + self.height)

    @property
    def y2(self) -> float:
        return max(self.y, self.y + self.height)

    @property
    def w(self) -> float:
        return abs(self.width)

    @property
    def h(self) -> float:
        return abs(self.height)

    @property
    def area(self) -> float:
        return self.w * self.h


@dataclass(frozen=True)
class Circle:
    cx: float
    cy: float
    r: float


@dataclass
class Geometry:
    rects: list[Rect]
    circles: list[Circle]
    parse_errors: list[str]


ATTR_RE = re.compile(
    r"([A-Za-z_:][\w:.-]*)\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([^,\s>/]+))"
)
TAG_RE = re.compile(r"(?i)(?:<\s*)?(rect|circle)\b([^<>\n\r]*)")


def parse_primitives(raw_text: str) -> Geometry:
    text = strip_fences(raw_text).replace('\\"', '"')
    parsed_as_json = False
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                text = "\n".join(str(item) for item in parsed)
                parsed_as_json = True
        except json.JSONDecodeError:
            pass
    if not parsed_as_json:
        text = re.sub(r'"\s*,\s*"(?=(?:rect|circle)\b)', '"\n"', text)
        text = text.replace("\\n", "\n")

    rects: list[Rect] = []
    circles: list[Circle] = []
    errors: list[str] = []

    for match in TAG_RE.finditer(text):
        tag = match.group(1).lower()
        attrs = {
            key.lower(): value
            for key, *groups in ATTR_RE.findall(match.group(2))
            for value in [next((group for group in groups if group != ""), "")]
        }
        if tag == "rect":
            values = [parse_float(attrs.get(name)) for name in ("x", "y", "width", "height")]
            if any(value is None for value in values):
                errors.append("malformed_rect")
                continue
            rects.append(Rect(values[0], values[1], values[2], values[3]))  # type: ignore[arg-type]
        elif tag == "circle":
            values = [parse_float(attrs.get(name)) for name in ("cx", "cy", "r")]
            if any(value is None for value in values):
                errors.append("malformed_circle")
                continue
            circles.append(Circle(values[0], values[1], values[2]))  # type: ignore[arg-type]

    return Geometry(rects=rects, circles=circles, parse_errors=errors)


def approx(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


def is_expected_canvas(rect: Rect, tol: float = 1e-6) -> bool:
    return (
        approx(rect.x1, CANVAS_X_MIN, tol)
        and approx(rect.y1, CANVAS_Y_MIN, tol)
        and approx(rect.x2, CANVAS_X_MAX, tol)
        and approx(rect.y2, CANVAS_Y_MAX, tol)
    )


def is_background_like_rect(rect: Rect, index: int) -> bool:
    if is_expected_canvas(rect):
        return True
    return index == 0 and rect.area >= 600.0


def metal_rects(geometry: Geometry) -> list[Rect]:
    return [
        rect
        for index, rect in enumerate(geometry.rects)
        if not is_background_like_rect(rect, index)
    ]


def point_in_rect(point: tuple[float, float], rect: Rect, tol: float) -> bool:
    px, py = point
    return rect.x1 - tol <= px <= rect.x2 + tol and rect.y1 - tol <= py <= rect.y2 + tol


def interval_overlap_length(a1: float, a2: float, b1: float, b2: float) -> float:
    return min(a2, b2) - max(a1, b1)


def rects_connected(a: Rect, b: Rect, tol: float = 1e-9) -> bool:
    x_overlap = interval_overlap_length(a.x1, a.x2, b.x1, b.x2)
    y_overlap = interval_overlap_length(a.y1, a.y2, b.y1, b.y2)
    x_touch_or_overlap = a.x1 <= b.x2 + tol and b.x1 <= a.x2 + tol
    y_touch_or_overlap = a.y1 <= b.y2 + tol and b.y1 <= a.y2 + tol
    if x_overlap > tol and y_touch_or_overlap:
        return True
    if y_overlap > tol and x_touch_or_overlap:
        return True
    return False


def feed_to_feed_connected(geometry: Geometry, tol: float = 1e-6) -> bool:
    rects = metal_rects(geometry)
    if not rects:
        return False

    parent = list(range(len(rects)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(a: int, b: int) -> None:
        ra = find(a)
        rb = find(b)
        if ra != rb:
            parent[rb] = ra

    for i, a in enumerate(rects):
        for j in range(i + 1, len(rects)):
            if rects_connected(a, rects[j], tol=tol):
                union(i, j)

    touches_left: set[int] = set()
    touches_right: set[int] = set()
    for index, rect in enumerate(rects):
        root = find(index)
        if point_in_rect(LEFT_PORT, rect, tol):
            touches_left.add(root)
        if point_in_rect(RIGHT_PORT, rect, tol):
            touches_right.add(root)

    return bool(touches_left.intersection(touches_right))


def port_on_metal_count(geometry: Geometry, tol: float = 1e-6) -> int:
    """Count port-marker centers that lie on a non-background metal rectangle."""
    rects = metal_rects(geometry)
    return sum(
        1
        for circle in geometry.circles
        if any(point_in_rect((circle.cx, circle.cy), rect, tol) for rect in rects)
    )


def in_canvas(geometry: Geometry, tol: float = 1e-6) -> bool:
    for rect in geometry.rects:
        if rect.x1 < CANVAS_X_MIN - tol or rect.x2 > CANVAS_X_MAX + tol:
            return False
        if rect.y1 < CANVAS_Y_MIN - tol or rect.y2 > CANVAS_Y_MAX + tol:
            return False
    for circle in geometry.circles:
        if circle.cx < CANVAS_X_MIN - tol or circle.cx > CANVAS_X_MAX + tol:
            return False
        if circle.cy < CANVAS_Y_MIN - tol or circle.cy > CANVAS_Y_MAX + tol:
            return False
    return True


def union_area(rects: list[Rect]) -> float:
    if not rects:
        return 0.0
    xs = sorted({coord for rect in rects for coord in (rect.x1, rect.x2)})
    ys = sorted({coord for rect in rects for coord in (rect.y1, rect.y2)})
    area = 0.0
    for xi in range(len(xs) - 1):
        x_mid = (xs[xi] + xs[xi + 1]) / 2.0
        dx = xs[xi + 1] - xs[xi]
        if dx <= 0:
            continue
        for yi in range(len(ys) - 1):
            y_mid = (ys[yi] + ys[yi + 1]) / 2.0
            dy = ys[yi + 1] - ys[yi]
            if dy <= 0:
                continue
            if any(rect.x1 <= x_mid <= rect.x2 and rect.y1 <= y_mid <= rect.y2 for rect in rects):
                area += dx * dy
    return area


def overlap_ratio(geometry: Geometry) -> float:
    rects = metal_rects(geometry)
    total = sum(rect.area for rect in rects)
    if total <= 0:
        return 0.0
    covered = union_area(rects)
    return max(0.0, min(1.0, (total - covered) / total))


def quantize(value: float, tol: float) -> int:
    return int(round(value / tol))


def rect_signature(rect: Rect, tol: float) -> tuple[str, int, int, int, int]:
    return (
        "rect",
        quantize(rect.x1, tol),
        quantize(rect.y1, tol),
        quantize(rect.w, tol),
        quantize(rect.h, tol),
    )


def circle_signature(circle: Circle, tol: float) -> tuple[str, int, int, int]:
    return (
        "circle",
        quantize(circle.cx, tol),
        quantize(circle.cy, tol),
        quantize(abs(circle.r), tol),
    )


def reflected_rect(rect: Rect, mode: str) -> Rect:
    x = rect.x1
    y = rect.y1
    if mode in {"lr", "rot180"}:
        x = -rect.x1 - rect.w
    if mode in {"tb", "rot180"}:
        y = -rect.y1 - rect.h
    return Rect(x=x, y=y, width=rect.w, height=rect.h)


def reflected_circle(circle: Circle, mode: str) -> Circle:
    cx = circle.cx
    cy = circle.cy
    if mode in {"lr", "rot180"}:
        cx = -cx
    if mode in {"tb", "rot180"}:
        cy = -cy
    return Circle(cx=cx, cy=cy, r=abs(circle.r))


def symmetry_check(geometry: Geometry, mode: str, tol: float) -> bool:
    rects = metal_rects(geometry)
    circles = geometry.circles
    if not rects and not circles:
        return False

    originals: Counter[tuple[Any, ...]] = Counter()
    reflected: Counter[tuple[Any, ...]] = Counter()
    for rect in rects:
        originals[rect_signature(rect, tol)] += 1
        reflected[rect_signature(reflected_rect(rect, mode), tol)] += 1
    for circle in circles:
        originals[circle_signature(circle, tol)] += 1
        reflected[circle_signature(reflected_circle(circle, mode), tol)] += 1
    return originals == reflected


def evaluate_geometry(raw_output: str, port_tol: float, symmetry_tol: float) -> dict[str, Any]:
    geometry = parse_primitives(raw_output)
    left_port_circle_count = sum(
        1
        for circle in geometry.circles
        if math.hypot(circle.cx - LEFT_PORT[0], circle.cy - LEFT_PORT[1]) <= port_tol
    )
    right_port_circle_count = sum(
        1
        for circle in geometry.circles
        if math.hypot(circle.cx - RIGHT_PORT[0], circle.cy - RIGHT_PORT[1]) <= port_tol
    )
    has_two_ports = len(geometry.circles) == 2
    inside = in_canvas(geometry)
    connected = feed_to_feed_connected(geometry)
    ports_on_metal = port_on_metal_count(geometry)
    return {
        "rect_count": len(geometry.rects),
        "circle_count": len(geometry.circles),
        "parse_error_count": len(geometry.parse_errors),
        "has_two_circles": int(len(geometry.circles) == 2),
        "left_port_circle_count": left_port_circle_count,
        "right_port_circle_count": right_port_circle_count,
        "has_left_port_circle": int(left_port_circle_count >= 1),
        "has_right_port_circle": int(right_port_circle_count >= 1),
        "exact_two_port": int(has_two_ports),
        "port_on_metal_count": ports_on_metal,
        "port_on_metal_fraction": (
            ports_on_metal / len(geometry.circles) if geometry.circles else 0.0
        ),
        "all_ports_on_metal": int(has_two_ports and ports_on_metal == 2),
        "in_canvas": int(inside),
        "feed_to_feed_connected": int(connected),
        "overall_design_correct": int(has_two_ports and inside and connected),
        "overlap_ratio": overlap_ratio(geometry),
        "left_right_symmetry": int(symmetry_check(geometry, "lr", symmetry_tol)),
        "top_bottom_symmetry": int(symmetry_check(geometry, "tb", symmetry_tol)),
        "rotation_180_symmetry": int(symmetry_check(geometry, "rot180", symmetry_tol)),
    }


def category_compliance(
    category: str,
    geometry_metrics: dict[str, Any],
) -> dict[str, Any]:
    canonical = normalize_category(category)
    required = list(CATEGORY_TRUE_FEATURES.get(canonical, ()))
    implemented_required = [
        feature for feature in required if feature in IMPLEMENTED_CATEGORY_FEATURES
    ]
    unmeasured = [
        feature for feature in required if feature not in IMPLEMENTED_CATEGORY_FEATURES
    ]
    satisfied = [
        feature
        for feature in implemented_required
        if bool(int(geometry_metrics.get(feature, 0)))
    ]
    strict_score = len(satisfied) / len(required) if required else None
    strict_full = int(len(required) > 0 and len(satisfied) == len(required))
    if implemented_required:
        measurable_score = len(satisfied) / len(implemented_required)
        measurable_full = int(len(satisfied) == len(implemented_required))
    else:
        measurable_score = None
        measurable_full = 0
    return {
        "category": canonical,
        "required_constraint_count": len(required),
        "implemented_constraint_count": len(implemented_required),
        "satisfied_implemented_constraint_count": len(satisfied),
        "category_compliance_score": strict_score,
        "full_category_compliance": strict_full,
        "measurable_category_compliance_score": measurable_score,
        "full_measurable_category_compliance": measurable_full,
        "implemented_constraints": ";".join(implemented_required),
        "satisfied_constraints": ";".join(satisfied),
        "unmeasured_required_constraints": ";".join(unmeasured),
    }
