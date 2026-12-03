from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass

import numpy as np


EDGE_NEIGHBORS = ((-1, 0), (0, -1), (0, 1), (1, 0))


@dataclass(frozen=True)
class TopologyReport:
    fill_ratio: float
    component_count: int
    largest_component_fraction: float
    has_left_right_path: bool
    has_feed_launch_contact: bool
    feed_contact_rows: tuple[int, ...]
    isolated_component_count: int
    corner_only_contact_count: int
    min_metal_run_px: int
    valid: bool
    reasons: tuple[str, ...]

    def as_dict(self) -> dict:
        data = asdict(self)
        data["reasons"] = list(self.reasons)
        return data


def _binary_image(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError("Expected a 2-D binary image.")
    return (arr > 0).astype(np.uint8)


def edge_connected_components(image: np.ndarray) -> tuple[np.ndarray, int, list[int]]:
    """Label components using 4-neighbor edge connectivity."""

    arr = _binary_image(image)
    rows, cols = arr.shape
    labels = np.zeros((rows, cols), dtype=np.int32)
    sizes: list[int] = []
    label = 0
    for r in range(rows):
        for c in range(cols):
            if arr[r, c] == 0 or labels[r, c] != 0:
                continue
            label += 1
            size = 0
            q: deque[tuple[int, int]] = deque([(r, c)])
            labels[r, c] = label
            while q:
                rr, cc = q.popleft()
                size += 1
                for dr, dc in EDGE_NEIGHBORS:
                    nr, nc = rr + dr, cc + dc
                    if nr < 0 or nr >= rows or nc < 0 or nc >= cols:
                        continue
                    if arr[nr, nc] and labels[nr, nc] == 0:
                        labels[nr, nc] = label
                        q.append((nr, nc))
            sizes.append(size)
    return labels, label, sizes


def has_left_right_path(image: np.ndarray, contact_rows: tuple[int, ...] | list[int] | None = None) -> bool:
    labels, _, _ = edge_connected_components(image)
    if contact_rows is None:
        left_edge = labels[:, 0]
        right_edge = labels[:, -1]
    else:
        rows = [int(r) for r in contact_rows]
        left_edge = labels[rows, 0]
        right_edge = labels[rows, -1]
    left_labels = set(int(v) for v in left_edge if v)
    right_labels = set(int(v) for v in right_edge if v)
    return bool(left_labels & right_labels)


def has_feed_launch_contact(
    image: np.ndarray,
    contact_rows: tuple[int, ...] | list[int] | None,
    *,
    require_all_rows: bool = True,
) -> bool:
    """Check that generated metal reaches both feed launch edges.

    ADS Momentum can drop pins when the fixed feed line touches the generated
    pixel region only through a marginal edge/corner contact. Requiring launch
    pixels on both sides keeps the port pins on simulated metal after layout
    preprocessing.
    """

    arr = _binary_image(image)
    rows = [int(r) for r in contact_rows or ()]
    if not rows:
        return True
    for row in rows:
        if row < 0 or row >= arr.shape[0]:
            return False
    contacts = [bool(arr[row, 0] and arr[row, -1]) for row in rows]
    return all(contacts) if require_all_rows else any(contacts)


def corner_only_contact_count(image: np.ndarray) -> int:
    """Count 2x2 diagonal-only copper contacts."""

    arr = _binary_image(image)
    count = 0
    for r in range(arr.shape[0] - 1):
        for c in range(arr.shape[1] - 1):
            block = arr[r : r + 2, c : c + 2]
            if np.array_equal(block, np.array([[1, 0], [0, 1]], dtype=np.uint8)):
                count += 1
            elif np.array_equal(block, np.array([[0, 1], [1, 0]], dtype=np.uint8)):
                count += 1
    return count


def min_axis_aligned_metal_run(image: np.ndarray) -> int:
    """Return the shortest horizontal or vertical run of metal pixels."""

    arr = _binary_image(image)
    runs: list[int] = []
    for axis_arr in (arr, arr.T):
        for row in axis_arr:
            run = 0
            for value in row:
                if value:
                    run += 1
                elif run:
                    runs.append(run)
                    run = 0
            if run:
                runs.append(run)
    return min(runs) if runs else 0


def evaluate_topology(
    image: np.ndarray,
    *,
    fill_ratio_min: float = 0.05,
    fill_ratio_max: float = 0.85,
    require_left_right_path: bool = True,
    feed_contact_rows: tuple[int, ...] | list[int] | None = None,
    require_feed_launch_contact: bool = False,
    feed_launch_contact_all_rows: bool = True,
    allow_isolated_metal: bool = False,
    allow_corner_only_contacts: bool = False,
    min_metal_run_px: int = 1,
) -> TopologyReport:
    """Evaluate simulation-integrity and lightweight manufacturability checks."""

    arr = _binary_image(image)
    labels, component_count, sizes = edge_connected_components(arr)
    fill_ratio = float(arr.mean())
    largest = max(sizes, default=0)
    largest_fraction = float(largest / max(int(arr.sum()), 1))
    lr_path = has_left_right_path(arr, contact_rows=feed_contact_rows)
    launch_contact = has_feed_launch_contact(
        arr,
        contact_rows=feed_contact_rows,
        require_all_rows=feed_launch_contact_all_rows,
    )
    isolated = max(component_count - 1, 0)
    corner_contacts = corner_only_contact_count(arr)
    min_run = min_axis_aligned_metal_run(arr)

    reasons: list[str] = []
    if fill_ratio < fill_ratio_min:
        reasons.append(f"fill_ratio_below_{fill_ratio_min:g}")
    if fill_ratio > fill_ratio_max:
        reasons.append(f"fill_ratio_above_{fill_ratio_max:g}")
    if require_left_right_path and not lr_path:
        reasons.append("missing_left_right_edge_path")
    if require_feed_launch_contact and not launch_contact:
        reasons.append("missing_feed_launch_contact")
    if not allow_isolated_metal and isolated:
        reasons.append("isolated_metal_components")
    if not allow_corner_only_contacts and corner_contacts:
        reasons.append("corner_only_contacts")
    if min_run and min_run < min_metal_run_px:
        reasons.append(f"metal_run_below_{min_metal_run_px}px")
    if int(arr.sum()) == 0:
        reasons.append("all_empty")
    if int(arr.sum()) == arr.size:
        reasons.append("all_metal")

    return TopologyReport(
        fill_ratio=fill_ratio,
        component_count=component_count,
        largest_component_fraction=largest_fraction,
        has_left_right_path=lr_path,
        has_feed_launch_contact=launch_contact,
        feed_contact_rows=tuple(int(r) for r in feed_contact_rows or ()),
        isolated_component_count=isolated,
        corner_only_contact_count=corner_contacts,
        min_metal_run_px=min_run,
        valid=not reasons,
        reasons=tuple(reasons),
    )


def keep_largest_component(image: np.ndarray) -> np.ndarray:
    arr = _binary_image(image)
    labels, _, sizes = edge_connected_components(arr)
    if not sizes:
        return arr
    largest_label = int(np.argmax(np.asarray(sizes)) + 1)
    return (labels == largest_label).astype(np.uint8)
