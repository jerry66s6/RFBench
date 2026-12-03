from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np


SVG_XML_NAMESPACE = "http:" + "//" + "www" + ".w3.org/2000/svg"


@dataclass(frozen=True)
class PixelGridSpec:
    """Physical geometry defaults for the initial two-port pixel template."""

    grid_n: int = 16
    board_width_mm: float = 30.0
    board_height_mm: float = 24.0
    pixel_region_width_mm: float = 20.0
    pixel_region_height_mm: float = 20.0
    feed_width_mm: float = 1.15

    @property
    def pixel_width_mm(self) -> float:
        return self.pixel_region_width_mm / self.grid_n

    @property
    def pixel_height_mm(self) -> float:
        return self.pixel_region_height_mm / self.grid_n

    @property
    def board_x_min_mm(self) -> float:
        return -0.5 * self.board_width_mm

    @property
    def board_x_max_mm(self) -> float:
        return 0.5 * self.board_width_mm

    @property
    def board_y_min_mm(self) -> float:
        return -0.5 * self.board_height_mm

    @property
    def board_y_max_mm(self) -> float:
        return 0.5 * self.board_height_mm

    @property
    def region_x_min_mm(self) -> float:
        return -0.5 * self.pixel_region_width_mm

    @property
    def region_x_max_mm(self) -> float:
        return 0.5 * self.pixel_region_width_mm

    @property
    def region_y_min_mm(self) -> float:
        return -0.5 * self.pixel_region_height_mm

    @property
    def region_y_max_mm(self) -> float:
        return 0.5 * self.pixel_region_height_mm

    def as_dict(self) -> dict:
        return asdict(self)

    def validate_image(self, image: np.ndarray) -> np.ndarray:
        arr = np.asarray(image, dtype=np.uint8)
        if arr.shape != (self.grid_n, self.grid_n):
            raise ValueError(f"Expected image shape {(self.grid_n, self.grid_n)}, got {arr.shape}")
        if not np.isin(arr, [0, 1]).all():
            raise ValueError("Pixel image must be binary 0/1.")
        return arr

    def pixel_bounds_mm(self, row: int, col: int) -> tuple[float, float, float, float]:
        """Return lower-left / upper-right bounds for one pixel in millimeters."""

        x0 = self.region_x_min_mm + col * self.pixel_width_mm
        x1 = x0 + self.pixel_width_mm
        y1 = self.region_y_max_mm - row * self.pixel_height_mm
        y0 = y1 - self.pixel_height_mm
        return (x0, y0, x1, y1)

    def metal_rectangles_mm(self, image: np.ndarray, merge_row_runs: bool = True) -> list[dict[str, float]]:
        """Convert metal pixels to ADS-friendly rectangles.

        Rectangles use a board-centered coordinate system in millimeters.
        Adjacent metal pixels in the same row are merged by default to reduce
        geometry count before ADS import.
        """

        arr = self.validate_image(image)
        rectangles: list[dict[str, float]] = []
        for row in range(self.grid_n):
            col = 0
            while col < self.grid_n:
                if arr[row, col] == 0:
                    col += 1
                    continue
                run_start = col
                run_end = col
                if merge_row_runs:
                    while run_end + 1 < self.grid_n and arr[row, run_end + 1] == 1:
                        run_end += 1
                x0, y0, _, y1 = self.pixel_bounds_mm(row, run_start)
                _, _, x1, _ = self.pixel_bounds_mm(row, run_end)
                rectangles.append({"x0_mm": x0, "y0_mm": y0, "x1_mm": x1, "y1_mm": y1})
                col = run_end + 1
        return rectangles

    def feed_rectangles_mm(self) -> list[dict[str, float | str]]:
        half_feed = 0.5 * self.feed_width_mm
        return [
            {
                "name": "feed_p1",
                "x0_mm": self.board_x_min_mm,
                "y0_mm": -half_feed,
                "x1_mm": self.region_x_min_mm,
                "y1_mm": half_feed,
            },
            {
                "name": "feed_p2",
                "x0_mm": self.region_x_max_mm,
                "y0_mm": -half_feed,
                "x1_mm": self.board_x_max_mm,
                "y1_mm": half_feed,
            },
        ]

    def port_locations_mm(self) -> list[dict[str, float | int | str]]:
        return [
            {"port": 1, "name": "P1", "x_mm": self.board_x_min_mm, "y_mm": 0.0, "angle_deg": 180.0},
            {"port": 2, "name": "P2", "x_mm": self.board_x_max_mm, "y_mm": 0.0, "angle_deg": 0.0},
        ]

    def feed_contact_rows(self) -> list[int]:
        """Rows in the pixel region that overlap the centered feed line."""

        rows: list[int] = []
        y0_feed = -0.5 * self.feed_width_mm
        y1_feed = 0.5 * self.feed_width_mm
        for row in range(self.grid_n):
            _, y0, _, y1 = self.pixel_bounds_mm(row, 0)
            if y0 < y1_feed and y1 > y0_feed:
                rows.append(row)
        return rows


def geometry_to_tokens(image: np.ndarray) -> str:
    """Encode a binary image as row-wise geometry tokens."""

    arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError("Expected a 2-D binary image.")
    rows = ["".join("1" if int(v) else "0" for v in row) for row in arr]
    return "<GEOM_START>\n" + "\n".join(rows) + "\n<GEOM_END>"


def tokens_to_geometry(text: str) -> np.ndarray:
    """Parse row-wise geometry tokens into a binary matrix."""

    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if lines and lines[0] == "<GEOM_START>":
        lines = lines[1:]
    if lines and lines[-1] == "<GEOM_END>":
        lines = lines[:-1]
    if not lines:
        raise ValueError("No geometry rows found.")
    width = len(lines[0])
    if width == 0:
        raise ValueError("Geometry rows must not be empty.")
    image = []
    for idx, row in enumerate(lines):
        if len(row) != width:
            raise ValueError(f"Row {idx} has width {len(row)}, expected {width}.")
        if any(ch not in {"0", "1"} for ch in row):
            raise ValueError(f"Row {idx} contains non-binary characters.")
        image.append([1 if ch == "1" else 0 for ch in row])
    if len(image) != width:
        raise ValueError(f"Expected square geometry, got {len(image)}x{width}.")
    return np.asarray(image, dtype=np.uint8)


def rectangles_to_svg(
    rectangles: Iterable[dict[str, float]],
    spec: PixelGridSpec,
    stroke_width: float = 0.04,
) -> str:
    """Render a simple SVG preview for visual QC."""

    width = spec.board_width_mm
    height = spec.board_height_mm
    view_box = f"{spec.board_x_min_mm} {spec.board_y_min_mm} {width} {height}"
    parts = [
        f'<svg xmlns="{SVG_XML_NAMESPACE}" viewBox="{view_box}" width="900" height="720">',
        '<rect x="{:.6g}" y="{:.6g}" width="{:.6g}" height="{:.6g}" fill="#f7f8fb" stroke="#1f2937" stroke-width="{:.6g}"/>'.format(
            spec.board_x_min_mm,
            spec.board_y_min_mm,
            width,
            height,
            stroke_width,
        ),
    ]
    for rect in rectangles:
        x = rect["x0_mm"]
        y = rect["y0_mm"]
        w = rect["x1_mm"] - rect["x0_mm"]
        h = rect["y1_mm"] - rect["y0_mm"]
        parts.append(
            '<rect x="{:.6g}" y="{:.6g}" width="{:.6g}" height="{:.6g}" fill="#c58b20" stroke="#6b4b12" stroke-width="{:.6g}"/>'.format(
                x,
                y,
                w,
                h,
                stroke_width,
            )
        )
    for port in spec.port_locations_mm():
        parts.append(
            '<circle cx="{:.6g}" cy="{:.6g}" r="0.35" fill="#2563eb"><title>{}</title></circle>'.format(
                port["x_mm"],
                port["y_mm"],
                port["name"],
            )
        )
    parts.append("</svg>")
    return "\n".join(parts)
