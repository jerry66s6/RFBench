from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


_PORT_RE = re.compile(r"\.s(\d+)p$", re.IGNORECASE)


@dataclass(frozen=True)
class TouchstoneData:
    path: str
    n_ports: int
    frequency_hz: np.ndarray
    s_complex: np.ndarray
    reference_ohm: float
    option_line: str

    @property
    def s_mag_db(self) -> np.ndarray:
        return 20.0 * np.log10(np.maximum(np.abs(self.s_complex), 1e-30))

    @property
    def s_phase_rad(self) -> np.ndarray:
        return np.angle(self.s_complex)

    def summary(self) -> dict:
        return {
            "path": self.path,
            "n_ports": self.n_ports,
            "num_frequency_points": int(self.frequency_hz.size),
            "frequency_start_Hz": float(self.frequency_hz[0]) if self.frequency_hz.size else None,
            "frequency_stop_Hz": float(self.frequency_hz[-1]) if self.frequency_hz.size else None,
            "reference_ohm": self.reference_ohm,
            "option_line": self.option_line,
            "s_shape": list(self.s_complex.shape),
        }


def infer_n_ports(path: Path) -> int:
    match = _PORT_RE.search(path.name)
    if not match:
        raise ValueError(f"Cannot infer port count from extension: {path}")
    return int(match.group(1))


def _frequency_scale(unit: str) -> float:
    return {
        "hz": 1.0,
        "khz": 1e3,
        "mhz": 1e6,
        "ghz": 1e9,
    }[unit.lower()]


def _parse_option_line(line: str) -> tuple[str, str, str, float]:
    tokens = line[1:].strip().lower().split()
    if not tokens:
        return "ghz", "s", "ma", 50.0
    freq_unit = tokens[0]
    parameter = "s"
    data_format = "ma"
    reference = 50.0
    if len(tokens) > 1:
        parameter = tokens[1]
    if len(tokens) > 2:
        data_format = tokens[2]
    if "r" in tokens:
        r_idx = tokens.index("r")
        reference = float(tokens[r_idx + 1])
    if parameter != "s":
        raise ValueError(f"Only S-parameter Touchstone files are supported, got {parameter!r}.")
    if data_format not in {"ri", "ma", "db"}:
        raise ValueError(f"Unsupported Touchstone data format: {data_format!r}.")
    return freq_unit, parameter, data_format, reference


def _pair_to_complex(a: float, b: float, data_format: str) -> complex:
    if data_format == "ri":
        return complex(a, b)
    if data_format == "ma":
        return float(a) * np.exp(1j * np.deg2rad(float(b)))
    if data_format == "db":
        return (10.0 ** (float(a) / 20.0)) * np.exp(1j * np.deg2rad(float(b)))
    raise ValueError(f"Unsupported format {data_format!r}")


def _touchstone_pairs(n_ports: int) -> list[tuple[int, int]]:
    if n_ports == 2:
        return [(0, 0), (1, 0), (0, 1), (1, 1)]
    return [(row, col) for row in range(n_ports) for col in range(n_ports)]


def read_touchstone(path: Path, n_ports: int | None = None) -> TouchstoneData:
    path = Path(path)
    if n_ports is None:
        n_ports = infer_n_ports(path)

    option_line = "# ghz s ma r 50"
    freq_unit, _, data_format, reference = _parse_option_line(option_line)
    numeric: list[float] = []

    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.split("!", 1)[0].strip()
        if not line:
            continue
        if line.startswith("#"):
            option_line = line
            freq_unit, _, data_format, reference = _parse_option_line(line)
            continue
        if line.startswith("["):
            continue
        numeric.extend(float(token) for token in line.replace(",", " ").split())

    record_len = 1 + 2 * n_ports * n_ports
    if len(numeric) % record_len:
        raise ValueError(
            f"Touchstone numeric data length {len(numeric)} is not divisible by record length {record_len}."
        )

    records = np.asarray(numeric, dtype=float).reshape((-1, record_len))
    freq_hz = records[:, 0] * _frequency_scale(freq_unit)
    s = np.zeros((records.shape[0], n_ports, n_ports), dtype=np.complex64)
    pairs = _touchstone_pairs(n_ports)
    for rec_idx, row in enumerate(records):
        values = row[1:]
        for pair_idx, (r, c) in enumerate(pairs):
            a = values[2 * pair_idx]
            b = values[2 * pair_idx + 1]
            s[rec_idx, r, c] = _pair_to_complex(a, b, data_format)

    return TouchstoneData(
        path=str(path.resolve()),
        n_ports=n_ports,
        frequency_hz=freq_hz.astype(np.float64),
        s_complex=s,
        reference_ohm=reference,
        option_line=option_line,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Parse and summarize a Touchstone file.")
    parser.add_argument("touchstone", type=Path)
    parser.add_argument("--ports", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data = read_touchstone(args.touchstone, args.ports)
    print(json.dumps(data.summary(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
