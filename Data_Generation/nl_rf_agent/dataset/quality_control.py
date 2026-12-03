from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .parse_touchstone import read_touchstone


@dataclass(frozen=True)
class SParameterQC:
    passivity_flag: bool
    max_singular_value: float
    reciprocity_error: float
    finite_values: bool
    num_frequency_points: int

    def as_dict(self) -> dict:
        return {
            "passivity_flag": self.passivity_flag,
            "max_singular_value": self.max_singular_value,
            "reciprocity_error": self.reciprocity_error,
            "finite_values": self.finite_values,
            "num_frequency_points": self.num_frequency_points,
        }


def evaluate_sparameters(s_complex: np.ndarray, passivity_tolerance: float = 0.03) -> SParameterQC:
    s = np.asarray(s_complex)
    finite = bool(np.isfinite(s.real).all() and np.isfinite(s.imag).all())
    if s.ndim != 3 or s.shape[1] != s.shape[2]:
        raise ValueError(f"Expected S shape [F, P, P], got {s.shape}")

    max_sv = 0.0
    for matrix in s:
        if np.isfinite(matrix).all():
            max_sv = max(max_sv, float(np.linalg.svd(matrix, compute_uv=False)[0]))
    reciprocity = float(np.max(np.abs(s - np.swapaxes(s, 1, 2)))) if s.size else 0.0
    return SParameterQC(
        passivity_flag=finite and max_sv <= 1.0 + passivity_tolerance,
        max_singular_value=max_sv,
        reciprocity_error=reciprocity,
        finite_values=finite,
        num_frequency_points=int(s.shape[0]),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run simple passive reciprocal S-parameter QC.")
    parser.add_argument("touchstone", type=Path)
    parser.add_argument("--ports", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data = read_touchstone(args.touchstone, args.ports)
    qc = evaluate_sparameters(data.s_complex)
    print(json.dumps(qc.as_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
