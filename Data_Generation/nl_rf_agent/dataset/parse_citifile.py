from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from .parse_touchstone import TouchstoneData


_PORT_RE = re.compile(r"^DATA\s+S\[(\d+),(\d+)\]\s+(\w+)\s*$", re.IGNORECASE)


def _numbers(line: str) -> list[float]:
    return [float(token) for token in line.replace(",", " ").split()]


def read_momentum_citifile(path: Path) -> TouchstoneData:
    """Read the S-parameter section of a Momentum CITI file.

    The ADS Momentum CITI files observed locally declare `DATA S[i,j] RI`
    blocks followed by one `BEGIN` / `END` block per declared quantity. This
    parser intentionally consumes only the plain `S[i,j]` blocks and ignores
    auxiliary `S_50`, `S_Z0`, `GAMMA`, and impedance blocks.
    """

    path = Path(path)
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    n_ports = 0
    freq_values: list[float] = []
    data_defs: list[tuple[str, int, int, str]] = []
    all_data_defs: list[tuple[str, int | None, int | None, str]] = []

    idx = 0
    while idx < len(lines):
        line = lines[idx].strip()
        upper = line.upper()
        if upper.startswith("CONSTANT NBR_OF_PORTS"):
            n_ports = int(line.split()[-1])
        elif upper.startswith("VAR ") and " FREQ " in f" {upper} ":
            declared_count = int(line.split()[-1])
        elif upper == "VAR_LIST_BEGIN":
            idx += 1
            while idx < len(lines) and lines[idx].strip().upper() != "VAR_LIST_END":
                text = lines[idx].strip()
                if text:
                    freq_values.extend(_numbers(text))
                idx += 1
            if "declared_count" in locals() and len(freq_values) != declared_count:
                raise ValueError(f"CITI frequency count {len(freq_values)} does not match declared {declared_count}.")
        elif upper.startswith("DATA "):
            match = _PORT_RE.match(line)
            if match:
                row = int(match.group(1)) - 1
                col = int(match.group(2)) - 1
                fmt = match.group(3).upper()
                data_defs.append((line, row, col, fmt))
                all_data_defs.append(("S", row, col, fmt))
                n_ports = max(n_ports, row + 1, col + 1)
            else:
                all_data_defs.append((line, None, None, ""))
        idx += 1

    if not freq_values:
        raise ValueError(f"No CITI frequency list found in {path}")
    if not data_defs:
        raise ValueError(f"No plain DATA S[i,j] RI blocks found in {path}")

    blocks: list[list[complex]] = []
    idx = 0
    while idx < len(lines):
        if lines[idx].strip().upper() == "BEGIN":
            idx += 1
            block: list[complex] = []
            while idx < len(lines) and lines[idx].strip().upper() != "END":
                vals = _numbers(lines[idx])
                if vals:
                    if len(vals) < 2:
                        raise ValueError(f"Expected RI pair in {path}: {lines[idx]!r}")
                    block.append(complex(vals[0], vals[1]))
                idx += 1
            blocks.append(block)
        idx += 1

    if len(blocks) < len(all_data_defs):
        raise ValueError(f"CITI data block count {len(blocks)} is smaller than declared DATA count {len(all_data_defs)}.")

    s = np.zeros((len(freq_values), n_ports, n_ports), dtype=np.complex64)
    for data_idx, (_, row, col, fmt) in enumerate(all_data_defs):
        if row is None or col is None:
            continue
        if fmt != "RI":
            raise ValueError(f"Unsupported CITI S-parameter format {fmt!r}; only RI is supported.")
        values = blocks[data_idx]
        if len(values) != len(freq_values):
            raise ValueError(f"CITI block length {len(values)} does not match frequency count {len(freq_values)}.")
        s[:, row, col] = np.asarray(values, dtype=np.complex64)

    return TouchstoneData(
        path=str(path.resolve()),
        n_ports=n_ports,
        frequency_hz=np.asarray(freq_values, dtype=np.float64),
        s_complex=s,
        reference_ohm=50.0,
        option_line="CITIFILE Momentum RI",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Parse and summarize an ADS Momentum CITI file.")
    parser.add_argument("citifile", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data = read_momentum_citifile(args.citifile)
    print(json.dumps(data.summary(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
