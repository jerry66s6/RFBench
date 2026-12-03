from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from .parse_touchstone import TouchstoneData


_S_PARAM_RE = re.compile(r"^S\[(\d+),(\d+)\]$")


def read_ads_dataset(path: Path) -> TouchstoneData:
    """Read an ADS .ds file containing Momentum S-parameters."""

    from keysight.ads import dataset

    path = Path(path)
    ads_ds = dataset.open_dataset_for_reading(str(path))
    data_block = ads_ds["data"]
    frame = data_block.to_dataframe()
    freq_hz = np.asarray(frame.index.to_numpy(), dtype=np.float64)

    s_columns: list[tuple[int, int, str]] = []
    for column in frame.columns:
        match = _S_PARAM_RE.match(str(column))
        if match:
            row = int(match.group(1)) - 1
            col = int(match.group(2)) - 1
            s_columns.append((row, col, str(column)))
    if not s_columns:
        raise ValueError(f"No S-parameter columns were found in ADS dataset: {path}")

    n_ports = max(max(row, col) for row, col, _ in s_columns) + 1
    s_complex = np.zeros((freq_hz.size, n_ports, n_ports), dtype=np.complex64)
    for row, col, column in s_columns:
        s_complex[:, row, col] = np.asarray(frame[column].to_numpy(), dtype=np.complex64)

    reference = 50.0
    portz_columns = [column for column in frame.columns if str(column).startswith("PORTZ[")]
    if portz_columns:
        z0 = np.asarray(frame[portz_columns[0]].to_numpy(), dtype=np.complex128)
        if z0.size:
            reference = float(np.real(z0[0]))

    return TouchstoneData(
        path=str(path.resolve()),
        n_ports=n_ports,
        frequency_hz=freq_hz,
        s_complex=s_complex,
        reference_ohm=reference,
        option_line="ADS dataset",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Parse and summarize an ADS Momentum .ds dataset.")
    parser.add_argument("dataset", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data = read_ads_dataset(args.dataset)
    print(json.dumps(data.summary(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
