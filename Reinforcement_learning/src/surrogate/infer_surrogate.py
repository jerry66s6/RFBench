#!/usr/bin/env python3
"""Run a trained RF surrogate on ids or a binary token grid."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rewards.parse_outputs import parse_binary_grid
from surrogate.dataset import RFH5Dataset
from surrogate.model import SimpleRFSurrogate
from utils.io_utils import (
    array_to_sparam_dict,
    format_design_id,
    read_id_file,
    repo_root_from_file,
)


def parse_args() -> argparse.Namespace:
    repo = repo_root_from_file()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--raw-h5", action="append", default=None)
    parser.add_argument("--design-id", action="append", default=[])
    parser.add_argument("--id-file", type=Path, default=None)
    parser.add_argument("--binary-token", default=None, help="16-line 0/1 token string instead of design ids.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Optional Task 3 prediction CSV; otherwise predictions are printed as JSON.",
    )
    return parser.parse_args()


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(path: Path, device: torch.device) -> tuple[SimpleRFSurrogate, np.ndarray]:
    ckpt = torch.load(path, map_location=device)
    model = SimpleRFSurrogate(**ckpt.get("model_config", {})).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, np.asarray(ckpt.get("frequency_ghz", np.linspace(1.0, 10.0, 201)), dtype=float)


def predict(model: SimpleRFSurrogate, freq: np.ndarray, matrix: np.ndarray, device: torch.device) -> dict:
    x = torch.as_tensor(matrix[None, None, :, :], dtype=torch.float32, device=device)
    with torch.no_grad():
        y = model(x).cpu().numpy()[0]
    return array_to_sparam_dict(freq, y[0], y[1])


def main() -> None:
    args = parse_args()
    repo = repo_root_from_file()
    device = torch.device(args.device or default_device())
    model, freq = load_model(args.checkpoint, device)

    outputs = []
    prediction_rows = []
    if args.binary_token:
        matrix = parse_binary_grid(args.binary_token)
        if matrix is None:
            raise SystemExit("--binary-token must be exactly 16 rows of 16 bits")
        outputs.append({"input": "binary_token", "prediction": predict(model, freq, matrix, device)})
    requested_ids = [format_design_id(x) for x in args.design_id]
    if args.id_file is not None:
        requested_ids.extend(read_id_file(args.id_file))
    requested_ids = list(dict.fromkeys(requested_ids))
    if requested_ids:
        raw_h5 = args.raw_h5 or [str(repo / "raw_data.h5"), str(repo / "raw_data_missing_20260616.h5")]
        ds = RFH5Dataset(raw_h5, design_ids=requested_ids)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
        with torch.no_grad():
            for batch in loader:
                predictions = model(batch["x"].to(device)).cpu().numpy()
                for design_id, prediction in zip(batch["design_id"], predictions):
                    prediction_dict = array_to_sparam_dict(
                        freq,
                        prediction[0],
                        prediction[1],
                    )
                    if args.output_csv is None:
                        outputs.append(
                            {"design_id": design_id, "prediction": prediction_dict}
                        )
                    else:
                        prediction_rows.append(
                            {
                                "design_id": design_id,
                                "sample_id": f"task3_{design_id}",
                                "frequency_ghz": json.dumps(
                                    prediction_dict["frequency_ghz"],
                                    separators=(",", ":"),
                                ),
                                "pred_sreal_simg": json.dumps(
                                    prediction_dict,
                                    separators=(",", ":"),
                                ),
                                "pred_response_type": "",
                            }
                        )
        ds.close()
    if args.output_csv is not None:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "design_id",
            "sample_id",
            "frequency_ghz",
            "pred_sreal_simg",
            "pred_response_type",
        ]
        with args.output_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(prediction_rows)
        print(
            json.dumps(
                {"output_csv": str(args.output_csv), "predictions": len(prediction_rows)},
                indent=2,
            )
        )
    else:
        print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()
