#!/usr/bin/env python3
"""Train the frozen real/imag RF surrogate used by Task1/Task5 rewards."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import yaml

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - tqdm is optional
    tqdm = None

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from surrogate.dataset import RFH5Dataset
from surrogate.model import SimpleRFSurrogate
from utils.io_utils import repo_root_from_file


def parse_args() -> argparse.Namespace:
    repo = repo_root_from_file()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-h5", action="append", default=None)
    parser.add_argument("--train-ids", type=Path, default=repo / "Reinforcement_learning" / "data" / "splits" / "surrogate_train_ids.txt")
    parser.add_argument("--val-ids", type=Path, default=repo / "Reinforcement_learning" / "data" / "splits" / "surrogate_val_ids.txt")
    parser.add_argument("--config", type=Path, default=repo / "Reinforcement_learning" / "configs" / "surrogate.yaml")
    parser.add_argument("--output-dir", type=Path, default=repo / "Reinforcement_learning" / "outputs" / "surrogate")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    if path.exists():
        data = yaml.safe_load(path.read_text()) or {}
        return data
    return {}


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def mag_db(real: torch.Tensor, imag: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return 20.0 * torch.log10(torch.clamp(torch.sqrt(real.square() + imag.square()), min=eps))


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    total = 0
    abs_component = 0.0
    abs_real = 0.0
    abs_imag = 0.0
    abs_mag = 0.0
    for batch in loader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        pred = model(x)
        n = int(np.prod(y.shape))
        total += n
        abs_component += torch.abs(pred - y).sum().item()
        abs_real += torch.abs(pred[:, 0] - y[:, 0]).sum().item()
        abs_imag += torch.abs(pred[:, 1] - y[:, 1]).sum().item()
        pred_mag = mag_db(pred[:, 0], pred[:, 1])
        true_mag = mag_db(y[:, 0], y[:, 1])
        abs_mag += torch.abs(pred_mag - true_mag).sum().item()
    denom_component = max(total, 1)
    denom_branch = max(total // 2, 1)
    return {
        "mae_complex_component": abs_component / denom_component,
        "mae_real": abs_real / denom_branch,
        "mae_imag": abs_imag / denom_branch,
        "mae_mag_db_all": abs_mag / denom_branch,
    }


def main() -> None:
    args = parse_args()
    repo = repo_root_from_file()
    config = load_config(args.config)
    raw_h5 = args.raw_h5 or config.get("raw_h5") or [
        str(repo / "raw_data.h5"),
        str(repo / "raw_data_missing_20260616.h5"),
    ]
    train_cfg = config.get("train", {})
    model_cfg = config.get("model", {})
    epochs = args.epochs or int(train_cfg.get("epochs", 30))
    batch_size = args.batch_size or int(train_cfg.get("batch_size", 128))
    lr = args.lr or float(train_cfg.get("lr", 1e-3))
    num_workers = args.num_workers if args.num_workers is not None else int(train_cfg.get("num_workers", 0))
    device = torch.device(args.device or default_device())
    mag_db_loss_weight = float(train_cfg.get("mag_db_loss_weight", 0.1))

    train_ds = RFH5Dataset(raw_h5, id_file=args.train_ids)
    val_ds = RFH5Dataset(raw_h5, id_file=args.val_ids)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = SimpleRFSurrogate(**model_cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=float(train_cfg.get("weight_decay", 1e-4)))
    loss_fn = nn.SmoothL1Loss(beta=float(train_cfg.get("huber_beta", 0.05)))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    best_metric = float("inf")
    history: list[dict[str, Any]] = []
    best_path = args.output_dir / "best_surrogate_real_imag.pt"
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_component_loss = 0.0
        train_mag_db_loss = 0.0
        batches = 0
        progress = train_loader
        if tqdm is not None:
            progress = tqdm(
                train_loader,
                desc=f"epoch {epoch}/{epochs}",
                leave=False,
                dynamic_ncols=True,
            )
        for batch in progress:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            pred = model(x)
            component_loss = loss_fn(pred, y)
            db_loss = loss_fn(mag_db(pred[:, 0], pred[:, 1]), mag_db(y[:, 0], y[:, 1]))
            loss = component_loss + mag_db_loss_weight * db_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg.get("grad_clip", 1.0)))
            opt.step()
            train_loss += loss.item()
            train_component_loss += component_loss.item()
            train_mag_db_loss += db_loss.item()
            batches += 1
            if tqdm is not None:
                progress.set_postfix(loss=f"{loss.item():.4f}")
        metrics = evaluate(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": train_loss / max(batches, 1),
            "train_component_loss": train_component_loss / max(batches, 1),
            "train_mag_db_loss": train_mag_db_loss / max(batches, 1),
            "mag_db_loss_weight": mag_db_loss_weight,
            **metrics,
        }
        history.append(row)
        print(json.dumps(row, sort_keys=True))
        if metrics["mae_complex_component"] < best_metric:
            best_metric = metrics["mae_complex_component"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model.config(),
                    "frequency_ghz": train_ds.frequency_ghz.tolist(),
                    "metrics": metrics,
                    "epoch": epoch,
                    "raw_h5": [str(x) for x in raw_h5],
                    "train_ids": str(args.train_ids),
                    "val_ids": str(args.val_ids),
                },
                best_path,
            )
    (args.output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    (args.output_dir / "best_metrics.json").write_text(json.dumps({"best_metric": best_metric, "checkpoint": str(best_path)}, indent=2) + "\n")
    print(f"Saved best checkpoint: {best_path}")


if __name__ == "__main__":
    main()
