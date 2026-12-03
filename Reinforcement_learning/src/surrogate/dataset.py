"""PyTorch dataset over the two-file RFbench H5 corpus."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from utils.io_utils import DesignEntry, build_h5_index, load_h5_frequency_ghz, read_id_file


class RFH5Dataset(Dataset):
    """Returns x [1,16,16] and y [2,201,2,2] where channel 0 real, 1 imag."""

    def __init__(
        self,
        h5_paths: list[str | Path],
        id_file: str | Path | None = None,
        design_ids: list[str] | None = None,
    ):
        self.index = build_h5_index(h5_paths)
        if design_ids is None:
            if id_file is None:
                design_ids = sorted(self.index)
            else:
                design_ids = read_id_file(id_file)
        missing = [x for x in design_ids if x not in self.index]
        if missing:
            raise ValueError(f"{len(missing)} ids missing from H5 index, first={missing[:5]}")
        self.design_ids = list(design_ids)
        self._handles: dict[str, h5py.File] = {}
        self.frequency_ghz = load_h5_frequency_ghz(self.index[self.design_ids[0]])

    def __len__(self) -> int:
        return len(self.design_ids)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_handles"] = {}
        return state

    def close(self) -> None:
        for h5 in self._handles.values():
            try:
                h5.close()
            except Exception:
                pass
        self._handles = {}

    def _h5(self, path: str) -> h5py.File:
        if path not in self._handles:
            self._handles[path] = h5py.File(path, "r")
        return self._handles[path]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        design_id = self.design_ids[idx]
        entry: DesignEntry = self.index[design_id]
        group = self._h5(entry.h5_path)["categories"][entry.category]
        x = np.asarray(group["image_binary"][entry.index], dtype=np.float32)
        s_real = np.asarray(group["s_real"][entry.index], dtype=np.float32)
        s_imag = np.asarray(group["s_imag"][entry.index], dtype=np.float32)
        y = np.stack([s_real, s_imag], axis=0)
        return {
            "design_id": design_id,
            "x": torch.from_numpy(x),
            "y": torch.from_numpy(y),
        }

