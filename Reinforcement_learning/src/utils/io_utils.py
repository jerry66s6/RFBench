"""Shared IO helpers for the RFbench reinforcement-learning package.

The RFbench corpus is split across two H5 files in this repo.  These helpers
build a lightweight design-id index so every downstream script can treat the
two files as one 10k corpus without first merging them.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np


S_KEYS = ("S11", "S12", "S21", "S22")
S_INDEX = {
    "S11": (0, 0),
    "S12": (0, 1),
    "S21": (1, 0),
    "S22": (1, 1),
}


@dataclass(frozen=True)
class DesignEntry:
    design_id: str
    h5_path: str
    category: str
    index: int


def repo_root_from_file() -> Path:
    return Path(__file__).resolve().parents[3]


def format_design_id(value: Any) -> str:
    """Normalize RFbench design ids to the canonical 12 digit string."""
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, np.generic):
        value = value.item()
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    if text.isdigit():
        return f"{int(text):012d}"
    return text


def decode_scalar(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.generic):
        return value.item()
    return value


def read_id_file(path: Path | str) -> list[str]:
    p = Path(path)
    return [format_design_id(line) for line in p.read_text().splitlines() if line.strip()]


def write_id_file(path: Path | str, ids: Iterable[str]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(format_design_id(x) for x in ids) + "\n", encoding="utf-8")


def load_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path: Path | str, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _category_names(h5: h5py.File) -> list[str]:
    return [format_design_id(x) if False else str(decode_scalar(x)) for x in h5["category_names"][()]]


def build_h5_index(h5_paths: Iterable[Path | str]) -> dict[str, DesignEntry]:
    """Return design_id -> entry over one or more RFbench H5 files."""
    index: dict[str, DesignEntry] = {}
    for path_like in h5_paths:
        path = str(Path(path_like))
        with h5py.File(path, "r") as h5:
            for category in _category_names(h5):
                group = h5["categories"][category]
                for i, raw_id in enumerate(group["design_ids"][()]):
                    design_id = format_design_id(raw_id)
                    if design_id in index:
                        prev = index[design_id]
                        raise ValueError(
                            f"duplicate design_id {design_id} in {path}:{category}; "
                            f"previously in {prev.h5_path}:{prev.category}"
                        )
                    index[design_id] = DesignEntry(
                        design_id=design_id,
                        h5_path=path,
                        category=category,
                        index=i,
                    )
    return index


def index_to_jsonable(index: dict[str, DesignEntry]) -> dict[str, dict[str, Any]]:
    return {k: asdict(v) for k, v in sorted(index.items())}


def load_h5_array(entry: DesignEntry | dict[str, Any], key: str) -> np.ndarray:
    if isinstance(entry, dict):
        entry = DesignEntry(**entry)
    with h5py.File(entry.h5_path, "r") as h5:
        return np.asarray(h5["categories"][entry.category][key][entry.index])


def load_h5_text(entry: DesignEntry | dict[str, Any], key: str) -> str:
    if isinstance(entry, dict):
        entry = DesignEntry(**entry)
    with h5py.File(entry.h5_path, "r") as h5:
        return str(decode_scalar(h5["categories"][entry.category][key][entry.index]))


def load_h5_frequency_ghz(entry: DesignEntry | dict[str, Any]) -> np.ndarray:
    if isinstance(entry, dict):
        entry = DesignEntry(**entry)
    with h5py.File(entry.h5_path, "r") as h5:
        freq_hz = np.asarray(h5["categories"][entry.category]["freq_Hz"][()])
    return freq_hz.astype(np.float64) / 1e9


def split_json_test_ids(split_json: Path | str) -> list[str]:
    """Read the existing SFT split json and return all official test ids."""
    data = load_json(split_json)
    ids: list[str] = []
    for category in sorted(data):
        cat = data[category]
        ids.extend(format_design_id(x) for x in cat.get("test", []))
    return sorted(ids)


def split_json_train_ids(split_json: Path | str) -> list[str]:
    data = load_json(split_json)
    ids: list[str] = []
    for category in sorted(data):
        cat = data[category]
        ids.extend(format_design_id(x) for x in cat.get("train", []))
    return sorted(ids)


def matrix_to_token(matrix: np.ndarray) -> str:
    arr = np.asarray(matrix)
    if arr.shape == (1, 16, 16):
        arr = arr[0]
    if arr.shape != (16, 16):
        raise ValueError(f"expected 16x16 or 1x16x16 matrix, got {arr.shape}")
    return "\n".join("".join("1" if int(v) else "0" for v in row) for row in arr)


def token_to_matrix(token: str) -> np.ndarray:
    rows = [line.strip() for line in str(token).strip().splitlines() if line.strip()]
    if len(rows) != 16 or any(len(r) != 16 for r in rows):
        raise ValueError("binary token must have exactly 16 rows of 16 chars")
    if any(ch not in "01" for row in rows for ch in row):
        raise ValueError("binary token may only contain 0/1")
    return np.asarray([[1 if ch == "1" else 0 for ch in row] for row in rows], dtype=np.uint8)


def array_to_sparam_dict(
    freq_ghz: np.ndarray,
    s_real: np.ndarray,
    s_imag: np.ndarray,
) -> dict[str, Any]:
    """Convert [F,2,2] real/imag arrays to Task3-style JSON."""
    out: dict[str, Any] = {
        "frequency_ghz": [round(float(x), 6) for x in freq_ghz],
        "s_real": {},
        "s_imag": {},
    }
    for name, idx in S_INDEX.items():
        out["s_real"][name] = [float(x) for x in s_real[:, idx[0], idx[1]]]
        out["s_imag"][name] = [float(x) for x in s_imag[:, idx[0], idx[1]]]
    return out

