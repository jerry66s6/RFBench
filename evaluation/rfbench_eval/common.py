from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable


S_KEYS = ("S11", "S12", "S21", "S22")
RESPONSE_TYPES = (
    "broadband_through",
    "broadband_attenuating",
    "lowpass",
    "bandpass",
    "bandstop_notch",
    "resonant_or_shaped",
)

CANVAS_X_MIN = -15.0
CANVAS_Y_MIN = -12.0
CANVAS_X_MAX = 15.0
CANVAS_Y_MAX = 12.0
LEFT_PORT = (-15.0, 0.0)
RIGHT_PORT = (15.0, 0.0)
EXPECTED_PORT_RADIUS = 0.35

TASK1_OUTPUT_COLUMNS = ("output", "pred_svg", "prediction", "raw_output")
TASK2_OUTPUT_COLUMNS = ("pred_token", "output_token", "prediction", "output", "raw_output")

FEATURE_COLUMNS = (
    "feed_to_feed_connected",
    "random_walk_backbone",
    "rf_center_trace",
    "stub_resonator_features",
    "left_right_symmetry",
    "top_bottom_symmetry",
    "rotation_180_symmetry",
    "random_fill_texture",
    "balanced_mirrored_structure",
    "diagonal_connected_blocks",
)
FEATURE_COLUMNS_FOR_SCORING = tuple(
    feature for feature in FEATURE_COLUMNS if feature != "diagonal_connected_blocks"
)
REFERENCE_MATCH_COLUMNS_TO_DROP = {
    "matched_reference",
    "matched_reference_rows",
    "unmatched_reference_rows",
}
OFFICIAL_SFT_TEST_SUBSET = "official_sft_test_1000"

IMPLEMENTED_CATEGORY_FEATURES = {
    "feed_to_feed_connected",
    "left_right_symmetry",
    "top_bottom_symmetry",
    "rotation_180_symmetry",
}

CATEGORY_TRUE_FEATURES = {
    "edge_connected_random": (
        "feed_to_feed_connected",
        "random_walk_backbone",
        "random_fill_texture",
    ),
    "microstrip_primitives": (
        "feed_to_feed_connected",
        "rf_center_trace",
        "stub_resonator_features",
    ),
    "rot180": (
        "feed_to_feed_connected",
        "random_walk_backbone",
        "rotation_180_symmetry",
        "random_fill_texture",
        "balanced_mirrored_structure",
    ),
    "symmetric_lr": (
        "feed_to_feed_connected",
        "random_walk_backbone",
        "left_right_symmetry",
        "random_fill_texture",
        "balanced_mirrored_structure",
    ),
    "symmetric_tb": (
        "feed_to_feed_connected",
        "random_walk_backbone",
        "top_bottom_symmetry",
        "random_fill_texture",
        "balanced_mirrored_structure",
    ),
}

CATEGORY_ALIASES = {
    "edge_connected_random": "edge_connected_random",
    "edge-connected random": "edge_connected_random",
    "edge_connected": "edge_connected_random",
    "edge connected random": "edge_connected_random",
    "random_walk": "edge_connected_random",
    "microstrip_primitives": "microstrip_primitives",
    "microstrip-inspired primitives": "microstrip_primitives",
    "microstrip inspired primitives": "microstrip_primitives",
    "microstrip": "microstrip_primitives",
    "rot180": "rot180",
    "rotational_180": "rot180",
    "180-degree rotational symmetry": "rot180",
    "180 degree rotational symmetry": "rot180",
    "left-right symmetric": "symmetric_lr",
    "left_right_symmetric": "symmetric_lr",
    "left_right_symmetry": "symmetric_lr",
    "symmetric_lr": "symmetric_lr",
    "top-bottom symmetric": "symmetric_tb",
    "top_bottom_symmetric": "symmetric_tb",
    "top_bottom_symmetry": "symmetric_tb",
    "symmetric_tb": "symmetric_tb",
}

RESPONSE_TYPE_ALIASES = {
    "broadband through": "broadband_through",
    "broadband_through": "broadband_through",
    "through": "broadband_through",
    "broadband attenuating": "broadband_attenuating",
    "broadband_attenuating": "broadband_attenuating",
    "attenuating": "broadband_attenuating",
    "lowpass": "lowpass",
    "low pass": "lowpass",
    "bandpass": "bandpass",
    "band pass": "bandpass",
    "bandstop notch": "bandstop_notch",
    "bandstop_notch": "bandstop_notch",
    "band stop notch": "bandstop_notch",
    "notch": "bandstop_notch",
    "resonant or shaped": "resonant_or_shaped",
    "resonant_or_shaped": "resonant_or_shaped",
    "resonant": "resonant_or_shaped",
    "shaped": "resonant_or_shaped",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def official_sft_test_design_ids(repo_root: Path) -> set[str]:
    path = repo_root / "data/splits/official_test_ids.txt"
    design_ids = {
        norm_design_id(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    if len(design_ids) != 1000:
        raise ValueError(
            f"Expected 1000 official SFT test design ids in {path}, found {len(design_ids)}"
        )
    return design_ids


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        ordered: list[str] = []
        seen: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    ordered.append(key)
        fieldnames = ordered
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def drop_columns(rows: list[dict[str, Any]], columns: set[str]) -> list[dict[str, Any]]:
    return [{key: value for key, value in row.items() if key not in columns} for row in rows]


def first_present(row: dict[str, str], names: Iterable[str]) -> str:
    for name in names:
        value = row.get(name)
        if value is not None and str(value).strip() != "":
            return str(value)
    return ""


def mean(values: Iterable[float]) -> float | None:
    vals = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not vals:
        return None
    return sum(vals) / len(vals)


def output_summary_group(output_file: str) -> str:
    stem = Path(str(output_file or "")).stem.strip()
    stem = stem.replace("_", " ")
    stem = re.sub(r"\bLiama\b", "Llama", stem, flags=re.I)
    stem = re.sub(r"\btask\s+(\d)", r"task\1", stem, flags=re.I)
    stem = re.sub(r"\s+", " ", stem).strip()
    return stem


def output_summary_key(output_file: str) -> str:
    return output_summary_group(output_file).lower()


def output_group_fields(rows: list[dict[str, Any]]) -> dict[str, Any]:
    output_files = sorted({str(row.get("output_file", "")) for row in rows if row.get("output_file")})
    output_group = output_summary_group(output_files[0]) if output_files else ""
    return {
        "output_file": output_group,
        "output_group": output_group,
        "output_files": ";".join(output_files),
        "output_file_count": len(output_files),
    }


def norm_design_id(value: str) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    if text.startswith("task"):
        tail = text.rsplit("_", 1)[-1]
        if tail.isdigit():
            return tail.zfill(12)
    if text.isdigit():
        return text.zfill(12)
    return text


def row_keys(row: dict[str, str]) -> list[str]:
    keys: list[str] = []
    sample_id = (row.get("sample_id") or "").strip()
    design_id = norm_design_id(row.get("design_id") or row.get("current_design_id") or "")
    if sample_id:
        keys.append(f"sample:{sample_id}")
        if sample_id.startswith("task") and "_" in sample_id:
            keys.append(f"design:{norm_design_id(sample_id)}")
    if design_id:
        keys.append(f"design:{design_id}")
    return keys


def index_reference(
    rows: list[dict[str, str]],
    id_columns: tuple[str, ...] = ("sample_id", "design_id"),
) -> dict[str, dict[str, str]]:
    index: dict[str, dict[str, str]] = {}
    for row in rows:
        for column in id_columns:
            value = (row.get(column) or "").strip()
            if not value:
                continue
            key = f"sample:{value}" if column == "sample_id" else f"design:{norm_design_id(value)}"
            index.setdefault(key, row)
    return index


def lookup_reference(row: dict[str, str], index: dict[str, dict[str, str]]) -> dict[str, str] | None:
    for key in row_keys(row):
        if key in index:
            return index[key]
    return None


def strip_fences(text: str) -> str:
    value = str(text or "").strip()
    value = re.sub(r"^```(?:json|text|svg)?\s*", "", value, flags=re.I)
    value = re.sub(r"\s*```$", "", value).strip()
    return value


def normalize_category(value: str) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    key = text.lower().strip().replace("-", "_").replace(" ", "_")
    if key in CATEGORY_ALIASES:
        return CATEGORY_ALIASES[key]
    spaced = text.lower().strip().replace("_", " ")
    return CATEGORY_ALIASES.get(spaced, key)


def normalize_response_type(value: object) -> str:
    text = str(value or "").strip().lower()
    if not text:
        return ""
    text = re.sub(r"^['\"]|['\"]$", "", text)
    key = text.replace("-", "_").replace(" ", "_")
    if key in RESPONSE_TYPE_ALIASES:
        return RESPONSE_TYPE_ALIASES[key]
    spaced = key.replace("_", " ")
    if spaced in RESPONSE_TYPE_ALIASES:
        return RESPONSE_TYPE_ALIASES[spaced]
    return key if key in RESPONSE_TYPES else key


def normalize_yes_no(value: object) -> str:
    text = str(value or "").strip().lower()
    if not text:
        return ""
    text = re.sub(r"^['\"]|['\"]$", "", text)
    if text in {"yes", "y", "true", "1", "needs_improvement", "improve"}:
        return "yes"
    if text in {"no", "n", "false", "0", "none", "no_improvement"}:
        return "no"
    if "yes" in text or "true" in text:
        return "yes"
    if "no" in text or "false" in text:
        return "no"
    return ""


def normalize_bool(value: object) -> str:
    text = str(value or "").strip().lower()
    if not text:
        return ""
    text = re.sub(r"^['\"]|['\"]$", "", text)
    if text in {"true", "t", "yes", "y", "1"}:
        return "true"
    if text in {"false", "f", "no", "n", "0"}:
        return "false"
    if "true" in text or "yes" in text:
        return "true"
    if "false" in text or "no" in text:
        return "false"
    return ""


def parse_json_object(raw: str) -> Any | None:
    text = strip_fences(raw)
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if 0 <= start < end:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    return None


def parse_float(value: object) -> float | None:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def classification_metrics(
    pairs: list[tuple[str, str]],
    labels: tuple[str, ...],
) -> dict[str, Any]:
    if not pairs:
        return {
            "accuracy": None,
            "macro_f1": None,
            "confusion_matrix": {},
            "evaluable_samples": 0,
        }
    correct = sum(1 for gt, pred in pairs if gt == pred)
    f1s: list[float] = []
    for label in labels:
        tp = sum(1 for gt, pred in pairs if gt == label and pred == label)
        fp = sum(1 for gt, pred in pairs if gt != label and pred == label)
        fn = sum(1 for gt, pred in pairs if gt == label and pred != label)
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom else 0.0)
    matrix: dict[str, dict[str, int]] = {}
    pred_labels = sorted({pred or "invalid" for _, pred in pairs}.union(labels))
    for label in labels:
        matrix[label] = {pred_label: 0 for pred_label in pred_labels}
    for gt, pred in pairs:
        if gt not in matrix:
            matrix[gt] = {pred_label: 0 for pred_label in pred_labels}
        matrix[gt][pred or "invalid"] = matrix[gt].get(pred or "invalid", 0) + 1
    return {
        "accuracy": correct / len(pairs),
        "macro_f1": sum(f1s) / len(f1s),
        "confusion_matrix": matrix,
        "evaluable_samples": len(pairs),
    }
