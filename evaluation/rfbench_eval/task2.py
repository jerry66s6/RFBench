from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re
from typing import Any

from .common import (
    OFFICIAL_SFT_TEST_SUBSET,
    REFERENCE_MATCH_COLUMNS_TO_DROP,
    TASK2_OUTPUT_COLUMNS,
    drop_columns,
    index_reference,
    lookup_reference,
    mean,
    norm_design_id,
    official_sft_test_design_ids,
    output_group_fields,
    output_summary_key,
    read_csv,
    strip_fences,
    write_csv,
)


def parse_binary_grid(raw: str, rows: int = 16, cols: int = 16) -> tuple[list[int] | None, dict[str, Any]]:
    text = strip_fences(raw).replace("\\n", "\n")
    text = re.sub(r"</?GEOM_[A-Z]+>", "", text, flags=re.I)
    text = re.sub(r"</?geometry[^>]*>", "", text, flags=re.I)
    line_bits: list[str] = []
    for line in text.splitlines():
        stripped = re.sub(r"\s+", "", line.strip())
        if stripped and re.fullmatch(r"[01]+", stripped):
            line_bits.append(stripped)

    expected = rows * cols
    info: dict[str, Any] = {
        "valid": False,
        "format": "",
        "bit_count": 0,
        "error": "",
    }
    if len(line_bits) == rows and all(len(line) == cols for line in line_bits):
        flat = "".join(line_bits)
        info.update({"valid": True, "format": "grid", "bit_count": len(flat), "error": ""})
        return [int(char) for char in flat], info

    flat_from_lines = "".join(line_bits)
    if len(flat_from_lines) == expected:
        info.update({"valid": True, "format": "flat_from_lines", "bit_count": expected, "error": ""})
        return [int(char) for char in flat_from_lines], info

    flat_anywhere = "".join(re.findall(r"[01]", text))
    if len(flat_anywhere) == expected:
        info.update({"valid": True, "format": "flat_extracted", "bit_count": expected, "error": ""})
        return [int(char) for char in flat_anywhere], info

    info["bit_count"] = len(flat_anywhere)
    if not raw or not str(raw).strip():
        info["error"] = "empty_prediction"
    elif len(flat_anywhere) != expected:
        info["error"] = "incorrect_token_length"
    else:
        info["error"] = "malformed_token"
    return None, info


def binary_metrics(pred: list[int] | None, target: list[int], rows: int = 16, cols: int = 16) -> dict[str, Any]:
    expected = rows * cols
    if pred is None:
        pred = [0] * expected
        invalid = True
    else:
        invalid = False
    tp = sum(1 for p, t in zip(pred, target) if p == 1 and t == 1)
    fp = sum(1 for p, t in zip(pred, target) if p == 1 and t == 0)
    fn = sum(1 for p, t in zip(pred, target) if p == 0 and t == 1)
    mismatches = sum(1 for p, t in zip(pred, target) if p != t)
    pred_metal = sum(pred)
    target_metal = sum(target)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "foreground_f1": f1,
        "iou": iou,
        "normalized_hamming_distance": 1.0 if invalid else mismatches / expected,
        "exact_match": int(not invalid and mismatches == 0),
        "normalized_metal_area_difference": abs(pred_metal - target_metal) / expected,
    }


def build_task2_reference(
    repo_root: Path,
    subtask: str,
    ground_truth_dir: Path | None = None,
) -> dict[str, dict[str, str]]:
    rows: list[dict[str, str]] = []
    if ground_truth_dir is not None:
        rows.extend(read_csv(ground_truth_dir / f"{subtask}_ground_truth.csv"))
    else:
        for rel in (
            f"task2/dataset/{subtask}.csv",
            f"task2/missing_dataset/{subtask}.csv",
        ):
            rows.extend(read_csv(repo_root / rel))
    return index_reference(rows)


def aggregate_binary(file_rows: list[dict[str, Any]]) -> dict[str, Any]:
    matched_rows = [row for row in file_rows if row["matched_reference"]]
    tp = sum(int(row.get("tp", 0)) for row in matched_rows)
    fp = sum(int(row.get("fp", 0)) for row in matched_rows)
    fn = sum(int(row.get("fn", 0)) for row in matched_rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {
        "foreground_pixel_precision": precision,
        "foreground_pixel_recall": recall,
        "foreground_pixel_f1": f1,
        "iou": iou,
        "normalized_hamming_distance": mean(row["normalized_hamming_distance"] for row in matched_rows),
        "exact_match_accuracy": mean(row["exact_match"] for row in matched_rows),
        "normalized_metal_area_difference": mean(row["normalized_metal_area_difference"] for row in matched_rows),
    }


def _build_task2_summary_rows(
    grouped_rows: dict[tuple[str, str], list[dict[str, Any]]],
    subset_name: str = "",
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for (subtask, _group_key), file_rows in sorted(grouped_rows.items()):
        aggregate = aggregate_binary(file_rows)
        matched_rows = [row for row in file_rows if row.get("matched_reference")]
        summaries.append(
            {
                **output_group_fields(file_rows),
                **(
                    {
                        "subset": subset_name,
                        "subset_design_count": len(
                            {
                                str(row.get("design_id", ""))
                                for row in file_rows
                                if row.get("design_id")
                            }
                        ),
                    }
                    if subset_name
                    else {}
                ),
                "task": subtask,
                "status": "evaluated",
                "total_rows": len(file_rows),
                "matched_reference_rows": len(matched_rows),
                "unmatched_reference_rows": len(file_rows) - len(matched_rows),
                "malformed_prediction_rows": sum(
                    1 for row in matched_rows if not row.get("pred_valid")
                ),
                "incorrect_length_rows": sum(
                    1 for row in matched_rows if row.get("pred_error") == "incorrect_token_length"
                ),
                **aggregate,
            }
        )
    return summaries


def evaluate_task2(
    repo_root: Path,
    results_dir: Path,
    ground_truth_dir: Path | None = None,
) -> dict[str, Any]:
    refs = {
        "task2a": build_task2_reference(
            repo_root,
            "task2a",
            ground_truth_dir=ground_truth_dir,
        ),
        "task2b": build_task2_reference(
            repo_root,
            "task2b",
            ground_truth_dir=ground_truth_dir,
        ),
    }
    per_sample: list[dict[str, Any]] = []
    skipped_summaries: list[dict[str, Any]] = []
    grouped_rows: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for path in sorted((repo_root / "task2/output").glob("*.csv")):
        lower = path.name.lower()
        subtask = (
            "task2b"
            if "task2b" in lower or "t2b" in lower
            else "task2a"
            if "task2a" in lower or "t2a" in lower
            else ""
        )
        rows = read_csv(path)
        if not subtask:
            skipped_summaries.append(
                {
                    "output_file": path.name,
                    "task": "",
                    "status": "skipped",
                    "skip_reason": "could_not_infer_task2_subtask_from_filename",
                    "total_rows": len(rows),
                }
            )
            continue
        token_column = ""
        if rows:
            token_column = next((name for name in TASK2_OUTPUT_COLUMNS if name in rows[0]), "")
        if not token_column:
            skipped_summaries.append(
                {
                    "output_file": path.name,
                    "task": subtask,
                    "status": "skipped",
                    "skip_reason": "no_prediction_token_column",
                    "total_rows": len(rows),
                }
            )
            continue

        for row_index, row in enumerate(rows, start=1):
            ref = lookup_reference(row, refs[subtask])
            if ref is None:
                detail = {
                    "output_file": path.name,
                    "task": subtask,
                    "row_index": row_index,
                    "sample_id": row.get("sample_id", ""),
                    "design_id": norm_design_id(row.get("design_id", "")),
                    "matched_reference": 0,
                    "pred_valid": 0,
                    "pred_error": "unmatched_reference",
                }
                per_sample.append(detail)
                grouped_rows[(subtask, output_summary_key(path.name))].append(detail)
                continue
            target, target_info = parse_binary_grid(ref.get("target_token_flat") or ref.get("target_token", ""))
            if target is None:
                raise ValueError(f"Reference target token is malformed for {path.name} row {row_index}")
            pred, pred_info = parse_binary_grid(row.get(token_column, ""))
            pred_token_flat = "".join(str(value) for value in pred) if pred is not None else ""
            target_token_flat = "".join(str(value) for value in target)
            metrics = binary_metrics(pred, target)
            detail = {
                "output_file": path.name,
                "task": subtask,
                "row_index": row_index,
                "sample_id": row.get("sample_id", ""),
                "design_id": norm_design_id(row.get("design_id", "")),
                "matched_reference": 1,
                "prediction_column": token_column,
                "prediction_token": row.get(token_column, ""),
                "prediction_token_flat": pred_token_flat,
                "target_token": ref.get("target_token", ""),
                "target_token_flat": ref.get("target_token_flat", target_token_flat),
                "pred_valid": int(bool(pred_info["valid"])),
                "pred_error": pred_info["error"],
                "pred_bit_count": pred_info["bit_count"],
                "target_bit_count": target_info["bit_count"],
                **metrics,
            }
            per_sample.append(detail)
            grouped_rows[(subtask, output_summary_key(path.name))].append(detail)

    summaries = [*skipped_summaries, *_build_task2_summary_rows(grouped_rows)]
    subset_design_ids = official_sft_test_design_ids(repo_root)
    subset_rows = [
        row for row in per_sample if str(row.get("design_id", "")) in subset_design_ids
    ]
    subset_grouped_rows: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in subset_rows:
        subset_grouped_rows[
            (str(row.get("task", "")), output_summary_key(str(row.get("output_file", ""))))
        ].append(row)
    subset_summary = _build_task2_summary_rows(
        subset_grouped_rows,
        subset_name=OFFICIAL_SFT_TEST_SUBSET,
    )

    write_csv(
        results_dir / "task2_token_metrics.csv",
        drop_columns(per_sample, REFERENCE_MATCH_COLUMNS_TO_DROP),
    )
    write_csv(
        results_dir / "task2_summary.csv",
        drop_columns(summaries, REFERENCE_MATCH_COLUMNS_TO_DROP),
    )
    write_csv(
        results_dir / "task2_1000_design_summary.csv",
        drop_columns(subset_summary, REFERENCE_MATCH_COLUMNS_TO_DROP),
    )
    return {
        "summary": summaries,
        "per_sample_rows": len(per_sample),
        "subset_1000_design_ids": {
            "design_ids": len(subset_design_ids),
            "per_sample_rows": len(subset_rows),
            "summary": subset_summary,
        },
    }
