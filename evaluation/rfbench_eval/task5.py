from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any

from .common import (
    REFERENCE_MATCH_COLUMNS_TO_DROP,
    classification_metrics,
    drop_columns,
    lookup_reference,
    norm_design_id,
    normalize_yes_no,
    output_group_fields,
    output_summary_group,
    output_summary_key,
    read_csv,
    write_csv,
)


TASK5_OUTPUT_AUDIT_FIELDNAMES = [
    "output_file",
    "output_group",
    "subset",
    "subset_id",
    "row_index",
    "sample_id",
    "design_id",
    "pred_needs_improvement",
    "gt_should_improve",
    "correct",
    "true_positive",
    "original_needs_improvement",
    "improved_design",
    "reasoning",
    "raw_output",
]


def build_task5_reference(
    repo_root: Path,
    ground_truth_dir: Path | None = None,
) -> dict[str, dict[str, str]]:
    rows: list[dict[str, str]] = []
    if ground_truth_dir is not None:
        rows.extend(read_csv(ground_truth_dir / "task5_ground_truth.csv"))
    else:
        for rel in ("task5/dataset/task5.csv", "task5/dataset/task5_test.csv"):
            rows.extend(read_csv(repo_root / rel))

        unique_rows: list[dict[str, str]] = []
        seen_design_ids: set[str] = set()
        for row in rows:
            design_id = norm_design_id(
                row.get("design_id") or row.get("current_design_id") or ""
            )
            if design_id and design_id in seen_design_ids:
                continue
            if design_id:
                seen_design_ids.add(design_id)
            unique_rows.append(row)
        rows = unique_rows

    index: dict[str, dict[str, str]] = {}
    for synthetic_index, row in enumerate(rows, start=1):
        sample_id = row.get("sample_id") or f"task5_{synthetic_index:06d}"
        current_id = norm_design_id(row.get("design_id") or row.get("current_design_id") or "")
        if current_id:
            index.setdefault(f"design:{current_id}", row)
            index.setdefault(f"sample:{current_id}", row)
        if sample_id:
            index.setdefault(f"sample:{sample_id}", row)
    return index


def _build_task5_summary_rows(
    grouped_rows: dict[str, list[dict[str, Any]]],
    subset_name: str = "",
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for _group_key, file_rows in sorted(grouped_rows.items()):
        pairs = [
            (str(row.get("gt_should_improve", "")), str(row.get("pred_needs_improvement", "")))
            for row in file_rows
            if row.get("matched_reference")
        ]
        class_metrics = classification_metrics(pairs, ("yes", "no"))
        true_positive = sum(1 for gt, pred in pairs if gt == "yes" and pred == "yes")
        false_positive = sum(1 for gt, pred in pairs if gt != "yes" and pred == "yes")
        false_negative = sum(1 for gt, pred in pairs if gt == "yes" and pred != "yes")
        precision_denominator = true_positive + false_positive
        recall_denominator = true_positive + false_negative
        precision = (
            true_positive / precision_denominator if precision_denominator else 0.0
        )
        recall = true_positive / recall_denominator if recall_denominator else 0.0
        summaries.append(
            {
                **output_group_fields(file_rows),
                "subset": subset_name,
                "subset_sample_count": len(
                    {_task5_strict_subset_id(row) for row in file_rows if _task5_strict_subset_id(row)}
                )
                if subset_name
                else "",
                "task": "task5_stage_a",
                "total_rows": len(file_rows),
                "matched_reference_rows": sum(
                    int(row.get("matched_reference", 0)) for row in file_rows
                ),
                "unmatched_reference_rows": sum(
                    1 for row in file_rows if not row.get("matched_reference")
                ),
                "invalid_prediction_rows": sum(
                    1 for row in file_rows if not row.get("pred_valid")
                ),
                "needs_improvement_accuracy": class_metrics["accuracy"],
                "needs_improvement_precision": precision,
                "needs_improvement_recall": recall,
                "needs_improvement_macro_f1": class_metrics["macro_f1"],
                "needs_improvement_evaluable_samples": class_metrics["evaluable_samples"],
                "needs_improvement_confusion_matrix_json": json.dumps(
                    class_metrics["confusion_matrix"],
                    sort_keys=True,
                ),
            }
        )
    return summaries


def _task5_strict_subset_id(row: dict[str, Any]) -> str:
    design_id = norm_design_id(str(row.get("design_id") or ""))
    if design_id:
        return design_id
    sample_id = str(row.get("sample_id") or "").strip()
    if sample_id.startswith("task5_"):
        return ""
    return norm_design_id(sample_id)


def _task5_ids_from_100_outputs(
    per_sample: list[dict[str, Any]],
) -> tuple[set[str], list[str]]:
    by_output_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_sample:
        by_output_file[str(row.get("output_file", ""))].append(row)

    subset_ids: set[str] = set()
    source_files: list[str] = []
    for output_file, rows in sorted(by_output_file.items()):
        ids = {_task5_strict_subset_id(row) for row in rows}
        ids.discard("")
        if len(rows) == 100 and len(ids) == 100:
            subset_ids.update(ids)
            source_files.append(output_file)
    return subset_ids, source_files


def _task5_is_true_positive(row: dict[str, Any]) -> bool:
    return bool(
        row.get("matched_reference")
        and row.get("pred_needs_improvement") == "yes"
        and row.get("gt_should_improve") == "yes"
    )


def _task5_output_audit_row(row: dict[str, Any], subset: str = "") -> dict[str, Any]:
    output_file = str(row.get("output_file", ""))
    return {
        "output_file": output_file,
        "output_group": output_summary_group(output_file),
        "subset": subset,
        "subset_id": _task5_strict_subset_id(row),
        "row_index": row.get("row_index", ""),
        "sample_id": row.get("sample_id", ""),
        "design_id": row.get("design_id", ""),
        "pred_needs_improvement": row.get("pred_needs_improvement", ""),
        "gt_should_improve": row.get("gt_should_improve", ""),
        "correct": row.get("correct", ""),
        "true_positive": int(_task5_is_true_positive(row)),
        "original_needs_improvement": row.get("original_needs_improvement", ""),
        "improved_design": row.get("improved_design", ""),
        "reasoning": row.get("reasoning", ""),
        "raw_output": row.get("raw_output", ""),
    }


def _task5_true_positive_rows(per_sample: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [_task5_output_audit_row(row) for row in per_sample if _task5_is_true_positive(row)]


def evaluate_task5(
    repo_root: Path,
    results_dir: Path,
    ground_truth_dir: Path | None = None,
) -> dict[str, Any]:
    ref_index = build_task5_reference(repo_root, ground_truth_dir=ground_truth_dir)
    per_sample: list[dict[str, Any]] = []
    grouped_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for path in sorted((repo_root / "task5/output").glob("*.csv")):
        rows = read_csv(path)
        for row_index, row in enumerate(rows, start=1):
            sid = (row.get("sample_id") or "").strip()
            if sid.startswith("task5_"):
                ref = ref_index.get(f"sample:{sid}")
            else:
                ref = lookup_reference(row, ref_index)
                if ref is None and sid:
                    ref = ref_index.get(f"sample:{sid}")
            pred = normalize_yes_no(row.get("needs_improvement") or "")
            canonical_design_id = ""
            if ref is not None:
                canonical_design_id = norm_design_id(
                    ref.get("design_id") or ref.get("current_design_id") or ""
                )
            detail = {
                "output_file": path.name,
                "output_group": output_summary_group(path.name),
                "row_index": row_index,
                "sample_id": row.get("sample_id", ""),
                "design_id": canonical_design_id
                or norm_design_id(row.get("design_id", "")),
                "pred_needs_improvement": pred,
                "pred_valid": int(bool(pred)),
                "matched_reference": int(ref is not None),
                "original_needs_improvement": row.get("needs_improvement", ""),
                "improved_design": row.get("improved_design", ""),
                "reasoning": row.get("reasoning", ""),
                "raw_output": row.get("raw_output", ""),
            }
            if ref is None:
                detail["gt_should_improve"] = ""
                detail["correct"] = 0
            else:
                gt = normalize_yes_no(ref.get("should_improve") or "")
                detail["gt_should_improve"] = gt
                detail["correct"] = int(gt == pred)
            per_sample.append(detail)
            grouped_rows[output_summary_key(path.name)].append(detail)

    summaries = _build_task5_summary_rows(grouped_rows)

    subset_ids, subset_source_files = _task5_ids_from_100_outputs(per_sample)
    subset_rows = [row for row in per_sample if _task5_strict_subset_id(row) in subset_ids]
    subset_grouped_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in subset_rows:
        subset_grouped_rows[output_summary_key(str(row.get("output_file", "")))].append(row)
    subset_summary = _build_task5_summary_rows(
        subset_grouped_rows,
        subset_name="task5_100_sample_ids",
    )
    true_positive_rows = _task5_true_positive_rows(per_sample)
    subset_output_rows = [
        _task5_output_audit_row(row, subset="task5_100_sample_ids")
        for row in subset_rows
    ]
    subset_id_rows = [
        {
            "sample_or_design_id": subset_id,
            "subset": "task5_100_sample_ids",
            "source_output_files": ";".join(subset_source_files),
        }
        for subset_id in sorted(subset_ids)
    ]
    write_csv(
        results_dir / "task5_summary.csv",
        drop_columns(summaries, REFERENCE_MATCH_COLUMNS_TO_DROP),
    )
    write_csv(results_dir / "task5_100_sample_ids.csv", subset_id_rows)
    write_csv(
        results_dir / "task5_100_sample_summary.csv",
        drop_columns(subset_summary, REFERENCE_MATCH_COLUMNS_TO_DROP),
    )
    write_csv(
        results_dir / "task5_true_positives.csv",
        true_positive_rows,
        fieldnames=TASK5_OUTPUT_AUDIT_FIELDNAMES,
    )
    write_csv(
        results_dir / "task5_100_sample_outputs.csv",
        subset_output_rows,
        fieldnames=TASK5_OUTPUT_AUDIT_FIELDNAMES,
    )
    return {
        "summary": summaries,
        "per_sample_rows": len(per_sample),
        "true_positive_rows": len(true_positive_rows),
        "subset_100_sample_ids": {
            "sample_ids": len(subset_ids),
            "per_sample_rows": len(subset_rows),
            "output_rows": len(subset_output_rows),
            "summary": subset_summary,
            "source_output_files": subset_source_files,
        },
    }
