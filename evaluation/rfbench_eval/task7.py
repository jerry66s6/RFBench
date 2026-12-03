from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any

from .common import (
    OFFICIAL_SFT_TEST_SUBSET,
    REFERENCE_MATCH_COLUMNS_TO_DROP,
    RESPONSE_TYPES,
    classification_metrics,
    drop_columns,
    index_reference,
    lookup_reference,
    norm_design_id,
    normalize_response_type,
    official_sft_test_design_ids,
    output_group_fields,
    output_summary_key,
    read_csv,
    write_csv,
)


def build_task7_reference(
    repo_root: Path,
    ground_truth_dir: Path | None = None,
) -> dict[str, dict[str, str]]:
    rows: list[dict[str, str]] = []
    if ground_truth_dir is not None:
        rows.extend(read_csv(ground_truth_dir / "task7_ground_truth.csv"))
    else:
        for rel in (
            "task7/dataset/task7_ground_truth.csv",
            "task7/missing_dataset/task7_ground_truth.csv",
        ):
            rows.extend(read_csv(repo_root / rel))
    return index_reference(rows)


def _build_task7_summary_rows(
    grouped_rows: dict[str, list[dict[str, Any]]],
    subset_name: str = "",
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for _group_key, file_rows in sorted(grouped_rows.items()):
        matched_rows = [row for row in file_rows if row.get("matched_reference")]
        pairs = [
            (str(row.get("gt_response_type", "")), str(row.get("pred_response_type", "")))
            for row in matched_rows
        ]
        class_metrics = classification_metrics(pairs, RESPONSE_TYPES)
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
                "task": "task7",
                "total_rows": len(file_rows),
                "matched_reference_rows": len(matched_rows),
                "unmatched_reference_rows": len(file_rows) - len(matched_rows),
                "invalid_prediction_rows": sum(
                    1
                    for row in file_rows
                    if row.get("pred_response_type") not in RESPONSE_TYPES
                ),
                "response_type_accuracy": class_metrics["accuracy"],
                "response_type_macro_f1": class_metrics["macro_f1"],
                "response_type_evaluable_samples": class_metrics["evaluable_samples"],
                "response_type_confusion_matrix_json": json.dumps(
                    class_metrics["confusion_matrix"],
                    sort_keys=True,
                ),
            }
        )
    return summaries


def evaluate_task7(
    repo_root: Path,
    results_dir: Path,
    ground_truth_dir: Path | None = None,
) -> dict[str, Any]:
    ref_index = build_task7_reference(repo_root, ground_truth_dir=ground_truth_dir)
    per_sample: list[dict[str, Any]] = []
    grouped_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for path in sorted((repo_root / "task7/output").glob("*.csv")):
        rows = read_csv(path)
        for row_index, row in enumerate(rows, start=1):
            ref = lookup_reference(row, ref_index)
            pred = normalize_response_type(row.get("pred_response_type") or row.get("response_type") or "")
            detail: dict[str, Any] = {
                "output_file": path.name,
                "row_index": row_index,
                "sample_id": row.get("sample_id", ""),
                "design_id": norm_design_id(row.get("design_id", "")),
                "pred_response_type": pred,
                "raw_output": row.get("raw_output", ""),
                "matched_reference": int(ref is not None),
            }
            if ref is None:
                detail.update(
                    {
                        "gt_response_type": "",
                        "category": "",
                        "correct": 0,
                    }
                )
            else:
                gt = normalize_response_type(ref.get("response_type", ""))
                detail.update(
                    {
                        "gt_response_type": gt,
                        "category": ref.get("category", ""),
                        "frequency_count": ref.get("frequency_count", ""),
                        "correct": int(gt == pred),
                    }
                )
            per_sample.append(detail)
            grouped_rows[output_summary_key(path.name)].append(detail)

    summaries = _build_task7_summary_rows(grouped_rows)
    subset_design_ids = official_sft_test_design_ids(repo_root)
    subset_rows = [
        row for row in per_sample if str(row.get("design_id", "")) in subset_design_ids
    ]
    subset_grouped_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in subset_rows:
        subset_grouped_rows[output_summary_key(str(row.get("output_file", "")))].append(row)
    subset_summary = _build_task7_summary_rows(
        subset_grouped_rows,
        subset_name=OFFICIAL_SFT_TEST_SUBSET,
    )

    write_csv(
        results_dir / "task7_metrics.csv",
        drop_columns(per_sample, REFERENCE_MATCH_COLUMNS_TO_DROP),
    )
    write_csv(
        results_dir / "task7_summary.csv",
        drop_columns(summaries, REFERENCE_MATCH_COLUMNS_TO_DROP),
    )
    write_csv(
        results_dir / "task7_1000_design_summary.csv",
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
