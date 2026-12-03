from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any

from .common import (
    CATEGORY_TRUE_FEATURES,
    FEATURE_COLUMNS,
    FEATURE_COLUMNS_FOR_SCORING,
    OFFICIAL_SFT_TEST_SUBSET,
    REFERENCE_MATCH_COLUMNS_TO_DROP,
    classification_metrics,
    drop_columns,
    index_reference,
    lookup_reference,
    mean,
    norm_design_id,
    normalize_bool,
    normalize_category,
    official_sft_test_design_ids,
    output_group_fields,
    output_summary_key,
    read_csv,
    write_csv,
)


def build_task6_reference(
    repo_root: Path,
    ground_truth_dir: Path | None = None,
) -> dict[str, dict[str, str]]:
    rows: list[dict[str, str]] = []
    if ground_truth_dir is not None:
        rows.extend(read_csv(ground_truth_dir / "task6_ground_truth.csv"))
    else:
        for rel in (
            "task6/dataset/task6_ground_truth.csv",
            "task6/missing_dataset/task6_ground_truth.csv",
        ):
            rows.extend(read_csv(repo_root / rel))
    return index_reference(rows)


def _build_task6_summary_rows(
    grouped_rows: dict[str, list[dict[str, Any]]],
    subset_name: str = "",
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    labels = tuple(CATEGORY_TRUE_FEATURES.keys())
    for _group_key, file_rows in sorted(grouped_rows.items()):
        matched_rows = [row for row in file_rows if row.get("matched_reference")]
        category_pairs = [
            (str(row.get("gt_category", "")), str(row.get("pred_category", "")))
            for row in matched_rows
        ]
        per_feature_correct: dict[str, list[int]] = {feature: [] for feature in FEATURE_COLUMNS}
        for row in matched_rows:
            for feature in FEATURE_COLUMNS:
                per_feature_correct[feature].append(int(row.get(f"{feature}_correct", 0)))

        class_metrics = classification_metrics(category_pairs, labels)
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
                "task": (
                    "t6b"
                    if "t6b" in str(file_rows[0].get("output_file", "")).lower()
                    else "t6a"
                ),
                "total_rows": len(file_rows),
                "matched_reference_rows": len(matched_rows),
                "unmatched_reference_rows": len(file_rows) - len(matched_rows),
                "invalid_category_rows": sum(
                    1
                    for row in file_rows
                    if row.get("pred_category") not in labels
                ),
                "invalid_feature_values": sum(
                    1
                    for row in matched_rows
                    for feature in FEATURE_COLUMNS
                    if not row.get(f"pred_{feature}")
                ),
                "category_accuracy": class_metrics["accuracy"],
                "category_macro_f1": class_metrics["macro_f1"],
                "category_evaluable_samples": class_metrics["evaluable_samples"],
                "category_confusion_matrix_json": json.dumps(
                    class_metrics["confusion_matrix"],
                    sort_keys=True,
                ),
                "mean_feature_accuracy_excluding_diagonal": mean(
                    row["feature_accuracy"]
                    for row in file_rows
                    if row.get("matched_reference") and row.get("feature_accuracy") != ""
                ),
                "exact_feature_match_rate_excluding_diagonal": mean(
                    row["exact_feature_match"]
                    for row in file_rows
                    if row.get("matched_reference")
                ),
                "exact_all_correct_rate_excluding_diagonal": mean(
                    row["exact_all_correct"]
                    for row in file_rows
                    if row.get("matched_reference")
                ),
                "per_feature_accuracy_json": json.dumps(
                    {
                        feature: mean(values)
                        for feature, values in sorted(per_feature_correct.items())
                        if feature in FEATURE_COLUMNS_FOR_SCORING
                    },
                    sort_keys=True,
                ),
                "diagonal_connected_blocks_accuracy": mean(
                    per_feature_correct["diagonal_connected_blocks"]
                ),
            }
        )
    return summaries


def evaluate_task6(
    repo_root: Path,
    results_dir: Path,
    ground_truth_dir: Path | None = None,
) -> dict[str, Any]:
    ref_index = build_task6_reference(repo_root, ground_truth_dir=ground_truth_dir)
    per_sample: list[dict[str, Any]] = []
    grouped_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    labels = tuple(CATEGORY_TRUE_FEATURES.keys())

    for path in sorted((repo_root / "task6/output").glob("*.csv")):
        rows = read_csv(path)

        for row_index, row in enumerate(rows, start=1):
            ref = lookup_reference(row, ref_index)
            pred_category = normalize_category(row.get("category", ""))
            detail: dict[str, Any] = {
                "output_file": path.name,
                "row_index": row_index,
                "sample_id": row.get("sample_id", ""),
                "design_id": norm_design_id(row.get("design_id", "")),
                "pred_category": pred_category,
                "raw_output": row.get("raw_output", ""),
                "matched_reference": int(ref is not None),
            }

            if ref is None:
                detail.update(
                    {
                        "gt_category": "",
                        "category_correct": 0,
                        "feature_accuracy": "",
                        "exact_feature_match": 0,
                        "exact_all_correct": 0,
                    }
                )
                for feature in FEATURE_COLUMNS:
                    detail[f"pred_{feature}"] = normalize_bool(row.get(feature, ""))
                    detail[f"gt_{feature}"] = ""
                    detail[f"{feature}_correct"] = 0
                per_sample.append(detail)
                grouped_rows[output_summary_key(path.name)].append(detail)
                continue

            gt_category = normalize_category(ref.get("category", ""))
            category_correct = int(gt_category == pred_category)
            detail["gt_category"] = gt_category
            detail["category_correct"] = category_correct

            scoring_correct: list[int] = []
            for feature in FEATURE_COLUMNS:
                pred_value = normalize_bool(row.get(feature, ""))
                gt_value = normalize_bool(ref.get(feature, ""))
                correct = int(pred_value == gt_value and bool(gt_value))
                detail[f"pred_{feature}"] = pred_value
                detail[f"gt_{feature}"] = gt_value
                detail[f"{feature}_correct"] = correct
                if feature in FEATURE_COLUMNS_FOR_SCORING:
                    scoring_correct.append(correct)

            feature_accuracy = sum(scoring_correct) / len(scoring_correct) if scoring_correct else None
            exact_feature_match = int(bool(scoring_correct) and all(scoring_correct))
            detail["feature_accuracy"] = feature_accuracy
            detail["exact_feature_match"] = exact_feature_match
            detail["exact_all_correct"] = int(category_correct and exact_feature_match)
            per_sample.append(detail)
            grouped_rows[output_summary_key(path.name)].append(detail)

    summaries = _build_task6_summary_rows(grouped_rows)
    subset_design_ids = official_sft_test_design_ids(repo_root)
    subset_rows = [
        row for row in per_sample if str(row.get("design_id", "")) in subset_design_ids
    ]
    subset_grouped_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in subset_rows:
        subset_grouped_rows[output_summary_key(str(row.get("output_file", "")))].append(row)
    subset_summary = _build_task6_summary_rows(
        subset_grouped_rows,
        subset_name=OFFICIAL_SFT_TEST_SUBSET,
    )

    write_csv(
        results_dir / "task6_metrics.csv",
        drop_columns(per_sample, REFERENCE_MATCH_COLUMNS_TO_DROP),
    )
    write_csv(
        results_dir / "task6_summary.csv",
        drop_columns(summaries, REFERENCE_MATCH_COLUMNS_TO_DROP),
    )
    write_csv(
        results_dir / "task6_1000_design_summary.csv",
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
