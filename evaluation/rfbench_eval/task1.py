from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path
from typing import Any

from .common import (
    IMPLEMENTED_CATEGORY_FEATURES,
    CATEGORY_TRUE_FEATURES,
    OFFICIAL_SFT_TEST_SUBSET,
    REFERENCE_MATCH_COLUMNS_TO_DROP,
    TASK1_OUTPUT_COLUMNS,
    drop_columns,
    first_present,
    index_reference,
    lookup_reference,
    mean,
    norm_design_id,
    normalize_category,
    normalize_response_type,
    official_sft_test_design_ids,
    output_group_fields,
    output_summary_key,
    read_csv,
    write_csv,
)
from .geometry import category_compliance, evaluate_geometry


TASK1_DIAGNOSTIC_COLUMNS_TO_DROP = {
    "has_two_circles",
    "left_port_circle_count",
    "right_port_circle_count",
    "has_left_port_circle",
    "has_right_port_circle",
}

TASK1_DETAIL_FIELDNAMES = [
    "output_file",
    "task",
    "row_index",
    "sample_id",
    "design_id",
    "category",
    "response_type",
    "missing_output",
    "rect_count",
    "circle_count",
    "parse_error_count",
    "exact_two_port",
    "port_on_metal_count",
    "port_on_metal_fraction",
    "all_ports_on_metal",
    "in_canvas",
    "feed_to_feed_connected",
    "overall_design_correct",
    "overlap_ratio",
    "left_right_symmetry",
    "top_bottom_symmetry",
    "rotation_180_symmetry",
    "required_constraint_count",
    "implemented_constraint_count",
    "satisfied_implemented_constraint_count",
    "category_compliance_score",
    "full_category_compliance",
    "measurable_category_compliance_score",
    "full_measurable_category_compliance",
    "implemented_constraints",
    "satisfied_constraints",
    "unmeasured_required_constraints",
]


def build_task1_reference(
    repo_root: Path,
    ground_truth_dir: Path | None = None,
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    rows = []
    if ground_truth_dir is not None:
        rows.extend(read_csv(ground_truth_dir / "task1_ground_truth.csv"))
    else:
        for rel in (
            "task1/dataset/task1.csv",
            "task1/missing_dataset/task1.csv",
            "task1/dataset/t1b.csv",
            "task1/missing_dataset/t1b.csv",
        ):
            rows.extend(read_csv(repo_root / rel))
    index = index_reference(rows)
    response_by_design: dict[str, str] = {}
    for row in rows:
        design_id = norm_design_id(row.get("design_id") or "")
        response_type = normalize_response_type(row.get("response_type") or "")
        if design_id and response_type:
            response_by_design.setdefault(design_id, response_type)
    return index, response_by_design


def _build_task1_summary_rows(
    grouped_rows: dict[tuple[str, str], list[dict[str, Any]]],
    subset_name: str = "",
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for (task_name, _group_key), file_rows in sorted(grouped_rows.items()):
        per_category_full: dict[str, list[int]] = defaultdict(list)
        per_category_score: dict[str, list[float]] = defaultdict(list)
        per_category_measurable_full: dict[str, list[int]] = defaultdict(list)
        per_category_measurable_score: dict[str, list[float]] = defaultdict(list)
        if task_name == "t1b":
            for row in file_rows:
                category = row.get("category", "")
                if category:
                    per_category_full[category].append(int(row["full_category_compliance"]))
                    score = row.get("category_compliance_score")
                    if score is not None:
                        per_category_score[category].append(float(score))
                    per_category_measurable_full[category].append(
                        int(row["full_measurable_category_compliance"])
                    )
                    measurable_score = row.get("measurable_category_compliance_score")
                    if measurable_score is not None:
                        per_category_measurable_score[category].append(float(measurable_score))

        summary: dict[str, Any] = {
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
            "task": task_name,
            "total_rows": len(file_rows),
            "matched_reference_rows": sum(int(row["matched_reference"]) for row in file_rows),
            "unmatched_reference_rows": sum(1 for row in file_rows if not row["matched_reference"]),
            "missing_output_rows": sum(int(row["missing_output"]) for row in file_rows),
            "exact_two_port_rate": mean(row["exact_two_port"] for row in file_rows),
            "all_ports_on_metal_rate": mean(
                row["all_ports_on_metal"] for row in file_rows
            ),
            "mean_port_on_metal_fraction": mean(
                row["port_on_metal_fraction"] for row in file_rows
            ),
            "in_canvas_rate": mean(row["in_canvas"] for row in file_rows),
            "feed_to_feed_connectivity_rate": mean(
                row["feed_to_feed_connected"] for row in file_rows
            ),
            "overall_design_correctness_rate": mean(
                row["overall_design_correct"] for row in file_rows
            ),
            "mean_overlap_ratio_diagnostic": mean(row["overlap_ratio"] for row in file_rows),
            "mean_parse_error_count": mean(row["parse_error_count"] for row in file_rows),
        }
        if task_name == "t1b":
            summary.update(
                {
                    "mean_category_compliance_score": mean(
                        row["category_compliance_score"]
                        for row in file_rows
                        if row.get("category_compliance_score") is not None
                    ),
                    "full_category_compliance_rate": mean(
                        row["full_category_compliance"]
                        for row in file_rows
                        if "full_category_compliance" in row
                    ),
                    "mean_measurable_category_compliance_score": mean(
                        row["measurable_category_compliance_score"]
                        for row in file_rows
                        if row.get("measurable_category_compliance_score") is not None
                    ),
                    "full_measurable_category_compliance_rate": mean(
                        row["full_measurable_category_compliance"]
                        for row in file_rows
                        if "full_measurable_category_compliance" in row
                    ),
                    "per_category_full_compliance_rate_json": json.dumps(
                        {
                            category: mean(values)
                            for category, values in sorted(per_category_full.items())
                        },
                        sort_keys=True,
                    ),
                    "per_category_mean_compliance_json": json.dumps(
                        {
                            category: mean(values)
                            for category, values in sorted(per_category_score.items())
                        },
                        sort_keys=True,
                    ),
                    "per_category_full_measurable_compliance_rate_json": json.dumps(
                        {
                            category: mean(values)
                            for category, values in sorted(per_category_measurable_full.items())
                        },
                        sort_keys=True,
                    ),
                    "per_category_mean_measurable_compliance_json": json.dumps(
                        {
                            category: mean(values)
                            for category, values in sorted(per_category_measurable_score.items())
                        },
                        sort_keys=True,
                    ),
                    "implemented_category_constraints": ";".join(
                        sorted(IMPLEMENTED_CATEGORY_FEATURES)
                    ),
                    "unmeasured_category_constraints": ";".join(
                        sorted(
                            {
                                feature
                                for features in CATEGORY_TRUE_FEATURES.values()
                                for feature in features
                                if feature not in IMPLEMENTED_CATEGORY_FEATURES
                            }
                        )
                    ),
                }
            )
        summaries.append(summary)
    return summaries


def evaluate_task1(
    repo_root: Path,
    results_dir: Path,
    port_tol: float,
    symmetry_tol: float,
    ground_truth_dir: Path | None = None,
) -> dict[str, Any]:
    ref_index, _ = build_task1_reference(repo_root, ground_truth_dir=ground_truth_dir)
    subset_design_ids = official_sft_test_design_ids(repo_root)
    grouped_paths: dict[tuple[str, str], list[Path]] = defaultdict(list)
    for path in sorted((repo_root / "task1/output").glob("*.csv")):
        lower_name = path.name.lower()
        task_name = "t1b" if "t1b" in lower_name else "t1a"
        grouped_paths[(task_name, output_summary_key(path.name))].append(path)

    summaries: list[dict[str, Any]] = []
    subset_summary: list[dict[str, Any]] = []
    per_sample_count = 0
    subset_row_count = 0
    detail_path = results_dir / "task1_design_metrics.csv"
    temp_detail_path = detail_path.with_suffix(".csv.tmp")
    results_dir.mkdir(parents=True, exist_ok=True)
    with temp_detail_path.open("w", encoding="utf-8", newline="") as detail_handle:
        detail_writer = csv.DictWriter(
            detail_handle,
            fieldnames=TASK1_DETAIL_FIELDNAMES,
            extrasaction="ignore",
        )
        detail_writer.writeheader()
        for group, paths in sorted(grouped_paths.items()):
            task_name, _group_key = group
            group_rows: list[dict[str, Any]] = []
            group_subset_rows: list[dict[str, Any]] = []
            for path in paths:
                with path.open("r", encoding="utf-8-sig", newline="") as input_handle:
                    for row_index, row in enumerate(csv.DictReader(input_handle), start=1):
                        ref = lookup_reference(row, ref_index)
                        raw_output = first_present(row, TASK1_OUTPUT_COLUMNS)
                        metrics = evaluate_geometry(
                            raw_output,
                            port_tol=port_tol,
                            symmetry_tol=symmetry_tol,
                        )
                        output_metrics = {
                            key: value
                            for key, value in metrics.items()
                            if key not in TASK1_DIAGNOSTIC_COLUMNS_TO_DROP
                        }
                        category = (
                            row.get("category")
                            or (ref.get("category") if ref else "")
                            or ""
                        )
                        detail: dict[str, Any] = {
                            "output_file": path.name,
                            "task": task_name,
                            "row_index": row_index,
                            "sample_id": row.get("sample_id", ""),
                            "design_id": norm_design_id(row.get("design_id", "")),
                            "category": normalize_category(category),
                            "response_type": row.get("response_type")
                            or (ref.get("response_type") if ref else ""),
                            "matched_reference": int(ref is not None),
                            "missing_output": int(not raw_output),
                            **output_metrics,
                        }
                        if task_name == "t1b":
                            detail.update(category_compliance(category, metrics))
                        detail_writer.writerow(detail)
                        group_rows.append(detail)
                        per_sample_count += 1
                        if detail["design_id"] in subset_design_ids:
                            group_subset_rows.append(detail)
                            subset_row_count += 1

            summaries.extend(_build_task1_summary_rows({group: group_rows}))
            subset_summary.extend(
                _build_task1_summary_rows(
                    {group: group_subset_rows},
                    subset_name=OFFICIAL_SFT_TEST_SUBSET,
                )
            )
    temp_detail_path.replace(detail_path)

    write_csv(
        results_dir / "task1_summary.csv",
        drop_columns(summaries, REFERENCE_MATCH_COLUMNS_TO_DROP),
    )
    write_csv(
        results_dir / "task1_1000_design_summary.csv",
        drop_columns(subset_summary, REFERENCE_MATCH_COLUMNS_TO_DROP),
    )
    return {
        "summary": summaries,
        "per_sample_rows": per_sample_count,
        "subset_1000_design_ids": {
            "design_ids": len(subset_design_ids),
            "per_sample_rows": subset_row_count,
            "summary": subset_summary,
        },
    }
