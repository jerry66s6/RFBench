from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from .common import (
    norm_design_id,
    normalize_response_type,
    read_csv,
    write_csv,
    write_json,
)


RowTransform = Callable[[dict[str, str], int], dict[str, Any]]


GROUND_TRUTH_SPECS: dict[str, tuple[str, tuple[str, ...]]] = {
    "task1": (
        "task1_ground_truth.csv",
        (
            "task1/dataset/task1.csv",
            "task1/missing_dataset/task1.csv",
        ),
    ),
    "task2a": (
        "task2a_ground_truth.csv",
        (
            "task2/dataset/task2a.csv",
            "task2/missing_dataset/task2a.csv",
        ),
    ),
    "task2b": (
        "task2b_ground_truth.csv",
        (
            "task2/dataset/task2b.csv",
            "task2/missing_dataset/task2b.csv",
        ),
    ),
    "task3": (
        "task3_ground_truth.csv",
        (
            "task3/dataset/task3_ground_truth.csv",
            "task3/missing_dataset/task3_ground_truth.csv",
        ),
    ),
    "task4": (
        "task4_ground_truth.csv",
        ("task4/dataset/task4.csv",),
    ),
    "task5": (
        "task5_ground_truth.csv",
        (
            "task5/dataset/task5.csv",
            "task5/dataset/task5_test.csv",
        ),
    ),
    "task6": (
        "task6_ground_truth.csv",
        (
            "task6/dataset/task6_ground_truth.csv",
            "task6/missing_dataset/task6_ground_truth.csv",
        ),
    ),
    "task7": (
        "task7_ground_truth.csv",
        (
            "task7/dataset/task7_ground_truth.csv",
            "task7/missing_dataset/task7_ground_truth.csv",
        ),
    ),
}


def _task5_transform(row: dict[str, str], merged_index: int) -> dict[str, Any]:
    transformed: dict[str, Any] = dict(row)
    current_design_id = norm_design_id(
        row.get("current_design_id") or row.get("design_id") or ""
    )
    if current_design_id:
        transformed["design_id"] = current_design_id
    transformed["sample_id"] = row.get("sample_id") or f"task5_{merged_index:06d}"
    return transformed


def _build_response_type_by_design(repo_root: Path) -> dict[str, str]:
    response_by_design: dict[str, str] = {}
    for source_rel in (
        "task1/dataset/task1.csv",
        "task1/missing_dataset/task1.csv",
        "task1/dataset/t1b.csv",
        "task1/missing_dataset/t1b.csv",
    ):
        for row in read_csv(repo_root / source_rel):
            design_id = norm_design_id(row.get("design_id") or "")
            response_type = normalize_response_type(row.get("response_type") or "")
            if design_id and response_type:
                response_by_design.setdefault(design_id, response_type)
    return response_by_design


def _task3_transform_factory(response_by_design: dict[str, str]) -> RowTransform:
    def transform(row: dict[str, str], _merged_index: int) -> dict[str, Any]:
        transformed: dict[str, Any] = dict(row)
        design_id = norm_design_id(row.get("design_id") or "")
        response_type = normalize_response_type(row.get("response_type") or "")
        if not response_type and design_id:
            response_type = response_by_design.get(design_id, "")
        transformed["response_type"] = response_type
        return transformed

    return transform


def _identity_transform(row: dict[str, str], _merged_index: int) -> dict[str, Any]:
    return dict(row)


def _merge_sources(
    repo_root: Path,
    source_rels: tuple[str, ...],
    transform: RowTransform,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}
    for source_rel in source_rels:
        source_rows = read_csv(repo_root / source_rel)
        source_counts[source_rel] = len(source_rows)
        for row in source_rows:
            transformed = transform(row, len(rows) + 1)
            transformed["source_file"] = source_rel
            rows.append(transformed)
    return rows, source_counts


def build_ground_truth_files(repo_root: Path, ground_truth_dir: Path) -> dict[str, Any]:
    ground_truth_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "ground_truth_dir": str(ground_truth_dir),
        "tasks": {},
        "notes": [
            "Rows are merged from the checked-in dataset and missing_dataset CSVs used by the evaluators.",
            "T1a and T1b share task1_ground_truth.csv because their target specifications, design identifiers, categories, and response labels are identical; only the prompts differ.",
            "Task 3 response_type is filled from the Task 1 design-id response labels because the source Task 3 ground-truth CSVs leave that field blank.",
            "Task 4 ground truth records the common matched 250-design panel and its Task 1 design specs; dense target curves are joined by design_id from Task 3 ground truth during evaluation.",
            "Task 5 receives synthetic sample_id values because the source task5 CSVs do not carry sample ids.",
            "Task 5 ground truth is deduplicated by design_id because task5_test.csv is a subset of task5.csv.",
            "task1/dataset/t1b_remaining.csv duplicates ids already present in the scored T1b sources and is not used for scoring.",
        ],
    }

    response_by_design = _build_response_type_by_design(repo_root)
    for task_name, (filename, source_rels) in GROUND_TRUTH_SPECS.items():
        if task_name == "task3":
            transform = _task3_transform_factory(response_by_design)
        elif task_name == "task5":
            transform = _task5_transform
        else:
            transform = _identity_transform
        rows, source_counts = _merge_sources(repo_root, source_rels, transform)
        extra: dict[str, Any] = {}
        if task_name == "task5":
            merged_row_count = len(rows)
            unique_rows: list[dict[str, Any]] = []
            seen_design_ids: set[str] = set()
            for row in rows:
                design_id = norm_design_id(row.get("design_id") or "")
                if design_id and design_id in seen_design_ids:
                    continue
                if design_id:
                    seen_design_ids.add(design_id)
                unique_rows.append(row)
            rows = unique_rows
            extra["duplicate_design_rows_removed"] = merged_row_count - len(rows)
        output_path = ground_truth_dir / filename
        write_csv(output_path, rows)
        if task_name == "task3":
            extra["blank_response_type_rows"] = sum(
                1 for row in rows if not str(row.get("response_type") or "").strip()
            )
            extra["response_type_source"] = "task1 design-id response labels"
        manifest["tasks"][task_name] = {
            "path": str(output_path),
            "rows": len(rows),
            "sources": source_counts,
            **extra,
        }

    write_json(ground_truth_dir / "manifest.json", manifest)
    return manifest
