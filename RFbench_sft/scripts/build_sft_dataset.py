#!/usr/bin/env python3
"""Build a clean RFbench SFT workspace from the existing task folders.

The split is by design_id, shared across all included tasks:
- 9000 train designs total, 1800 from each category
- 1000 held-out test designs total, 200 from each category

The source ``dataset`` and ``missing_dataset`` folders are treated as one pool.
No source files are modified.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


CATEGORIES = [
    "edge_connected_random",
    "microstrip_primitives",
    "rot180",
    "symmetric_lr",
    "symmetric_tb",
]

TASK_FILES = {
    "task1": ["task1.csv", "t1b.csv"],
    "task2": ["task2a.csv", "task2b.csv"],
    "task3": ["task3_1.csv", "task3_2.csv", "task3_ground_truth.csv"],
    "task6": ["task6_1.csv", "task6_2.csv", "task6_ground_truth.csv"],
    "task7": ["task7.csv", "task7_ground_truth.csv"],
}

IMAGE_TASKS = {"task2", "task3", "task6"}
DEFAULT_TASK3_FREQUENCY_CHUNK_SIZE = 25

INFERENCE_SCRIPTS = {
    "task1": "task1/code/prompt_t1a.py",
    "t1b": "task1/code/prompt_t1b.py",
    "task2a": "task2/code/prompt_t2a.py",
    "task2b": "task2/code/prompt_t2b.py",
    "task3_1": "task3/code/prompt_t3a.py",
    "task3_2": "task3/code/prompt_t3b.py",
    "task6_1": "task6/code/prompt_t6a.py",
    "task6_2": "task6/code/prompt_t6b.py",
    "task7": "task7/code/prompt_t7.py",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Original RFbench root containing task1/task2/... folders.",
    )
    parser.add_argument(
        "--sft-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Target RFbench_sft workspace root.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-per-category", type=int, default=1800)
    parser.add_argument("--test-per-category", type=int, default=200)
    parser.add_argument("--task3-frequency-chunk-size", type=int, default=25)
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["task1", "task2", "task3", "task6", "task7"],
        choices=sorted(TASK_FILES),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite generated RFbench_sft raw_data/data_converted/config files.",
    )
    return parser.parse_args()


def ensure_clean_outputs(sft_root: Path, overwrite: bool) -> None:
    generated = [
        sft_root / "raw_data",
        sft_root / "data_converted",
        sft_root / "configs",
        sft_root / "outputs",
    ]
    if overwrite:
        for path in generated:
            if path.exists():
                shutil.rmtree(path)
    for path in generated:
        path.mkdir(parents=True, exist_ok=True)
    (sft_root / "outputs" / "qwen_vl_lora_exp1").mkdir(parents=True, exist_ok=True)


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [dict(row) for row in reader]
        return rows, list(reader.fieldnames or [])


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def parse_json_field(value: str, *, row_id: str, field: str) -> Any:
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{row_id}: invalid JSON in {field}: {exc}") from exc


def boolish(value: str) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_inference_modules(source_root: Path) -> dict[str, Any]:
    modules: dict[str, Any] = {}
    for name, relative_path in INFERENCE_SCRIPTS.items():
        modules[name] = load_module(
            f"rfbench_prompt_{name}",
            source_root / relative_path,
        )
    return modules


def load_combined_task(
    source_root: Path, task: str, filename: str
) -> tuple[list[dict[str, str]], list[str]]:
    combined: list[dict[str, str]] = []
    fieldnames: list[str] | None = None
    for subset in ("dataset", "missing_dataset"):
        path = source_root / task / subset / filename
        if not path.exists():
            raise FileNotFoundError(path)
        rows, fields = read_csv(path)
        if fieldnames is None:
            fieldnames = fields
        elif fields != fieldnames:
            raise ValueError(f"CSV schema mismatch for {task}/{filename}: {path}")
        for row in rows:
            row["_source_subset"] = subset
            row["_source_csv"] = str(path)
        combined.extend(rows)
    return combined, list(fieldnames or [])


def load_all_csvs(
    source_root: Path, tasks: list[str]
) -> tuple[dict[tuple[str, str], list[dict[str, str]]], dict[tuple[str, str], list[str]]]:
    rows_by_file: dict[tuple[str, str], list[dict[str, str]]] = {}
    fields_by_file: dict[tuple[str, str], list[str]] = {}
    for task in tasks:
        for filename in TASK_FILES[task]:
            rows, fields = load_combined_task(source_root, task, filename)
            rows_by_file[(task, filename)] = rows
            fields_by_file[(task, filename)] = fields
    return rows_by_file, fields_by_file


def build_design_metadata(rows_by_file: dict[tuple[str, str], list[dict[str, str]]]) -> dict[str, dict[str, str]]:
    metadata: dict[str, dict[str, str]] = {}
    category_conflicts: list[tuple[str, str, str]] = []
    for rows in rows_by_file.values():
        for row in rows:
            design_id = row.get("design_id", "")
            category = row.get("category", "")
            if not design_id or not category:
                continue
            existing = metadata.get(design_id)
            if existing and existing["category"] != category:
                category_conflicts.append((design_id, existing["category"], category))
            metadata[design_id] = {"design_id": design_id, "category": category}
    if category_conflicts:
        raise ValueError(f"Category conflicts found: {category_conflicts[:5]}")
    return metadata


def create_split(
    metadata: dict[str, dict[str, str]],
    seed: int,
    train_per_category: int,
    test_per_category: int,
) -> dict[str, dict[str, list[str]]]:
    by_category: dict[str, list[str]] = defaultdict(list)
    for design_id, item in metadata.items():
        by_category[item["category"]].append(design_id)

    rng = random.Random(seed)
    split: dict[str, dict[str, list[str]]] = {}
    for category in CATEGORIES:
        ids = sorted(by_category[category])
        required = train_per_category + test_per_category
        if len(ids) < required:
            raise ValueError(
                f"{category} has {len(ids)} designs, but {required} are required"
            )
        rng.shuffle(ids)
        test_ids = sorted(ids[:test_per_category])
        train_ids = sorted(ids[test_per_category : test_per_category + train_per_category])
        split[category] = {"train": train_ids, "test": test_ids}
    return split


def split_sets(split: dict[str, dict[str, list[str]]]) -> tuple[set[str], set[str]]:
    train_ids: set[str] = set()
    test_ids: set[str] = set()
    for item in split.values():
        train_ids.update(item["train"])
        test_ids.update(item["test"])
    overlap = train_ids & test_ids
    if overlap:
        raise ValueError(f"Split overlap: {sorted(overlap)[:5]}")
    return train_ids, test_ids


def copy_image_if_needed(
    source_root: Path, sft_root: Path, task: str, row: dict[str, str], copied: set[tuple[str, str]]
) -> None:
    image_name = row.get("image_filename") or Path(row.get("input", "")).name
    if not image_name:
        return
    subset = row["_source_subset"]
    source = source_root / task / subset / "images" / image_name
    if not source.exists():
        raise FileNotFoundError(f"Missing image for {task}: {source}")
    target = sft_root / "raw_data" / task / "images" / image_name
    key = (task, image_name)
    if key in copied and target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    copied.add(key)


def normalized_raw_row(row: dict[str, str]) -> dict[str, str]:
    clean = {k: v for k, v in row.items() if not k.startswith("_source_")}
    if "input" in clean and clean["input"]:
        clean["input"] = f"images/{Path(clean['input']).name}"
    return clean


def write_filtered_raw_data(
    source_root: Path,
    sft_root: Path,
    rows_by_file: dict[tuple[str, str], list[dict[str, str]]],
    fields_by_file: dict[tuple[str, str], list[str]],
    train_ids: set[str],
    test_ids: set[str],
) -> dict[str, Any]:
    manifest: dict[str, Any] = {"files": [], "images": {}}
    copied_images: set[tuple[str, str]] = set()
    all_selected = train_ids | test_ids

    for (task, filename), rows in rows_by_file.items():
        fieldnames = fields_by_file[(task, filename)]
        selected = [row for row in rows if row.get("design_id") in all_selected]
        train_rows = [row for row in selected if row.get("design_id") in train_ids]
        test_rows = [row for row in selected if row.get("design_id") in test_ids]

        if task in IMAGE_TASKS:
            for row in selected:
                if row.get("input") or row.get("image_filename"):
                    copy_image_if_needed(source_root, sft_root, task, row, copied_images)

        for split_name, split_rows in (
            ("combined", selected),
            ("train", train_rows),
            ("test", test_rows),
        ):
            clean_rows = [normalized_raw_row(row) for row in split_rows]
            output = (
                sft_root
                / "raw_data"
                / task
                / "dataset"
                / f"{Path(filename).stem}_{split_name}.csv"
            )
            write_csv(output, clean_rows, fieldnames)
            manifest["files"].append(
                {
                    "task": task,
                    "source_filename": filename,
                    "split": split_name,
                    "path": str(output.relative_to(sft_root)),
                    "row_count": len(clean_rows),
                    "fieldnames": fieldnames,
                }
            )

    for task in sorted(IMAGE_TASKS & set(TASK_FILES)):
        image_dir = sft_root / "raw_data" / task / "images"
        manifest["images"][task] = {
            "path": str(image_dir.relative_to(sft_root)),
            "count": len(list(image_dir.glob("*.png"))) if image_dir.exists() else 0,
        }
    return manifest


def by_design(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    indexed: dict[str, dict[str, str]] = {}
    for row in rows:
        design_id = row.get("design_id", "")
        if design_id in indexed:
            raise ValueError(f"Duplicate design_id in single file: {design_id}")
        indexed[design_id] = row
    return indexed


def assistant_json(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def make_example(
    *,
    example_id: str,
    task: str,
    design_id: str,
    category: str,
    split: str,
    system_text: str,
    user_text: str,
    assistant_text: str,
    image_path: str | None = None,
) -> dict[str, Any]:
    user_content: str | list[dict[str, str]]
    if image_path:
        user_content = [
            {"type": "text", "text": user_text},
            {"type": "image", "image": image_path},
        ]
    else:
        user_content = user_text

    return {
        "id": example_id,
        "task": task,
        "design_id": design_id,
        "category": category,
        "split": split,
        "image": image_path,
        "messages": [
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_text},
        ],
    }


def convert_task1(
    prompts: dict[str, Any],
    rows_by_file: dict[tuple[str, str], list[dict[str, str]]],
    split_name: str,
    split_ids: set[str],
) -> list[dict[str, Any]]:
    task1 = [row for row in rows_by_file[("task1", "task1.csv")] if row["design_id"] in split_ids]
    t1b = [row for row in rows_by_file[("task1", "t1b.csv")] if row["design_id"] in split_ids]
    primitives = by_design(rows_by_file[("task2", "task2a.csv")])
    examples: list[dict[str, Any]] = []

    for row in task1:
        design_id = row["design_id"]
        target = primitives[design_id]["primitives"].strip()
        user_text = prompts["task1"].build_prompt(row["spec"])
        examples.append(
            make_example(
                example_id=f"task1::{design_id}",
                task="task1",
                design_id=design_id,
                category=row["category"],
                split=split_name,
                system_text=prompts["task1"].SYSTEM_PROMPT,
                user_text=user_text,
                assistant_text=target,
            )
        )

    for row in t1b:
        design_id = row["design_id"]
        target = primitives[design_id]["primitives"].strip()
        category_requirement = prompts["t1b"].CATEGORY_REQUIREMENTS[row["category"]]
        user_text = prompts["t1b"].build_prompt(
            row["spec"],
            row["category"],
            category_requirement,
        )
        examples.append(
            make_example(
                example_id=f"t1b::{design_id}",
                task="t1b",
                design_id=design_id,
                category=row["category"],
                split=split_name,
                system_text=prompts["t1b"].SYSTEM_PROMPT,
                user_text=user_text,
                assistant_text=target,
            )
        )
    return examples


def workspace_path(sft_root: Path, path: Path) -> str:
    return str(path.relative_to(sft_root))


def convert_task2(
    prompts: dict[str, Any],
    sft_root: Path,
    rows_by_file: dict[tuple[str, str], list[dict[str, str]]],
    split_name: str,
    split_ids: set[str],
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for row in rows_by_file[("task2", "task2a.csv")]:
        if row["design_id"] not in split_ids:
            continue
        user_text = prompts["task2a"].build_prompt(row["primitives"], 16, 16)
        examples.append(
            make_example(
                example_id=f"task2a::{row['design_id']}",
                task="task2a",
                design_id=row["design_id"],
                category=row["category"],
                split=split_name,
                system_text=prompts["task2a"].SYSTEM_PROMPT,
                user_text=user_text,
                assistant_text=row["target_token"].strip(),
            )
        )

    for row in rows_by_file[("task2", "task2b.csv")]:
        if row["design_id"] not in split_ids:
            continue
        image_path = sft_root / "raw_data" / "task2" / "images" / Path(row["input"]).name
        user_text = prompts["task2b"].build_image_prompt(16, 16)
        examples.append(
            make_example(
                example_id=f"task2b::{row['design_id']}",
                task="task2b",
                design_id=row["design_id"],
                category=row["category"],
                split=split_name,
                system_text=prompts["task2b"].SYSTEM_PROMPT,
                user_text=user_text,
                assistant_text=row["target_token"].strip(),
                image_path=workspace_path(sft_root, image_path),
            )
        )
    return examples


def frequency_chunk_items(
    frequency_ghz: str, chunk_size: int
) -> list[tuple[int, int, str]]:
    frequencies = json.loads(frequency_ghz)
    chunks: list[tuple[int, int, str]] = []
    index = 0
    while index < len(frequencies):
        next_index = index + chunk_size
        if 0 < len(frequencies) - next_index < chunk_size:
            next_index = len(frequencies)
        chunk = frequencies[index:next_index]
        chunks.append(
            (
                index,
                next_index,
                json.dumps(chunk, ensure_ascii=True, separators=(",", ":")),
            )
        )
        index = next_index
    return chunks


def task3_real_imag_chunk_target(
    row: dict[str, str], start: int, stop: int
) -> dict[str, Any]:
    real_imag = parse_json_field(
        row["gt_sreal_simg"],
        row_id=f"task3::{row['design_id']}",
        field="gt_sreal_simg",
    )
    frequencies = real_imag["frequency_ghz"][start:stop]
    target: dict[str, Any] = {"frequency_ghz": frequencies, "s_imag": {}, "s_real": {}}
    for group_name in ("s_imag", "s_real"):
        for s_name in ("S11", "S12", "S21", "S22"):
            target[group_name][s_name] = [
                round(float(value), 2)
                for value in real_imag[group_name][s_name][start:stop]
            ]
    return target


def convert_task3(
    prompts: dict[str, Any],
    sft_root: Path,
    rows_by_file: dict[tuple[str, str], list[dict[str, str]]],
    split_name: str,
    split_ids: set[str],
    frequency_chunk_size: int,
) -> list[dict[str, Any]]:
    ground_truth = by_design(rows_by_file[("task3", "task3_ground_truth.csv")])
    response_type_by_design = {
        row["design_id"]: row["response_type"]
        for row in rows_by_file[("task7", "task7_ground_truth.csv")]
    }
    examples: list[dict[str, Any]] = []

    for row in rows_by_file[("task3", "task3_1.csv")]:
        if row["design_id"] not in split_ids:
            continue
        response_type = response_type_by_design[row["design_id"]]
        examples.append(
            make_example(
                example_id=f"task3_1_response_type::{row['design_id']}",
                task="task3_1_response_type",
                design_id=row["design_id"],
                category=row["category"],
                split=split_name,
                system_text=prompts["task3_1"].SYSTEM_PROMPT,
                user_text=prompts["task3_1"].build_response_type_prompt(
                    row["frequency_ghz"],
                    row["primitives"],
                ),
                assistant_text=assistant_json({"response_type": response_type}),
            )
        )
        gt_row = ground_truth[row["design_id"]]
        for chunk_index, (start, stop, chunk_json) in enumerate(
            frequency_chunk_items(row["frequency_ghz"], frequency_chunk_size)
        ):
            examples.append(
                make_example(
                    example_id=f"task3_1_sreal_simg::{row['design_id']}::{chunk_index:02d}",
                    task="task3_1_sreal_simg",
                    design_id=row["design_id"],
                    category=row["category"],
                    split=split_name,
                    system_text=prompts["task3_1"].SYSTEM_PROMPT,
                    user_text=prompts["task3_1"].build_real_imag_prompt(
                        row["frequency_ghz"],
                        chunk_json,
                        row["primitives"],
                        response_type,
                    ),
                    assistant_text=assistant_json(
                        task3_real_imag_chunk_target(gt_row, start, stop)
                    ),
                )
            )

    for row in rows_by_file[("task3", "task3_2.csv")]:
        if row["design_id"] not in split_ids:
            continue
        response_type = response_type_by_design[row["design_id"]]
        image_path = sft_root / "raw_data" / "task3" / "images" / Path(row["input"]).name
        examples.append(
            make_example(
                example_id=f"task3_2_response_type::{row['design_id']}",
                task="task3_2_response_type",
                design_id=row["design_id"],
                category=row["category"],
                split=split_name,
                system_text=prompts["task3_2"].SYSTEM_PROMPT,
                user_text=prompts["task3_2"].build_response_type_prompt(row["frequency_ghz"]),
                assistant_text=assistant_json({"response_type": response_type}),
                image_path=workspace_path(sft_root, image_path),
            )
        )
        gt_row = ground_truth[row["design_id"]]
        for chunk_index, (start, stop, chunk_json) in enumerate(
            frequency_chunk_items(row["frequency_ghz"], frequency_chunk_size)
        ):
            examples.append(
                make_example(
                    example_id=f"task3_2_sreal_simg::{row['design_id']}::{chunk_index:02d}",
                    task="task3_2_sreal_simg",
                    design_id=row["design_id"],
                    category=row["category"],
                    split=split_name,
                    system_text=prompts["task3_2"].SYSTEM_PROMPT,
                    user_text=prompts["task3_2"].build_real_imag_prompt(
                        row["frequency_ghz"],
                        chunk_json,
                        response_type,
                    ),
                    assistant_text=assistant_json(
                        task3_real_imag_chunk_target(gt_row, start, stop)
                    ),
                    image_path=workspace_path(sft_root, image_path),
                )
            )
    return examples


def task6_target(row: dict[str, str]) -> dict[str, Any]:
    feature_names = [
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
    ]
    target: dict[str, Any] = {"category": row["category"], "detected_features": {}}
    for name in feature_names:
        target["detected_features"][name] = boolish(row[name])
    return target


def convert_task6(
    prompts: dict[str, Any],
    sft_root: Path,
    rows_by_file: dict[tuple[str, str], list[dict[str, str]]],
    split_name: str,
    split_ids: set[str],
) -> list[dict[str, Any]]:
    ground_truth = by_design(rows_by_file[("task6", "task6_ground_truth.csv")])
    examples: list[dict[str, Any]] = []

    for row in rows_by_file[("task6", "task6_1.csv")]:
        if row["design_id"] not in split_ids:
            continue
        target = task6_target(ground_truth[row["design_id"]])
        examples.append(
            make_example(
                example_id=f"task6_1::{row['design_id']}",
                task="task6_1",
                design_id=row["design_id"],
                category=target["category"],
                split=split_name,
                system_text=prompts["task6_1"].SYSTEM_PROMPT,
                user_text=prompts["task6_1"].build_prompt(row["primitives"]),
                assistant_text=assistant_json(target),
            )
        )

    for row in rows_by_file[("task6", "task6_2.csv")]:
        if row["design_id"] not in split_ids:
            continue
        target = task6_target(ground_truth[row["design_id"]])
        image_path = sft_root / "raw_data" / "task6" / "images" / Path(row["input"]).name
        examples.append(
            make_example(
                example_id=f"task6_2::{row['design_id']}",
                task="task6_2",
                design_id=row["design_id"],
                category=target["category"],
                split=split_name,
                system_text=prompts["task6_2"].SYSTEM_PROMPT,
                user_text=prompts["task6_2"].build_image_prompt(),
                assistant_text=assistant_json(target),
                image_path=workspace_path(sft_root, image_path),
            )
        )
    return examples


def convert_task7(
    prompts: dict[str, Any],
    rows_by_file: dict[tuple[str, str], list[dict[str, str]]],
    split_name: str,
    split_ids: set[str],
) -> list[dict[str, Any]]:
    ground_truth = by_design(rows_by_file[("task7", "task7_ground_truth.csv")])
    examples: list[dict[str, Any]] = []
    for row in rows_by_file[("task7", "task7.csv")]:
        if row["design_id"] not in split_ids:
            continue
        target = ground_truth[row["design_id"]]
        examples.append(
            make_example(
                example_id=f"task7::{row['design_id']}",
                task="task7",
                design_id=row["design_id"],
                category=row["category"],
                split=split_name,
                system_text=prompts["task7"].SYSTEM_PROMPT,
                user_text=prompts["task7"].build_prompt(row["sparameters"]),
                assistant_text=assistant_json({"response_type": target["response_type"].strip()}),
            )
        )
    return examples


def convert_examples(
    prompts: dict[str, Any],
    sft_root: Path,
    tasks: list[str],
    rows_by_file: dict[tuple[str, str], list[dict[str, str]]],
    train_ids: set[str],
    test_ids: set[str],
    task3_frequency_chunk_size: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    converters = {
        "task1": lambda split, ids: convert_task1(prompts, rows_by_file, split, ids),
        "task2": lambda split, ids: convert_task2(prompts, sft_root, rows_by_file, split, ids),
        "task3": lambda split, ids: convert_task3(
            prompts,
            sft_root,
            rows_by_file,
            split,
            ids,
            task3_frequency_chunk_size,
        ),
        "task6": lambda split, ids: convert_task6(prompts, sft_root, rows_by_file, split, ids),
        "task7": lambda split, ids: convert_task7(prompts, rows_by_file, split, ids),
    }
    train: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []
    eval_by_task: dict[str, list[dict[str, Any]]] = {}
    for task in tasks:
        train_part = converters[task]("train", train_ids)
        test_part = converters[task]("test", test_ids)
        train.extend(train_part)
        test.extend(test_part)
        eval_by_task[task] = test_part
    return train, test, eval_by_task


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(compact_json(row) + "\n")


def count_examples(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_task = Counter(row["task"] for row in rows)
    by_category = Counter(row["category"] for row in rows)
    designs_by_category: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        designs_by_category[row["category"]].add(row["design_id"])
    return {
        "examples": len(rows),
        "examples_by_task": dict(sorted(by_task.items())),
        "examples_by_category": dict(sorted(by_category.items())),
        "designs_by_category": {
            category: len(designs_by_category[category]) for category in CATEGORIES
        },
    }


def write_config(
    sft_root: Path,
    *,
    seed: int,
    train_per_category: int,
    test_per_category: int,
    task3_frequency_chunk_size: int,
) -> None:
    config = {
        "model_name_or_path": "Qwen/Qwen2.5-VL-7B-Instruct",
        "train_file": "data_converted/train.jsonl",
        "test_file": "data_converted/test.jsonl",
        "output_dir": "outputs/qwen_vl_lora_exp1",
        "training": {
            "num_train_epochs": 1,
            "per_device_train_batch_size": 1,
            "per_device_eval_batch_size": 1,
            "gradient_accumulation_steps": 16,
            "learning_rate": 0.0002,
            "weight_decay": 0.0,
            "warmup_ratio": 0.03,
            "lr_scheduler_type": "cosine",
            "logging_steps": 10,
            "save_steps": 500,
            "eval_steps": 500,
            "save_total_limit": 3,
            "max_seq_length": 32768,
            "bf16": True,
            "fp16": False,
            "gradient_checkpointing": True,
            "skip_bad_samples": True,
            "skip_overlength_samples": True,
        },
        "lora": {
            "use_qlora": True,
            "load_in_4bit": True,
            "lora_r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "target_modules": [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        },
        "split": {
            "unit": "design_id",
            "seed": seed,
            "train_per_category": train_per_category,
            "test_per_category": test_per_category,
        },
        "prompt_alignment": {
            "uses_inference_prompt_builders": True,
            "task3_frequency_chunk_size": task3_frequency_chunk_size,
            "task3_flow": "response_type call plus chunked s_real/s_imag calls",
        },
        "notes": "Task dataset + missing_dataset are combined before splitting.",
    }
    with (sft_root / "configs" / "exp1_sft_config.json").open("w") as handle:
        json.dump(config, handle, indent=2)


def main() -> None:
    args = parse_args()
    source_root = args.source_root.resolve()
    sft_root = args.sft_root.resolve()
    ensure_clean_outputs(sft_root, args.overwrite)

    prompts = load_inference_modules(source_root)
    rows_by_file, fields_by_file = load_all_csvs(source_root, args.tasks)
    metadata = build_design_metadata(rows_by_file)
    split = create_split(
        metadata,
        seed=args.seed,
        train_per_category=args.train_per_category,
        test_per_category=args.test_per_category,
    )
    train_ids, test_ids = split_sets(split)

    manifest = write_filtered_raw_data(
        source_root, sft_root, rows_by_file, fields_by_file, train_ids, test_ids
    )
    train, test, eval_by_task = convert_examples(
        prompts,
        sft_root,
        args.tasks,
        rows_by_file,
        train_ids,
        test_ids,
        args.task3_frequency_chunk_size,
    )

    data_dir = sft_root / "data_converted"
    write_jsonl(data_dir / "train.jsonl", train)
    write_jsonl(data_dir / "test.jsonl", test)
    for task, rows in eval_by_task.items():
        write_jsonl(data_dir / f"eval_{task}.jsonl", rows)
    (data_dir / "bad_rows.jsonl").write_text("")

    summary = {
        "source_root": str(source_root),
        "sft_root": str(sft_root),
        "seed": args.seed,
        "designs_total": len(metadata),
        "train_designs": len(train_ids),
        "test_designs": len(test_ids),
        "source_designs_by_category": dict(
            sorted(Counter(item["category"] for item in metadata.values()).items())
        ),
        "train_designs_by_category": {
            category: len(split[category]["train"]) for category in CATEGORIES
        },
        "test_designs_by_category": {
            category: len(split[category]["test"]) for category in CATEGORIES
        },
        "train_examples": count_examples(train),
        "test_examples": count_examples(test),
        "eval_examples_by_task_group": {
            task: count_examples(rows) for task, rows in sorted(eval_by_task.items())
        },
        "task3_frequency_chunk_size": args.task3_frequency_chunk_size,
        "prompt_alignment": {
            "uses_inference_prompt_builders": True,
            "task3_flow": "response_type call plus chunked s_real/s_imag calls",
        },
    }

    configs = sft_root / "configs"
    with (configs / "split_design_ids.json").open("w") as handle:
        json.dump(split, handle, indent=2, sort_keys=True)
    with (configs / "task_file_manifest.json").open("w") as handle:
        json.dump(manifest, handle, indent=2)
    with (data_dir / "split_summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    write_config(
        sft_root,
        seed=args.seed,
        train_per_category=args.train_per_category,
        test_per_category=args.test_per_category,
        task3_frequency_chunk_size=args.task3_frequency_chunk_size,
    )

    print("RFbench SFT workspace built")
    print(f"source_root: {source_root}")
    print(f"sft_root: {sft_root}")
    print(f"train designs: {len(train_ids)}")
    print(f"test designs: {len(test_ids)}")
    print(f"train examples: {len(train)}")
    print(f"test examples: {len(test)}")


if __name__ == "__main__":
    main()
