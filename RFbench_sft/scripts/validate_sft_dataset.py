#!/usr/bin/env python3
"""Validate the RFbench SFT JSONL files and shared design split."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


JSON_TARGET_TASKS = {
    "task3_1_response_type",
    "task3_1_sreal_simg",
    "task3_2_response_type",
    "task3_2_sreal_simg",
    "task6_1",
    "task6_2",
    "task7",
}
REQUIRED_ROLES = ["system", "user", "assistant"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sft-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="RFbench_sft workspace root.",
    )
    parser.add_argument("--max-assistant-chars", type=int, default=0)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSONL: {exc}") from exc
            row["_line_number"] = line_number
            rows.append(row)
    return rows


def assistant_text(row: dict[str, Any]) -> str:
    messages = row.get("messages", [])
    if not messages:
        return ""
    content = messages[-1].get("content", "")
    return content if isinstance(content, str) else json.dumps(content)


def validate_row(row: dict[str, Any], sft_root: Path, max_assistant_chars: int) -> list[str]:
    errors: list[str] = []
    row_id = row.get("id", f"line:{row.get('_line_number')}")
    for key in ["id", "task", "design_id", "category", "split", "messages"]:
        if key not in row:
            errors.append(f"{row_id}: missing {key}")

    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        errors.append(f"{row_id}: messages must be a 3-item list")
    else:
        roles = [message.get("role") for message in messages]
        if roles != REQUIRED_ROLES:
            errors.append(f"{row_id}: message roles are {roles}, expected {REQUIRED_ROLES}")
        for index, message in enumerate(messages):
            if "content" not in message:
                errors.append(f"{row_id}: message {index} missing content")

    answer = assistant_text(row).strip()
    if not answer:
        errors.append(f"{row_id}: assistant output is empty")
    if max_assistant_chars and len(answer) > max_assistant_chars:
        errors.append(f"{row_id}: assistant output exceeds {max_assistant_chars} chars")
    if row.get("task") in JSON_TARGET_TASKS:
        try:
            json.loads(answer)
        except json.JSONDecodeError as exc:
            errors.append(f"{row_id}: assistant target is not valid JSON: {exc}")

    image = row.get("image")
    if image:
        image_path = Path(image)
        if not image_path.is_absolute():
            image_path = sft_root / image_path
        if not image_path.exists():
            errors.append(f"{row_id}: image path does not exist: {image}")

    return errors


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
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
            category: len(designs) for category, designs in sorted(designs_by_category.items())
        },
    }


def main() -> None:
    args = parse_args()
    sft_root = args.sft_root.resolve()
    data_dir = sft_root / "data_converted"
    train_path = data_dir / "train.jsonl"
    test_path = data_dir / "test.jsonl"

    train_rows = read_jsonl(train_path)
    test_rows = read_jsonl(test_path)

    errors: list[str] = []
    for row in train_rows + test_rows:
        errors.extend(validate_row(row, sft_root, args.max_assistant_chars))

    train_designs = {row["design_id"] for row in train_rows}
    test_designs = {row["design_id"] for row in test_rows}
    overlap = train_designs & test_designs
    if overlap:
        errors.append(f"design_id overlap between train and test: {sorted(overlap)[:10]}")

    eval_files = sorted(data_dir.glob("eval_task*.jsonl"))
    eval_counts = {}
    for path in eval_files:
        rows = read_jsonl(path)
        eval_counts[path.name] = summarize(rows)
        for row in rows:
            if row["split"] != "test":
                errors.append(f"{path.name}:{row['id']}: eval row is not split=test")
            if row["design_id"] not in test_designs:
                errors.append(f"{path.name}:{row['id']}: eval design_id not in test set")

    validation_summary = {
        "sft_root": str(sft_root),
        "train": summarize(train_rows),
        "test": summarize(test_rows),
        "unique_train_designs": len(train_designs),
        "unique_test_designs": len(test_designs),
        "eval": eval_counts,
        "errors": len(errors),
    }

    summary_path = data_dir / "validation_summary.json"
    with summary_path.open("w") as handle:
        json.dump(validation_summary, handle, indent=2)

    bad_path = data_dir / "bad_rows.jsonl"
    if errors:
        with bad_path.open("a") as handle:
            for error in errors:
                handle.write(json.dumps({"error": error}, ensure_ascii=False) + "\n")
        print(f"Validation failed with {len(errors)} errors. See {bad_path}")
        raise SystemExit(1)

    print("RFbench SFT dataset validation passed")
    print(f"train designs: {len(train_designs)}")
    print(f"test designs: {len(test_designs)}")
    print(f"summary: {summary_path}")


if __name__ == "__main__":
    main()
