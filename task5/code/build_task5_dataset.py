#!/usr/bin/env python3
"""Build model-ready Task 5 records from the packaged CSV schema."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from prompt_t5 import build_messages


def format_design_id(value: Any) -> str:
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    return text.zfill(12) if text.isdigit() else text


def json_or_text(value: Any) -> Any:
    text = str(value)
    try:
        return json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return text


def boolish(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def build_task5_record(
    row: dict[str, Any],
    repeat_idx: int = 0,
    max_reasoning_words: int = 50,
    split: str | None = None,
) -> dict[str, Any]:
    """Convert one Task 5 CSV row to the shared GRPO record format."""

    required = ("design", "sparameters", "spec", "should_improve")
    missing = [field for field in required if not str(row.get(field, "")).strip()]
    if missing:
        raise ValueError(f"Task 5 row is missing required fields: {missing}")
    design_id = format_design_id(
        row.get("current_design_id") or row.get("design_id") or ""
    )
    if not design_id:
        raise ValueError("Task 5 row is missing a design identifier")
    effective_split = split or ("train" if repeat_idx >= 0 else "eval")
    return {
        "data_source": "task5",
        "ability": "task5",
        "prompt": build_messages(
            str(row["design"]),
            str(row["sparameters"]),
            str(row["spec"]),
            max_reasoning_words=max_reasoning_words,
        ),
        "images": [],
        "reward_model": {
            "style": "rule",
            "ground_truth": {
                "current_design": str(row["design"]),
                "current_sparameters": json_or_text(row["sparameters"]),
                "target_spec": json_or_text(row["spec"]),
                "should_improve": boolish(row["should_improve"]),
                "current_design_id": design_id,
            },
        },
        "extra_info": {
            "id": f"task5::{design_id}::r{repeat_idx}",
            "task": "task5",
            "design_id": design_id,
            "split": effective_split,
            "repeat_idx": repeat_idx,
        },
    }


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_args() -> argparse.Namespace:
    supplement_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=(
            supplement_root
            / "evaluation"
            / "ground_truth"
            / "task5_ground_truth.csv"
        ),
    )
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--max-reasoning-words", type=int, default=50)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = read_rows(args.input_csv)
    records = [
        build_task5_record(
            row,
            repeat_idx=0,
            max_reasoning_words=args.max_reasoning_words,
            split="eval",
        )
        for row in rows
    ]
    design_ids = [record["extra_info"]["design_id"] for record in records]
    if len(design_ids) != len(set(design_ids)):
        raise ValueError("Task 5 input contains duplicate design identifiers")
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(
                json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                + "\n"
            )
    print(f"Wrote {len(records)} Task 5 records to {args.output_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
