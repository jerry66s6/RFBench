#!/usr/bin/env python3
"""Build a self-contained GRPO train/eval bundle from RFbench source data.

The emitted rows are intentionally simple and VERL-friendly:

  data_source: RFbench task label
  prompt:      messages without the assistant answer
  reward_model: {"style": "rule", "ground_truth": ...}
  extra_info:  traceability metadata used by reward_router.py

If pyarrow is not installed, use --output-format jsonl locally.  On RunPod,
install pyarrow or use an environment that already includes it to write parquet.

Referenced images are copied under Reinforcement_learning/data/images and all
emitted paths point there, so the final RL folder does not depend on an SFT data
folder at training time.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from io_utils import format_design_id, read_id_file, repo_root_from_file, save_json

TASK5_CODE_DIR = Path(__file__).resolve().parents[3] / "task5" / "code"
if str(TASK5_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(TASK5_CODE_DIR))
from build_task5_dataset import build_task5_record


INCLUDED_SFT_TASKS = {
    "task1",
    "task2a",
    "task2b",
    "task3_1_response_type",
    "task3_1_sreal_simg",
    "task3_2_response_type",
    "task3_2_sreal_simg",
    "task6_1",
    "task6_2",
    "task7",
}


def parse_args() -> argparse.Namespace:
    repo = repo_root_from_file()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sft-train-jsonl", type=Path, default=repo / "RFbench_sft" / "data_converted" / "train.jsonl")
    parser.add_argument("--sft-test-jsonl", type=Path, default=repo / "RFbench_sft" / "data_converted" / "test.jsonl")
    parser.add_argument("--task5-csv", type=Path, default=repo / "task5" / "dataset" / "task5.csv")
    parser.add_argument("--splits-dir", type=Path, default=repo / "Reinforcement_learning" / "data" / "splits")
    parser.add_argument("--out-dir", type=Path, default=repo / "Reinforcement_learning" / "data" / "parquet")
    parser.add_argument(
        "--image-bundle-dir",
        type=Path,
        default=repo / "Reinforcement_learning" / "data" / "images",
    )
    parser.add_argument("--seed", type=int, default=66)
    parser.add_argument("--train-cap-per-task", type=int, default=1000)
    parser.add_argument("--task5-effective-count", type=int, default=1000)
    parser.add_argument("--task5-max-reasoning-words", type=int, default=50)
    parser.add_argument("--output-format", choices=("parquet", "jsonl", "both"), default="both")
    return parser.parse_args()


def message_prompt_only(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
    prompt = []
    answer = ""
    for msg in messages:
        if msg.get("role") == "assistant":
            answer = str(msg.get("content", ""))
        else:
            prompt.append(msg)
    return prompt, answer


def extract_target_spec_from_task1(prompt: list[dict[str, Any]]) -> dict[str, Any] | None:
    text = "\n".join(str(m.get("content", "")) for m in prompt if isinstance(m.get("content"), str))
    marker = "Target RF/S-parameter specification:"
    if marker not in text:
        return None
    spec_text = text.split(marker, 1)[1].strip()
    try:
        return json.loads(spec_text)
    except Exception:
        match = re.search(r"(\{.*\})", spec_text, flags=re.S)
        return json.loads(match.group(1)) if match else None


def json_or_text(text: str) -> Any:
    try:
        return json.loads(text)
    except Exception:
        return text


def ground_truth_for_sft(row: dict[str, Any], prompt: list[dict[str, Any]], answer: str) -> dict[str, Any]:
    task = row["task"]
    gt: dict[str, Any] = {"answer": answer}
    if task == "task1":
        gt["target_spec"] = extract_target_spec_from_task1(prompt)
        gt["gold_primitives"] = answer
    elif task in {"task2a", "task2b"}:
        gt["target_token"] = answer
    elif task.startswith("task3_"):
        gt.update(json_or_text(answer) if isinstance(json_or_text(answer), dict) else {"target_json": answer})
    elif task.startswith("task6_"):
        parsed = json_or_text(answer)
        gt.update(parsed if isinstance(parsed, dict) else {"target_json": answer})
    elif task == "task7":
        parsed = json_or_text(answer)
        gt.update(parsed if isinstance(parsed, dict) else {"target_json": answer})
    return gt


def bundle_image(image: str, repo: Path, image_bundle_dir: Path, task: str) -> str:
    source_rel = Path(image)
    if source_rel.is_absolute():
        source = source_rel
        bundled_rel = Path(task) / source.name
    else:
        source = repo / "RFbench_sft" / source_rel
        bundled_rel = source_rel
    if not source.is_file():
        raise FileNotFoundError(f"Referenced SFT image not found: {source}")

    destination = image_bundle_dir / bundled_rel
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists() or destination.stat().st_size != source.stat().st_size:
        shutil.copy2(source, destination)
    return destination.relative_to(repo).as_posix()


def sft_record_to_grpo(
    row: dict[str, Any],
    repo: Path,
    image_bundle_dir: Path,
    repeat_idx: int = 0,
) -> dict[str, Any]:
    prompt, answer = message_prompt_only(row["messages"])
    task = row["task"]
    design_id = format_design_id(row["design_id"])
    image = row.get("image")
    image_root_rel = None
    if image:
        image_text = str(image)
        image_root_rel = bundle_image(image_text, repo, image_bundle_dir, task)

        # VERL 0.8.0's RLHFDataset expects string message content containing
        # <image> placeholders. It replaces those placeholders with entries
        # from the top-level `images` column. The original SFT format instead
        # stores OpenAI-style content-part lists directly in the message.
        normalized_prompt = []
        image_placeholders = 0
        for message in prompt:
            normalized_message = dict(message)
            content = message.get("content", "")
            if isinstance(content, list):
                chunks = []
                for part in content:
                    if part.get("type") == "image":
                        chunks.append("<image>")
                        image_placeholders += 1
                    else:
                        chunks.append(str(part.get("text", "")))
                normalized_message["content"] = "\n".join(chunk for chunk in chunks if chunk)
            normalized_prompt.append(normalized_message)
        if image_placeholders != 1:
            raise ValueError(
                f"Expected exactly one image placeholder for {row.get('id')}, found {image_placeholders}"
            )
        prompt = normalized_prompt
    record = {
        "data_source": task,
        "ability": task,
        "prompt": prompt,
        # Keep this key on every row. PyArrow fixes top-level columns from the
        # first record and would otherwise silently omit images when task1 is
        # the first (text-only) row.
        "images": [],
        "reward_model": {
            "style": "rule",
            "ground_truth": ground_truth_for_sft(row, prompt, answer),
        },
        "extra_info": {
            "id": row.get("id"),
            "task": task,
            "design_id": design_id,
            "category": row.get("category"),
            "split": row.get("split"),
            "image": row.get("image"),
            "image_rfbench_root_rel": image_root_rel,
            "repeat_idx": repeat_idx,
        },
    }
    if image:
        # A dict is intentional. VERL expands <image> using this payload and
        # qwen_vl_utils then resolves the repo-root-relative image path.
        record["images"] = [{"image": image_root_rel}]
    return record


def load_sft_rows(
    path: Path,
    allowed_ids: set[str],
    train_cap: int | None,
    seed: int,
    repo: Path,
    image_bundle_dir: Path,
) -> list[dict[str, Any]]:
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            task = row.get("task")
            if task not in INCLUDED_SFT_TASKS:
                continue
            design_id = format_design_id(row.get("design_id"))
            if design_id not in allowed_ids:
                continue
            by_task[task].append(sft_record_to_grpo(row, repo, image_bundle_dir))

    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    for task in sorted(by_task):
        rows = by_task[task]
        if train_cap is not None and len(rows) > train_cap:
            rows = rng.sample(rows, train_cap)
            rows = sorted(rows, key=lambda r: str(r["extra_info"].get("id")))
        records.extend(rows)
    return records


def load_task5_rows(
    task5_csv: Path,
    ids: set[str],
    effective_count: int | None,
    seed: int,
    max_reasoning_words: int,
    split: str,
) -> list[dict[str, Any]]:
    df = pd.read_csv(task5_csv)
    rows = [
        row.to_dict()
        for _, row in df.iterrows()
        if format_design_id(row["current_design_id"]) in ids
    ]
    rows = sorted(rows, key=lambda r: format_design_id(r["current_design_id"]))
    if effective_count is None:
        return [
            build_task5_record(r, 0, max_reasoning_words, split=split) for r in rows
        ]
    if len(rows) > effective_count:
        raise ValueError(f"Task5 has {len(rows)} rows, larger than target effective count {effective_count}")
    rng = random.Random(seed)
    expanded: list[dict[str, Any]] = []
    full_repeats, remainder = divmod(effective_count, len(rows))
    for repeat_idx in range(full_repeats):
        expanded.extend(
            build_task5_record(
                r,
                repeat_idx,
                max_reasoning_words,
                split=split,
            )
            for r in rows
        )
    if remainder:
        for r in rng.sample(rows, remainder):
            expanded.append(
                build_task5_record(
                    r,
                    full_repeats,
                    max_reasoning_words,
                    split=split,
                )
            )
    return sorted(expanded, key=lambda r: (r["extra_info"]["design_id"], r["extra_info"]["repeat_idx"]))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_outputs(stem: Path, rows: list[dict[str, Any]], output_format: str) -> None:
    if output_format in {"jsonl", "both"}:
        write_jsonl(stem.with_suffix(".jsonl"), rows)
    if output_format in {"parquet", "both"}:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except Exception as exc:
            if output_format == "parquet":
                raise RuntimeError("pyarrow is required for parquet output; use --output-format jsonl locally") from exc
            print(f"Skipping parquet for {stem.name}: pyarrow not installed")
            return
        table = pa.Table.from_pylist(rows)
        pq.write_table(table, stem.with_suffix(".parquet"))


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    c = Counter(r["data_source"] for r in rows)
    return {
        "total_rows": len(rows),
        "by_data_source": dict(sorted(c.items())),
        "unique_design_ids": len({r["extra_info"].get("design_id") for r in rows}),
    }


def main() -> None:
    args = parse_args()
    repo = repo_root_from_file()
    rl_ids = set(read_id_file(args.splits_dir / "rl_1000_ids.txt"))
    task5_train_ids = set(read_id_file(args.splits_dir / "task5_400_ids.txt"))
    official_test_ids = set(read_id_file(args.splits_dir / "official_test_ids.txt"))
    task5_eval_ids = set(read_id_file(args.splits_dir / "task5_eval_100_ids.txt"))

    train_rows = load_sft_rows(
        args.sft_train_jsonl,
        rl_ids,
        args.train_cap_per_task,
        args.seed,
        repo,
        args.image_bundle_dir,
    )
    train_rows.extend(
        load_task5_rows(
            args.task5_csv,
            task5_train_ids,
            args.task5_effective_count,
            args.seed,
            args.task5_max_reasoning_words,
            "train",
        )
    )
    train_rows = sorted(train_rows, key=lambda r: (r["data_source"], str(r["extra_info"].get("id"))))

    eval_rows = load_sft_rows(
        args.sft_test_jsonl,
        official_test_ids,
        None,
        args.seed,
        repo,
        args.image_bundle_dir,
    )
    eval_rows.extend(
        load_task5_rows(
            args.task5_csv,
            task5_eval_ids,
            None,
            args.seed,
            args.task5_max_reasoning_words,
            "eval",
        )
    )
    eval_rows = sorted(eval_rows, key=lambda r: (r["data_source"], str(r["extra_info"].get("id"))))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_outputs(args.out_dir / "rfbench_grpo_train", train_rows, args.output_format)
    write_outputs(args.out_dir / "rfbench_grpo_eval", eval_rows, args.output_format)
    summary = {
        "train": summarize(train_rows),
        "eval": summarize(eval_rows),
        "settings": {
            "seed": args.seed,
            "train_cap_per_task": args.train_cap_per_task,
            "task5_effective_count": args.task5_effective_count,
            "included_sft_tasks": sorted(INCLUDED_SFT_TASKS),
            "skipped_tasks": ["t1b", "task4"],
        },
    }
    save_json(args.out_dir / "build_summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
