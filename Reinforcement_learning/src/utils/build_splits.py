#!/usr/bin/env python3
"""Build deterministic RFbench RL, Task5 eval, and surrogate splits."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

from io_utils import (
    build_h5_index,
    format_design_id,
    repo_root_from_file,
    save_json,
    split_json_test_ids,
    write_id_file,
)


def parse_args() -> argparse.Namespace:
    repo = repo_root_from_file()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-h5",
        action="append",
        default=None,
        help="Raw RFbench H5 file. Pass twice for raw_data.h5 and raw_data_missing_20260616.h5.",
    )
    parser.add_argument(
        "--sft-split-json",
        type=Path,
        default=repo / "RFbench_sft" / "configs" / "split_design_ids.json",
        help="Existing SFT split JSON. Its 1000 test ids are the canonical eval set.",
    )
    parser.add_argument(
        "--task5-csv",
        type=Path,
        default=repo / "task5" / "dataset" / "task5.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo / "Reinforcement_learning" / "data" / "splits",
    )
    parser.add_argument("--seed", type=int, default=66)
    parser.add_argument("--task5-train-count", type=int, default=400)
    parser.add_argument("--extra-count", type=int, default=600)
    parser.add_argument("--surrogate-val-frac", type=float, default=0.10)
    parser.add_argument("--include-test-in-surrogate", action="store_true")
    return parser.parse_args()


def sample_sorted(pool: set[str], count: int, rng: random.Random) -> list[str]:
    if len(pool) < count:
        raise ValueError(f"pool has {len(pool)} ids, cannot sample {count}")
    return sorted(rng.sample(sorted(pool), count))


def main() -> None:
    args = parse_args()
    repo = repo_root_from_file()
    raw_h5 = args.raw_h5 or [
        str(repo / "raw_data.h5"),
        str(repo / "raw_data_missing_20260616.h5"),
    ]
    rng = random.Random(args.seed)

    index = build_h5_index(raw_h5)
    all_ids = set(index)
    official_test_ids = set(split_json_test_ids(args.sft_split_json))

    task5_df = pd.read_csv(args.task5_csv)
    task5_ids = {format_design_id(x) for x in task5_df["current_design_id"].tolist()}

    training_pool = all_ids - official_test_ids
    task5_pool = task5_ids & training_pool
    task5_400 = sample_sorted(task5_pool, args.task5_train_count, rng)
    extra_pool = training_pool - task5_ids
    extra_600 = sample_sorted(extra_pool, args.extra_count, rng)
    rl_1000 = sorted(set(task5_400) | set(extra_600))
    task5_eval_100 = sorted(task5_ids - set(task5_400))

    surrogate_pool = all_ids if args.include_test_in_surrogate else training_pool
    surrogate_ids = sorted(surrogate_pool)
    shuffled = surrogate_ids[:]
    rng.shuffle(shuffled)
    val_count = max(1, int(round(len(shuffled) * args.surrogate_val_frac)))
    surrogate_val = sorted(shuffled[:val_count])
    surrogate_train = sorted(shuffled[val_count:])

    assert len(task5_400) == args.task5_train_count
    assert len(extra_600) == args.extra_count
    assert len(rl_1000) == args.task5_train_count + args.extra_count
    assert not (set(task5_400) & set(extra_600))
    assert not (set(rl_1000) & official_test_ids)
    assert set(task5_400).issubset(task5_ids)
    assert not (set(extra_600) & task5_ids)
    assert set(rl_1000).issubset(all_ids)
    assert not (set(surrogate_train) & set(surrogate_val))
    assert len(task5_eval_100) == len(task5_ids) - len(task5_400)

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    write_id_file(out / "official_test_ids.txt", sorted(official_test_ids))
    write_id_file(out / "task1_test_ids.txt", sorted(official_test_ids))
    write_id_file(out / "task5_400_ids.txt", task5_400)
    write_id_file(out / "task5_eval_100_ids.txt", task5_eval_100)
    write_id_file(out / "extra_600_ids.txt", extra_600)
    write_id_file(out / "rl_1000_ids.txt", rl_1000)
    write_id_file(out / "surrogate_train_ids.txt", surrogate_train)
    write_id_file(out / "surrogate_val_ids.txt", surrogate_val)

    task5_train_should = task5_df[
        task5_df["current_design_id"].map(format_design_id).isin(set(task5_400))
    ]["should_improve"].astype(bool)
    task5_eval_should = task5_df[
        task5_df["current_design_id"].map(format_design_id).isin(set(task5_eval_100))
    ]["should_improve"].astype(bool)

    summary = {
        "seed": args.seed,
        "raw_h5": [str(Path(p)) for p in raw_h5],
        "all_ids": len(all_ids),
        "official_test_ids": len(official_test_ids),
        "task5_ids": len(task5_ids),
        "task5_pool_non_test": len(task5_pool),
        "task5_400_ids": len(task5_400),
        "task5_eval_100_ids": len(task5_eval_100),
        "task5_train_should_improve": {
            "true": int(task5_train_should.sum()),
            "false": int((~task5_train_should).sum()),
        },
        "task5_eval_should_improve": {
            "true": int(task5_eval_should.sum()),
            "false": int((~task5_eval_should).sum()),
        },
        "extra_600_ids": len(extra_600),
        "rl_1000_ids": len(rl_1000),
        "surrogate_pool_ids": len(surrogate_pool),
        "surrogate_train_ids": len(surrogate_train),
        "surrogate_val_ids": len(surrogate_val),
        "surrogate_excludes_official_test": not args.include_test_in_surrogate,
        "overlaps": {
            "rl_1000__official_test": len(set(rl_1000) & official_test_ids),
            "task5_400__extra_600": len(set(task5_400) & set(extra_600)),
            "task5_eval_100__task5_400": len(set(task5_eval_100) & set(task5_400)),
            "surrogate_train__surrogate_val": len(set(surrogate_train) & set(surrogate_val)),
        },
    }
    save_json(out / "split_summary.json", summary)

    for key, value in summary.items():
        if key != "overlaps":
            print(f"{key}: {value}")
    print(f"overlaps: {summary['overlaps']}")


if __name__ == "__main__":
    main()

