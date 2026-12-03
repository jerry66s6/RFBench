#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RFBENCH_ROOT="${RFBENCH_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

cd "${RFBENCH_ROOT}"

python3 Reinforcement_learning/src/utils/build_verl_parquet.py \
  --sft-train-jsonl "${RFBENCH_ROOT}/RFbench_sft/data_converted/train.jsonl" \
  --sft-test-jsonl "${RFBENCH_ROOT}/RFbench_sft/data_converted/test.jsonl" \
  --task5-csv "${RFBENCH_ROOT}/task5/dataset/task5.csv" \
  --splits-dir "${RFBENCH_ROOT}/Reinforcement_learning/data/splits" \
  --out-dir "${RFBENCH_ROOT}/Reinforcement_learning/data/parquet" \
  --image-bundle-dir "${RFBENCH_ROOT}/Reinforcement_learning/data/images" \
  --train-cap-per-task "${RFBENCH_TRAIN_CAP_PER_TASK:-1000}" \
  --task5-effective-count "${RFBENCH_TASK5_EFFECTIVE_COUNT:-1000}" \
  --output-format "${RFBENCH_OUTPUT_FORMAT:-both}" \
  --seed "${RFBENCH_SPLIT_SEED:-66}"
