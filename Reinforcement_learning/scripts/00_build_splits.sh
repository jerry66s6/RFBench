#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RFBENCH_ROOT="${RFBENCH_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

cd "${RFBENCH_ROOT}"

python3 Reinforcement_learning/src/utils/build_splits.py \
  --raw-h5 "${RFBENCH_ROOT}/raw_data.h5" \
  --raw-h5 "${RFBENCH_ROOT}/raw_data_missing_20260616.h5" \
  --sft-split-json "${RFBENCH_ROOT}/RFbench_sft/configs/split_design_ids.json" \
  --task5-csv "${RFBENCH_ROOT}/task5/dataset/task5.csv" \
  --out-dir "${RFBENCH_ROOT}/Reinforcement_learning/data/splits" \
  --seed "${RFBENCH_SPLIT_SEED:-66}"

