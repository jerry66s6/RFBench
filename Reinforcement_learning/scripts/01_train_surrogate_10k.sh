#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RFBENCH_ROOT="${RFBENCH_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

cd "${RFBENCH_ROOT}"

python3 Reinforcement_learning/src/surrogate/train_surrogate.py \
  --raw-h5 "${RFBENCH_ROOT}/raw_data.h5" \
  --raw-h5 "${RFBENCH_ROOT}/raw_data_missing_20260616.h5" \
  --train-ids "${RFBENCH_ROOT}/Reinforcement_learning/data/splits/surrogate_train_ids.txt" \
  --val-ids "${RFBENCH_ROOT}/Reinforcement_learning/data/splits/surrogate_val_ids.txt" \
  --config "${RFBENCH_ROOT}/Reinforcement_learning/configs/surrogate.yaml" \
  --output-dir "${RFBENCH_ROOT}/Reinforcement_learning/outputs/surrogate" \
  "$@"

