#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RFBENCH_ROOT="${RFBENCH_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

cd "${RFBENCH_ROOT}"

export PYTHONPATH="${RFBENCH_ROOT}/Reinforcement_learning/src:${PYTHONPATH:-}"

python3 -m compileall -q Reinforcement_learning/src
python3 Reinforcement_learning/src/rewards/self_test.py

