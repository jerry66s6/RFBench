#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RFBENCH_ROOT="${RFBENCH_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

cd "${RFBENCH_ROOT}"
"${PYTHON_BIN}" Reinforcement_learning/src/utils/validate_grpo_bundle.py --repo-root "${RFBENCH_ROOT}"
