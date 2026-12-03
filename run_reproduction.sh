#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

# Download the evaluation panels, check them, and score the model outputs
# placed in task<N>/output/<Model>_<Task>.csv.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_DIR="${1:-$(mktemp -d "${TMPDIR:-/tmp}/rfbench_results.XXXXXX")}"

cd "${ROOT}"

if [[ ! -f evaluation/ground_truth/task1_ground_truth.csv ]]; then
  python3 scripts/download_data.py
fi
python3 verify_data.py
python3 evaluation/evaluate_metrics.py \
  --repo-root "${ROOT}" \
  --ground-truth-dir "${ROOT}/evaluation/ground_truth" \
  --results-dir "${RESULTS_DIR}" \
  --use-existing-ground-truth

echo "Evaluation finished."
echo "Per-model metrics: ${RESULTS_DIR}"
