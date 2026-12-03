#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RFBENCH_ROOT="${RFBENCH_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

GRPO_OUT="${RFBENCH_GRPO_OUT:-${RFBENCH_ROOT}/Reinforcement_learning/outputs/grpo}"
EXPORT_OUT="${RFBENCH_GRPO_EXPORT_OUT:-${RFBENCH_ROOT}/Reinforcement_learning/outputs/grpo_export}"

if ! "${PYTHON_BIN}" -c 'import verl' >/dev/null 2>&1; then
  echo "VERL is not importable from ${PYTHON_BIN}. Activate rfbench_grpo_env first." >&2
  exit 2
fi

if [[ -n "${RFBENCH_GRPO_ACTOR_CHECKPOINT:-}" ]]; then
  ACTOR_CHECKPOINT="${RFBENCH_GRPO_ACTOR_CHECKPOINT}"
else
  LATEST_FILE="${GRPO_OUT}/latest_checkpointed_iteration.txt"
  if [[ ! -f "${LATEST_FILE}" ]]; then
    echo "Latest-checkpoint marker not found: ${LATEST_FILE}" >&2
    exit 3
  fi
  STEP="$(tr -d '[:space:]' < "${LATEST_FILE}")"
  ACTOR_CHECKPOINT="${GRPO_OUT}/global_step_${STEP}/actor"
fi

if [[ ! -d "${ACTOR_CHECKPOINT}" ]]; then
  echo "Actor checkpoint directory not found: ${ACTOR_CHECKPOINT}" >&2
  exit 3
fi

if [[ -e "${EXPORT_OUT}" ]]; then
  echo "Export destination already exists; refusing to overwrite: ${EXPORT_OUT}" >&2
  echo "Choose a new RFBENCH_GRPO_EXPORT_OUT." >&2
  exit 3
fi

"${PYTHON_BIN}" -m verl.model_merger merge \
  --backend fsdp \
  --local_dir "${ACTOR_CHECKPOINT}" \
  --target_dir "${EXPORT_OUT}" \
  --trust-remote-code

ADAPTER_DIR="${EXPORT_OUT}/lora_adapter"
if [[ ! -f "${ADAPTER_DIR}/adapter_config.json" ]] || [[ ! -f "${ADAPTER_DIR}/adapter_model.safetensors" ]]; then
  echo "VERL export completed but the expected PEFT adapter files were not found in ${ADAPTER_DIR}." >&2
  exit 4
fi

echo "GRPO LoRA adapter exported separately to: ${ADAPTER_DIR}"
echo "The merged SFT model was not modified."
