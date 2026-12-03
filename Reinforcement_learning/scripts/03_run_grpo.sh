#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RFBENCH_ROOT="${RFBENCH_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

cd "${RFBENCH_ROOT}"

export PYTHONPATH="${RFBENCH_ROOT}/Reinforcement_learning/src:${PYTHONPATH:-}"
export RFBENCH_SURROGATE_PATH="${RFBENCH_SURROGATE_PATH:-${RFBENCH_ROOT}/Reinforcement_learning/outputs/surrogate/best_surrogate_real_imag.pt}"

MODEL_PATH="${RFBENCH_SFT_MODEL:-/workspace/RFbench_sft/outputs/qwen3vl8b_lora_exp1_eval2k/merged_model}"
TRAIN_DATA="${RFBENCH_GRPO_TRAIN:-${RFBENCH_ROOT}/Reinforcement_learning/data/parquet/rfbench_grpo_train.parquet}"
EVAL_DATA="${RFBENCH_GRPO_EVAL:-${RFBENCH_ROOT}/Reinforcement_learning/data/parquet/rfbench_grpo_eval.parquet}"
OUT_DIR="${RFBENCH_GRPO_OUT:-${RFBENCH_ROOT}/Reinforcement_learning/outputs/grpo}"
GRPO_CONFIG="${RFBENCH_GRPO_CONFIG:-${RFBENCH_ROOT}/Reinforcement_learning/configs/grpo_rfbench.yaml}"
VERL_DIR="${VERL_DIR:-${RFBENCH_ROOT}/third_party/verl}"
EXPECTED_VERL_COMMIT="7aed6b230776f963fa09509c10d9c3a767d1102c"

LORA_RANK="${RFBENCH_GRPO_LORA_RANK:-16}"
LORA_ALPHA="${RFBENCH_GRPO_LORA_ALPHA:-32}"
LORA_TARGET_MODULES="${RFBENCH_GRPO_LORA_TARGET_MODULES:-all-linear}"
LORA_EXCLUDE_MODULES="${RFBENCH_GRPO_LORA_EXCLUDE_MODULES:-.*visual.*}"
RESUME_MODE="${RFBENCH_GRPO_RESUME_MODE:-disable}"

if [[ "${MODEL_PATH}" == *"final_adapter"* ]] || [[ -f "${MODEL_PATH}/adapter_config.json" ]]; then
  echo "MODEL_PATH points to a LoRA adapter, not the merged SFT model: ${MODEL_PATH}" >&2
  exit 3
fi

if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "Merged SFT model directory not found: ${MODEL_PATH}" >&2
  exit 3
fi

for required_file in "${TRAIN_DATA}" "${EVAL_DATA}" "${RFBENCH_SURROGATE_PATH}" "${GRPO_CONFIG}"; do
  if [[ ! -f "${required_file}" ]]; then
    echo "Required file not found: ${required_file}" >&2
    exit 3
  fi
done

API_STATUS="$(awk '/^verl_api_mapping:/{inside=1; next} inside && /^[^[:space:]]/{exit} inside && $1=="status:"{print $2; exit}' "${GRPO_CONFIG}")"
if [[ "${API_STATUS}" != "verified" ]]; then
  echo "GRPO launch is paused (VERL API status: ${API_STATUS:-missing})." >&2
  exit 3
fi

if ! "${PYTHON_BIN}" -c 'import verl' >/dev/null 2>&1; then
  echo "VERL is not importable from ${PYTHON_BIN}. Activate rfbench_grpo_env first." >&2
  exit 2
fi

if [[ ! -d "${VERL_DIR}/.git" ]]; then
  echo "Pinned VERL checkout not found: ${VERL_DIR}" >&2
  exit 2
fi
INSTALLED_VERL_COMMIT="$(git -C "${VERL_DIR}" rev-parse HEAD)"
if [[ "${INSTALLED_VERL_COMMIT}" != "${EXPECTED_VERL_COMMIT}" ]]; then
  echo "VERL commit mismatch." >&2
  echo "  installed: ${INSTALLED_VERL_COMMIT}" >&2
  echo "  expected:  ${EXPECTED_VERL_COMMIT}" >&2
  exit 2
fi

if ! [[ "${LORA_RANK}" =~ ^[1-9][0-9]*$ ]]; then
  echo "RFBENCH_GRPO_LORA_RANK must be a positive integer; got ${LORA_RANK}." >&2
  exit 3
fi

if [[ -f "${OUT_DIR}/latest_checkpointed_iteration.txt" && "${RESUME_MODE}" == "disable" ]]; then
  echo "Existing GRPO checkpoint found in ${OUT_DIR}." >&2
  echo "Choose a new RFBENCH_GRPO_OUT or set RFBENCH_GRPO_RESUME_MODE=auto." >&2
  exit 3
fi

N_GPUS="${RFBENCH_N_GPUS:-$("${PYTHON_BIN}" -c 'import torch; print(torch.cuda.device_count())')}"
if ! [[ "${N_GPUS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "No CUDA GPUs detected. Set RFBENCH_N_GPUS only after fixing GPU visibility." >&2
  exit 3
fi

MAX_PROMPT_LENGTH="${RFBENCH_MAX_PROMPT_LENGTH:-8192}"
MAX_RESPONSE_LENGTH="${RFBENCH_MAX_RESPONSE_LENGTH:-4096}"
MAX_MODEL_LENGTH="$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))"

DATA=(
  algorithm.adv_estimator=grpo
  algorithm.use_kl_in_reward=False
  data.train_files="${TRAIN_DATA}"
  data.val_files="${EVAL_DATA}"
  data.image_key=images
  data.train_batch_size="${RFBENCH_GRPO_TRAIN_BATCH_SIZE:-64}"
  data.max_prompt_length="${MAX_PROMPT_LENGTH}"
  data.max_response_length="${MAX_RESPONSE_LENGTH}"
  data.filter_overlong_prompts=True
  data.truncation=error
)

MODEL=(
  actor_rollout_ref.model.path="${MODEL_PATH}"
  actor_rollout_ref.model.use_remove_padding=True
  actor_rollout_ref.model.enable_gradient_checkpointing=True
  actor_rollout_ref.model.lora_rank="${LORA_RANK}"
  actor_rollout_ref.model.lora_alpha="${LORA_ALPHA}"
  actor_rollout_ref.model.target_modules="${LORA_TARGET_MODULES}"
  actor_rollout_ref.model.exclude_modules="${LORA_EXCLUDE_MODULES}"
  actor_rollout_ref.model.lora_adapter_path=null
)

ACTOR=(
  actor_rollout_ref.actor.strategy=fsdp2
  actor_rollout_ref.actor.optim.lr="${RFBENCH_GRPO_LR:-1e-6}"
  actor_rollout_ref.actor.ppo_mini_batch_size="${RFBENCH_GRPO_MINI_BATCH_SIZE:-16}"
  actor_rollout_ref.actor.use_dynamic_bsz=True
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${RFBENCH_PPO_MAX_TOKEN_LEN_PER_GPU:-24576}"
  actor_rollout_ref.actor.use_kl_loss=True
  actor_rollout_ref.actor.kl_loss_coef="${RFBENCH_KL_LOSS_COEF:-0.01}"
  actor_rollout_ref.actor.kl_loss_type=low_var_kl
  actor_rollout_ref.actor.entropy_coeff="${RFBENCH_ENTROPY_COEFF:-0}"
  actor_rollout_ref.actor.fsdp_config.param_offload="${RFBENCH_PARAM_OFFLOAD:-False}"
  actor_rollout_ref.actor.fsdp_config.optimizer_offload="${RFBENCH_OPTIMIZER_OFFLOAD:-False}"
)

ROLLOUT=(
  actor_rollout_ref.rollout.name=vllm
  actor_rollout_ref.rollout.load_format=safetensors
  actor_rollout_ref.rollout.tensor_model_parallel_size="${RFBENCH_ROLLOUT_TP:-1}"
  actor_rollout_ref.rollout.gpu_memory_utilization="${RFBENCH_ROLLOUT_GPU_MEMORY_UTILIZATION:-0.5}"
  actor_rollout_ref.rollout.enable_chunked_prefill=False
  actor_rollout_ref.rollout.enforce_eager=False
  actor_rollout_ref.rollout.free_cache_engine=True
  actor_rollout_ref.rollout.n="${RFBENCH_GRPO_N_GENERATIONS:-4}"
  actor_rollout_ref.rollout.temperature="${RFBENCH_GRPO_TEMPERATURE:-1.0}"
  actor_rollout_ref.rollout.top_p="${RFBENCH_GRPO_TOP_P:-0.95}"
  actor_rollout_ref.rollout.max_model_len="${MAX_MODEL_LENGTH}"
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${RFBENCH_PPO_MAX_TOKEN_LEN_PER_GPU:-24576}"
)

REF=(
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${RFBENCH_PPO_MAX_TOKEN_LEN_PER_GPU:-24576}"
  actor_rollout_ref.ref.fsdp_config.param_offload="${RFBENCH_REF_PARAM_OFFLOAD:-True}"
)

REWARD=(
  reward.custom_reward_function.path="${RFBENCH_ROOT}/Reinforcement_learning/src/rewards/reward_router.py"
  reward.custom_reward_function.name=compute_score
)

TRAINER=(
  trainer.project_name=rfbench_grpo
  trainer.experiment_name="${RFBENCH_GRPO_EXPERIMENT:-rfbench_one_round_grpo}"
  trainer.logger='["console"]'
  trainer.default_local_dir="${OUT_DIR}"
  trainer.n_gpus_per_node="${N_GPUS}"
  trainer.nnodes="${RFBENCH_NNODES:-1}"
  trainer.total_epochs="${RFBENCH_GRPO_EPOCHS:-1}"
  trainer.save_freq="${RFBENCH_GRPO_SAVE_FREQ:-50}"
  trainer.test_freq="${RFBENCH_GRPO_TEST_FREQ:--1}"
  trainer.val_before_train="${RFBENCH_GRPO_VAL_BEFORE_TRAIN:-False}"
  trainer.max_actor_ckpt_to_keep="${RFBENCH_GRPO_MAX_CHECKPOINTS:-2}"
  trainer.resume_mode="${RESUME_MODE}"
)

OPTIONAL=()
if [[ -n "${RFBENCH_TRAIN_MAX_SAMPLES:-}" ]]; then
  OPTIONAL+=(data.train_max_samples="${RFBENCH_TRAIN_MAX_SAMPLES}")
fi
if [[ -n "${RFBENCH_VAL_MAX_SAMPLES:-}" ]]; then
  OPTIONAL+=(data.val_max_samples="${RFBENCH_VAL_MAX_SAMPLES}")
fi
if [[ -n "${RFBENCH_TOTAL_TRAINING_STEPS:-}" ]]; then
  OPTIONAL+=(trainer.total_training_steps="${RFBENCH_TOTAL_TRAINING_STEPS}")
fi

echo "Starting RFbench GRPO with a fresh LoRA adapter:"
echo "  merged model: ${MODEL_PATH}"
echo "  LoRA: rank=${LORA_RANK}, alpha=${LORA_ALPHA}, target=${LORA_TARGET_MODULES}, exclude=${LORA_EXCLUDE_MODULES}"
echo "  GPUs: ${N_GPUS}; rollout TP=${RFBENCH_ROLLOUT_TP:-1}"
echo "  output: ${OUT_DIR}"

"${PYTHON_BIN}" -m verl.trainer.main_ppo \
  "${DATA[@]}" \
  "${MODEL[@]}" \
  "${ACTOR[@]}" \
  "${ROLLOUT[@]}" \
  "${REF[@]}" \
  "${REWARD[@]}" \
  "${TRAINER[@]}" \
  "${OPTIONAL[@]}" \
  "$@"
