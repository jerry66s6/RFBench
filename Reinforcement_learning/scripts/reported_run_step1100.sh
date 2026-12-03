#!/usr/bin/env bash
set -euo pipefail

cd /workspace
source /workspace/rfbench_grpo_env/bin/activate

export HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES=0,1
export RFBENCH_SFT_MODEL=/workspace/RFbench_sft/outputs/qwen3vl8b_lora_exp1_eval2k/merged_model
export RFBENCH_SURROGATE_PATH=/workspace/Reinforcement_learning/outputs/surrogate/best_surrogate_real_imag.pt
export RFBENCH_RL_ROOT=/workspace/Reinforcement_learning
export RFBENCH_GRPO_RESUME_MODE=auto
export RFBENCH_GRPO_LORA_TARGET_MODULES='[q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj]'

unset RFBENCH_TRAIN_MAX_SAMPLES
unset RFBENCH_VAL_MAX_SAMPLES

OUT=/workspace/Reinforcement_learning/outputs/grpo_full_mixed_2gpu_batch2_n4_prompt16384_resp4096
mkdir -p "$OUT"

RFBENCH_TOTAL_TRAINING_STEPS=1100 \
RFBENCH_GRPO_OUT="$OUT" \
bash /workspace/Reinforcement_learning/scripts/03_run_grpo.sh \
  trainer.n_gpus_per_node=2 \
  trainer.save_freq=5 \
  trainer.max_actor_ckpt_to_keep=1 \
  trainer.resume_mode=auto \
  data.train_batch_size=2 \
  data.dataloader_num_workers=0 \
  data.max_prompt_length=16384 \
  data.max_response_length=4096 \
  actor_rollout_ref.rollout.n=4 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
  actor_rollout_ref.actor.ppo_mini_batch_size=2 \
  actor_rollout_ref.actor.use_dynamic_bsz=False \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False \
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=False \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384 \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=16384 \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=16384 \
  actor_rollout_ref.rollout.max_model_len=20480 \
  actor_rollout_ref.rollout.max_num_seqs=4 \
  actor_rollout_ref.rollout.max_num_batched_tokens=20480 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.50 \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.model.use_remove_padding=False \
  actor_rollout_ref.actor.use_remove_padding=False \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa
