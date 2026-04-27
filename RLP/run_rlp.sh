#!/bin/bash
# ============================================================
# RLP Training — Qwen3-1.7B on Nemotron Pretraining Data
#
# Usage (copy-paste to terminal, adjust CUDA_VISIBLE_DEVICES):
#
#   bash RLP/run_rlp.sh
#
# Or run the python command below directly.
# ============================================================
set -x

python -m RLP.rlp_main \
    data.train_files=/data1/shenglin.zeng/nvidia___nemotron-pretraining-specialized-v1 \
    data.val_files=/data1/shenglin.zeng/gsm8k/main/0.0.0/740312add88f781978c0658806c59bc2815b9866/gsm8k-test.arrow \
    data.train_batch_size=128 \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.total_epochs=3 \
    trainer.save_freq=10 \
    trainer.test_freq=-1 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.temperature=0.7 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.35 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    "$@" 2>&1 | tee training.log
