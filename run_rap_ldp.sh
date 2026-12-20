#!/bin/bash
set -euo pipefail

# Default benchmark configuration for RAP-LDP (BERT-base on SST-2, reference tier eps=1.0)
MODEL_NAME=${MODEL_NAME:-bert-base-uncased}
TASK_NAME=${TASK_NAME:-sst2}
EPSILON=${EPSILON:-1.0}
SEED=${SEED:-42}
OUTPUT_DIR=${OUTPUT_DIR:-./outputs/rap_ldp_${TASK_NAME}_eps${EPSILON}_s${SEED}}

python train_rap_ldp.py \
    --model_name "${MODEL_NAME}" \
    --task_name "${TASK_NAME}" \
    --num_epochs 3 \
    --train_batch_size 32 \
    --eval_batch_size 128 \
    --learning_rate 2e-5 \
    --max_seq_length 128 \
    --num_blocks 12 \
    --rl_interval 10 \
    --sac_start_steps 200 \
    --blend_steps 500 \
    --sac_min_buffer 32 \
    --sac_buffer_size 10000 \
    --sac_batch_size 32 \
    --sac_updates_per_interval 2 \
    --sac_hidden 256 \
    --actor_lr 3e-4 \
    --critic_lr 3e-4 \
    --alpha 0.2 \
    --gamma 0.99 \
    --tau 0.005 \
    --reward_mode utility \
    --utility_scale 0.02 \
    --epsilon "${EPSILON}" \
    --delta 1e-5 \
    --norm_c 1.0 \
    --seed "${SEED}" \
    --save_model \
    --output_dir "${OUTPUT_DIR}"
