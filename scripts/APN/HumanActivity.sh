#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
export CUDA_VISIBLE_DEVICES=0

python main.py \
  --is_training 1 \
  --gpu_id 0 \
  --itr 1 \
  --model_name APN \
  --model_id APN_HumanActivity \
  --dataset_name HumanActivity \
  --dataset_root_path data/activity \
  --features M \
  --seq_len 3000 \
  --pred_len 300 \
  --enc_in 12 --dec_in 12 --c_out 12 \
  --loss MSE \
  --train_epochs 200 \
  --patience 10 \
  --val_interval 1 \
  --batch_size 16 \
  --learning_rate 0.01 \
  --d_model 56 \
  --dropout 0 \
  --apn_npatch 300 \
  --apn_te_dim 8 \
  2>&1 | tee logs/APN_HumanActivity.log
