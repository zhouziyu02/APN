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
  --model_id APN_USHCN \
  --dataset_name USHCN \
  --dataset_root_path data/ushcn \
  --features M \
  --seq_len 150 \
  --pred_len 3 \
  --enc_in 5 --dec_in 5 --c_out 5 \
  --loss MSE \
  --train_epochs 200 \
  --patience 10 \
  --val_interval 1 \
  --batch_size 32 \
  --learning_rate 0.01 \
  --d_model 6 \
  --dropout 0.1 \
  --apn_npatch 100 \
  --apn_te_dim 32 \
  2>&1 | tee logs/APN_USHCN.log
