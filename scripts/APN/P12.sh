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
  --model_id APN_P12 \
  --dataset_name P12 \
  --dataset_root_path data/physionet \
  --features M \
  --seq_len 36 \
  --pred_len 3 \
  --enc_in 36 --dec_in 36 --c_out 36 \
  --loss MSE \
  --train_epochs 200 \
  --patience 10 \
  --val_interval 1 \
  --batch_size 32 \
  --learning_rate 0.03 \
  --d_model 24 \
  --dropout 0.1 \
  --apn_npatch 20 \
  --apn_te_dim 8 \
  2>&1 | tee logs/APN_P12.log
