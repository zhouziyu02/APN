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
  --model_id APN_MIMIC_III \
  --dataset_name MIMIC_III \
  --dataset_root_path data/mimic \
  --features M \
  --seq_len 72 \
  --pred_len 3 \
  --enc_in 96 --dec_in 96 --c_out 96 \
  --loss MSE \
  --train_epochs 200 \
  --patience 10 \
  --val_interval 1 \
  --batch_size 32 \
  --learning_rate 0.02 \
  --d_model 16 \
  --dropout 0 \
  --apn_npatch 50 \
  --apn_te_dim 16 \
  2>&1 | tee logs/APN_MIMIC_III.log