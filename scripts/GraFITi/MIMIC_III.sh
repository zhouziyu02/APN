#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
export CUDA_VISIBLE_DEVICES=0

python main.py \
  --is_training 1 \
  --gpu_id 0 \
  --itr 1 \
  --model_name GraFITi \
  --model_id GraFITi_MIMIC_III \
  --dataset_name MIMIC_III \
  --dataset_root_path data/mimic \
  --features M \
  --seq_len 72 \
  --pred_len 3 \
  --enc_in 96 --dec_in 96 --c_out 96 \
  --d_model 128 \
  --n_layers 2 \
  --n_heads 4 \
  --loss MSE \
  --train_epochs 300 \
  --patience 5 \
  --val_interval 1 \
  --batch_size 32 \
  --learning_rate 0.001 \
  2>&1 | tee logs/GraFITi_MIMIC_III.log
