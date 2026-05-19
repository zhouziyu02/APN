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
  --model_id GraFITi_P12 \
  --dataset_name P12 \
  --dataset_root_path data/physionet \
  --features M \
  --seq_len 36 \
  --pred_len 3 \
  --enc_in 36 --dec_in 36 --c_out 36 \
  --d_model 128 \
  --n_layers 2 \
  --n_heads 4 \
  --loss MSE \
  --train_epochs 300 \
  --patience 5 \
  --val_interval 1 \
  --batch_size 32 \
  --learning_rate 0.001 \
  2>&1 | tee logs/GraFITi_P12.log
