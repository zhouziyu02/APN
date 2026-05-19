#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
export CUDA_VISIBLE_DEVICES=0

python main.py \
  --is_training 1 \
  --gpu_id 0 \
  --itr 1 \
  --model_name tPatchGNN \
  --model_id tPatchGNN_HumanActivity \
  --dataset_name HumanActivity \
  --dataset_root_path data/activity \
  --collate_fn collate_fn_patch \
  --patch_len 300 \
  --n_heads 1 \
  --features M \
  --seq_len 3000 \
  --pred_len 300 \
  --enc_in 12 --dec_in 12 --c_out 12 \
  --loss MSE \
  --train_epochs 300 \
  --patience 5 \
  --val_interval 1 \
  --batch_size 32 \
  --learning_rate 0.001 \
  --tpatchgnn_te_dim 10 \
  --node_dim 10 \
  2>&1 | tee logs/tPatchGNN_HumanActivity.log
