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
  --model_id tPatchGNN_USHCN \
  --dataset_name USHCN \
  --dataset_root_path data/ushcn \
  --collate_fn collate_fn_patch \
  --patch_len 10 \
  --n_heads 1 \
  --features M \
  --seq_len 150 \
  --pred_len 3 \
  --enc_in 5 --dec_in 5 --c_out 5 \
  --loss MSE \
  --train_epochs 300 \
  --patience 5 \
  --val_interval 1 \
  --batch_size 16 \
  --learning_rate 0.001 \
  --tpatchgnn_te_dim 10 \
  --node_dim 10 \
  2>&1 | tee logs/tPatchGNN_USHCN.log
