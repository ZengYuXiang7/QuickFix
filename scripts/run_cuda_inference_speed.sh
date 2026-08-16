#!/bin/bash
clear
ulimit -s unlimited
ulimit -a
set -e

result_path="results/cuda_inference_speed_abilene_table1_$(date +%Y%m%d_%H%M%S).json"

uv run python extra/run_cuda_inference_speed.py \
  --dataset abilene --cuda-device 0 --batch-size 128 \
  --warmup 200 --repeats 2000 \
  --model-seed 2023 --input-seed 2026 --memory-seed 2027 \
  --num-users 12 --num-items 12 --density 0.02 \
  --offline-num-times 48000 --offline-channels 32 \
  --offline-lr 0.001 --offline-window -1 \
  --costco-rank 10 --ntm-rank 10 --ntc-rank 10 \
  --ltp-rank 40 --ltp-window 48 \
  --dstc-initial-rank 5 --dstc-rank 20 --dstc-ridge 0.001 \
  --stf-rank 5 --stf-window 1 --stf-penalty 0.1 \
  --lightnestle-rank 20 --lightnestle-times 48000 \
  --quickfix-rank 20 --quickfix-window-size 400 \
  --quickfix-horizon 60 --quickfix-stride 45 \
  --quickfix-local-window 12 --quickfix-topk 6 \
  --quickfix-lambda 0.8 --memory-size 128 --lsh-bits 64 \
  --output "$result_path"
