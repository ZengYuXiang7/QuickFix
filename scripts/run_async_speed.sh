#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
set -e

device='cuda:0'
bs=128
repeats=2000
warmup=2000
mps_percentage=50
foreground_threads=16
background_threads=4
foreground_cpus='0,2,4,6,8,10,12,14,16-23'
background_cpus='24-27'
mps_cpus='28-31'

# --- Isolated ---
run_dir="results/async_speed/isolated_abilene_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$run_dir"
serial_start=$SECONDS

OMP_NUM_THREADS="$background_threads" MKL_NUM_THREADS="$background_threads" OPENBLAS_NUM_THREADS="$background_threads" \
taskset -c "$background_cpus" uv run python extra/run_quickfix_background_training.py \
  --run-dir "$run_dir" --dataset abilene --device "$device" \
  --num-users 12 --num-servs 12 --num-times 400 --num-preds 60 \
  --num-offsets 45 --window 12 --rank 20 --batch-size "$bs" \
  --density 0.02 --topk 6 --lmda 0.8 --lsh-bits 64 \
  --memory-size 128 --memory-seed 2027 \
  --epochs 50 --steps-per-epoch 20 --warmup-steps 20 \
  --learning-rate 1e-3 --weight-decay 1e-5 \
  --model-seed 2023 --training-seed 2024 --data-seed 2025 \
  >"$run_dir/background_training.stdout.log" 2>&1

training_seconds=$((SECONDS - serial_start))
inference_start=$SECONDS

OMP_NUM_THREADS="$foreground_threads" MKL_NUM_THREADS="$foreground_threads" OPENBLAS_NUM_THREADS="$foreground_threads" \
taskset -c "$foreground_cpus" uv run python extra/run_quickfix_foreground_inference.py \
  --run-dir "$run_dir" --device "$device" --batch-size "$bs" \
  --repeats "$repeats" --warmup-steps "$warmup" --input-seed 2026 \
  >"$run_dir/foreground_inference.stdout.log" 2>&1

inference_seconds=$((SECONDS - inference_start))
printf 'isolated: training=%ss inference=%ss total=%ss results=%s\n' \
  "$training_seconds" "$inference_seconds" "$((SECONDS - serial_start))" "$run_dir" \
  | tee "$run_dir/serial_summary.log"

# --- Concurrent ---
run_dir="results/async_speed/concurrent_mps_abilene_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$run_dir/mps_logs"

export CUDA_VISIBLE_DEVICES=0
export CUDA_MPS_PIPE_DIRECTORY="/tmp/quickfix-mps-pipe-$UID-$$"
export CUDA_MPS_LOG_DIRECTORY="$PWD/$run_dir/mps_logs"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY"
taskset -c "$mps_cpus" nvidia-cuda-mps-control -d
trap 'echo quit | nvidia-cuda-mps-control >/dev/null' EXIT

OMP_NUM_THREADS="$background_threads" MKL_NUM_THREADS="$background_threads" OPENBLAS_NUM_THREADS="$background_threads" \
CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="$mps_percentage" \
taskset -c "$background_cpus" uv run python extra/run_quickfix_background_training.py \
  --parallel --run-dir "$run_dir" --dataset abilene --device "$device" \
  --num-users 12 --num-servs 12 --num-times 400 --num-preds 60 \
  --num-offsets 45 --window 12 --rank 20 --batch-size "$bs" \
  --density 0.02 --topk 6 --lmda 0.8 --lsh-bits 64 \
  --memory-size 128 --memory-seed 2027 \
  --epochs 50 --steps-per-epoch 20 --warmup-steps 20 \
  --learning-rate 1e-3 --weight-decay 1e-5 \
  --model-seed 2023 --training-seed 2024 --data-seed 2025 \
  >"$run_dir/background_training.stdout.log" 2>&1 &
training_pid=$!

OMP_NUM_THREADS="$foreground_threads" MKL_NUM_THREADS="$foreground_threads" OPENBLAS_NUM_THREADS="$foreground_threads" \
CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="$mps_percentage" \
taskset -c "$foreground_cpus" uv run python extra/run_quickfix_foreground_inference.py \
  --parallel --run-dir "$run_dir" --device "$device" --batch-size "$bs" \
  --repeats "$repeats" --warmup-steps "$warmup" --input-seed 2026 \
  >"$run_dir/foreground_inference.stdout.log" 2>&1

wait "$training_pid"
printf 'concurrent_mps: results=%s\n' "$run_dir" | tee "$run_dir/concurrent_mps_summary.log"
