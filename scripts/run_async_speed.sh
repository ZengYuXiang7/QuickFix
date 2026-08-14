#!/bin/bash
# Auto-cd to project root so relative paths resolve regardless of working directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
set -e

# Async speed: QuickFix foreground inference vs background training on one RTX 4090.
# serial     — background training finishes first, then foreground inference runs
# concurrent — both share the GPU through CUDA MPS

device='cuda:0'

# --- Serial baseline ---
run_dir="results/async_speed/serial_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$run_dir"
serial_start=$SECONDS

uv run python extra/run_quickfix_background_training.py \
  --run-dir "$run_dir" --device "$device" \
  --num-users 23 --num-servs 23 --num-times 200 --num-preds 75 \
  --num-offsets 50 --window 12 --rank 30 --batch-size 128 \
  --epochs 50 --steps-per-epoch 20 --warmup-steps 20 \
  --learning-rate 1e-3 --weight-decay 1e-5 \
  --model-seed 2023 --training-seed 2024 --data-seed 2025 \
  >"$run_dir/background_training.stdout.log" 2>&1

training_seconds=$((SECONDS - serial_start))
inference_start=$SECONDS

uv run python extra/run_quickfix_foreground_inference.py \
  --run-dir "$run_dir" --device "$device" --batch-size 128 \
  --duration-seconds 10 --warmup-steps 100 --input-seed 2026 \
  >"$run_dir/foreground_inference.stdout.log" 2>&1

inference_seconds=$((SECONDS - inference_start))
printf 'serial: training=%ss inference=%ss total=%ss results=%s\n' \
  "$training_seconds" "$inference_seconds" "$((SECONDS - serial_start))" "$run_dir" \
  | tee "$run_dir/serial_summary.log"

# --- Concurrent (MPS) ---
run_dir="results/async_speed/concurrent_mps_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$run_dir/mps_logs"

export CUDA_VISIBLE_DEVICES=0
export CUDA_MPS_PIPE_DIRECTORY="/tmp/quickfix-mps-pipe-$UID-$$"
export CUDA_MPS_LOG_DIRECTORY="$PWD/$run_dir/mps_logs"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY"
nvidia-cuda-mps-control -d
trap 'echo quit | nvidia-cuda-mps-control >/dev/null' EXIT

# per-client active-thread caps: foreground 70% / background 30%
CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=30 uv run python extra/run_quickfix_background_training.py \
  --parallel --run-dir "$run_dir" --device "$device" \
  --num-users 23 --num-servs 23 --num-times 200 --num-preds 75 \
  --num-offsets 50 --window 12 --rank 30 --batch-size 128 \
  --epochs 50 --steps-per-epoch 20 --warmup-steps 20 \
  --learning-rate 1e-3 --weight-decay 1e-5 \
  --model-seed 2023 --training-seed 2024 --data-seed 2025 \
  >"$run_dir/background_training.stdout.log" 2>&1 &
training_pid=$!

CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=70 uv run python extra/run_quickfix_foreground_inference.py \
  --parallel --run-dir "$run_dir" --device "$device" --batch-size 128 \
  --duration-seconds 10 --warmup-steps 100 --input-seed 2026 \
  >"$run_dir/foreground_inference.stdout.log" 2>&1

wait "$training_pid"
printf 'concurrent_mps: results=%s\n' "$run_dir" | tee "$run_dir/concurrent_mps_summary.log"
