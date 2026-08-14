#!/bin/bash
# Auto-cd to project root so relative paths resolve regardless of working directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
clear

ulimit -s unlimited
ulimit -a

# =======================
# Online baselines (4 datasets)
# =======================

# --- Finetune / NewOnly / LightNestle ---
for density in 0.02 0.04 0.06 0.08 0.10
do
  # geant
  uv run python run_online_finetune.py --dataset geant --users 23 --items 23 --times 10000 --window 50 --density $density --dim 40 --device cuda --batchsize 128
  uv run python run_online_newonly.py --dataset geant --users 23 --items 23 --times 10000 --window 50 --density $density --dim 40 --device cuda --batchsize 128
  uv run python run_online_lightnestle.py --dataset geant --users 23 --items 23 --times 10000 --window 50 --density $density --dim 20 --device cuda --batchsize 128

  # abilene
  uv run python run_online_finetune.py --dataset abilene --users 12 --items 12 --times 48000 --window 50 --density $density --dim 40 --device cuda --batchsize 128
  uv run python run_online_newonly.py --dataset abilene --users 12 --items 12 --times 48000 --window 50 --density $density --dim 40 --device cuda --batchsize 128
  uv run python run_online_lightnestle.py --dataset abilene --users 12 --items 12 --times 48000 --window 50 --density $density --dim 20 --device cuda --batchsize 128
done

for density in 0.01 0.02 0.03 0.04 0.05
do
  # harvard226
  uv run python run_online_finetune.py --dataset harvard226 --users 226 --items 226 --times 800 --window 50 --density $density --dim 40 --device cuda --batchsize 512
  uv run python run_online_newonly.py --dataset harvard226 --users 226 --items 226 --times 800 --window 50 --density $density --dim 40 --device cuda --batchsize 512
  uv run python run_online_lightnestle.py --dataset harvard226 --users 226 --items 226 --times 800 --window 50 --density $density --dim 20 --device cuda --batchsize 512

  # wsdream
  uv run python run_online_finetune.py --dataset wsdream --users 142 --items 4500 --times 64 --window 6 --density $density --dim 40 --device cuda --batchsize 512
  uv run python run_online_newonly.py --dataset wsdream --users 142 --items 4500 --times 64 --window 6 --density $density --dim 40 --device cuda --batchsize 512
  uv run python run_online_lightnestle.py --dataset wsdream --users 142 --items 4500 --times 64 --window 6 --density $density --dim 20 --device cuda --batchsize 512
done

# --- DSTC (Xie et al. 2018, dynamic variant) ---
for density in 0.02 0.04 0.06 0.08 0.10
do
  uv run python run_online_stc.py --dataset geant --variant dstc --density $density --num-times 10000 --warmup-times 200 --rank 5 --cycles 1 --step-size 0.01 --dynamic-alpha 2.0 --epsilon 1e-6 --max-rank 20 --completion-ridge 1e-3 --seed 2023 --rounds 5 --device cpu --quantile 99 --valid-fraction 0.10
  uv run python run_online_stc.py --dataset abilene --variant dstc --density $density --num-times 48000 --warmup-times 400 --rank 5 --cycles 1 --step-size 0.01 --dynamic-alpha 2.0 --epsilon 1e-6 --max-rank 20 --completion-ridge 1e-3 --seed 2023 --rounds 5 --device cpu --quantile 99 --valid-fraction 0.10
done

for density in 0.01 0.02 0.03 0.04 0.05
do
  uv run python run_online_stc.py --dataset harvard226 --variant dstc --density $density --num-times 800 --warmup-times 100 --rank 5 --cycles 1 --step-size 0.01 --dynamic-alpha 2.0 --epsilon 1e-6 --max-rank 20 --completion-ridge 1e-3 --seed 2023 --rounds 5 --device cpu --quantile 99 --valid-fraction 0.10
  uv run python run_online_stc.py --dataset wsdream --variant dstc --density $density --num-times 64 --warmup-times 18 --rank 5 --cycles 1 --step-size 0.01 --dynamic-alpha 2.0 --epsilon 1e-6 --max-rank 20 --completion-ridge 1e-3 --seed 2023 --rounds 5 --device cpu --quantile 99 --valid-fraction 0.10
done

# --- STF (Ahn et al. 2021) ---
for density in 0.02 0.04 0.06 0.08 0.10
do
  uv run python run_online_stf.py --dataset geant --density $density --num-times 10000 --warmup-times 200 --rank 5 --window 1 --penalty 0.1 --init-iterations 300 --seed 2023 --rounds 5 --device cuda --quantile 99 --valid-fraction 0.10
  uv run python run_online_stf.py --dataset abilene --density $density --num-times 48000 --warmup-times 400 --rank 5 --window 1 --penalty 0.1 --init-iterations 300 --seed 2023 --rounds 5 --device cuda --quantile 99 --valid-fraction 0.10
done

for density in 0.01 0.02 0.03 0.04 0.05
do
  uv run python run_online_stf.py --dataset harvard226 --density $density --num-times 800 --warmup-times 100 --rank 5 --window 1 --penalty 0.1 --init-iterations 300 --seed 2023 --rounds 5 --device cuda --quantile 99 --valid-fraction 0.10
  uv run python run_online_stf.py --dataset wsdream --density $density --num-times 64 --warmup-times 18 --rank 5 --window 1 --penalty 0.1 --init-iterations 300 --seed 2023 --rounds 5 --device cuda --quantile 99 --valid-fraction 0.10
done

# --- NMMF-Stream ---
for density in 0.02 0.04 0.06 0.08 0.10
do
  uv run python run_online_nmmf_stream.py --dataset geant --density $density --num-times 10000 --warmup-times 200 --window 8 --author-epochs 50 --online-steps 1 --latent-dim 36 --hidden-dim 36 --gru-layers 1 --negative-samples 16 --learning-rate 7e-4 --seed 2023 --rounds 5 --device cuda --quantile 99 --valid-fraction 0.10
  uv run python run_online_nmmf_stream.py --dataset abilene --density $density --num-times 48000 --warmup-times 400 --window 8 --author-epochs 50 --online-steps 1 --latent-dim 36 --hidden-dim 36 --gru-layers 1 --negative-samples 16 --learning-rate 7e-4 --seed 2023 --rounds 5 --device cuda --quantile 99 --valid-fraction 0.10
done

for density in 0.01 0.02 0.03 0.04 0.05
do
  uv run python run_online_nmmf_stream.py --dataset harvard226 --density $density --num-times 800 --warmup-times 100 --window 8 --author-epochs 50 --online-steps 1 --latent-dim 36 --hidden-dim 36 --gru-layers 1 --negative-samples 16 --learning-rate 7e-4 --seed 2020 --rounds 5 --device cuda --quantile 99 --valid-fraction 0.10
  uv run python run_online_nmmf_stream.py --dataset wsdream --density $density --num-times 64 --warmup-times 18 --window 8 --author-epochs 50 --online-steps 1 --latent-dim 32 --hidden-dim 32 --gru-layers 1 --negative-samples 16 --learning-rate 7e-4 --seed 2020 --rounds 5 --device cuda --quantile 99 --valid-fraction 0.10
done
