#!/bin/bash
clear
ulimit -s unlimited
ulimit -a
set -e
rounds=5

# =======================
# QuickFix (5 densities per dataset; fixed per-dataset best configuration)
# =======================

# GEANT: K3, lambda=0.73, preds=30, offs=20 at every density
# Abilene: K6, lambda=0.82, preds=60, offs=45 at every density
for density in 0.02 0.04 0.06 0.08 0.10
do
  uv run python run_ours_quickfix.py --density $density --dataset geant --num_users 23 --num_servs 23 --num_slots 10000 --rounds $rounds --device cuda --model QuickFix-t --rank 3 --lmda 0.73 --batchsize 128 --num_times 200 --num_preds 30 --num_offsets 20
  uv run python run_ours_quickfix.py --density $density --dataset abilene --num_users 12 --num_servs 12 --num_slots 48000 --rounds $rounds --device cuda --model QuickFix-t --rank 6 --lmda 0.82 --batchsize 128 --num_times 400 --num_preds 60 --num_offsets 45
done

# Harvard226: K28, lambda=0.39, preds=15, offs=25 at every density
# WSDREAM: K29, lambda=0.59, preds=9, offs=6 at every density
for density in 0.01 0.02 0.03 0.04 0.05
do
  uv run python run_ours_quickfix.py --density $density --dataset harvard226 --num_users 226 --num_servs 226 --num_slots 800 --rounds $rounds --device cuda --model QuickFix-t --rank 28 --lmda 0.39 --batchsize 512 --num_times 100 --num_preds 15 --num_offsets 25
  uv run python run_ours_quickfix.py --density $density --dataset wsdream --num_users 142 --num_servs 4500 --num_slots 64 --rounds $rounds --device cuda --model QuickFix-t --rank 29 --lmda 0.59 --batchsize 512 --num_times 18 --num_preds 9 --num_offsets 6
done
