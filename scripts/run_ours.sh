#!/bin/bash
clear
ulimit -s unlimited
ulimit -a
set -e
rounds=5
window=12
warmup_stages=4
epochs=50
patience=5

for density in 0.02 0.04 0.06 0.08 0.10
do
  uv run python run_ours_quickfix.py --density $density --dataset abilene --num_users 12 --num_servs 12 --num_slots 48000 --rounds $rounds --device cuda --model QuickFix-t --rank 20 --topk 6 --lmda 0.8 --batchsize 128 --num_times 400 --num_preds 60 --num_offsets 45 --window $window --warmup_stages $warmup_stages --tc_epochs $epochs --tf_epochs $epochs --pt_epochs $epochs --patience $patience
  uv run python run_ours_quickfix.py --density $density --dataset geant --num_users 23 --num_servs 23 --num_slots 10000 --rounds $rounds --device cuda --model QuickFix-t --rank 30 --topk 3 --lmda 0.7 --batchsize 128 --num_times 200 --num_preds 30 --num_offsets 20 --window $window --warmup_stages $warmup_stages --tc_epochs $epochs --tf_epochs $epochs --pt_epochs $epochs --patience $patience
done

for density in 0.01 0.02 0.03 0.04 0.05
do
  uv run python run_ours_quickfix.py --density $density --dataset harvard226 --num_users 226 --num_servs 226 --num_slots 800 --rounds $rounds --device cuda --model QuickFix-t --rank 50 --topk 28 --lmda 0.4 --batchsize 512 --num_times 100 --num_preds 25 --num_offsets 15 --window $window --warmup_stages $warmup_stages --tc_epochs $epochs --tf_epochs $epochs --pt_epochs $epochs --patience $patience
  uv run python run_ours_quickfix.py --density $density --dataset wsdream --num_users 142 --num_servs 4500 --num_slots 64 --rounds $rounds --device cuda --model QuickFix-t --rank 40 --topk 29 --lmda 0.6 --batchsize 512 --num_times 18 --num_preds 9 --num_offsets 6 --window $window --warmup_stages $warmup_stages --tc_epochs $epochs --tf_epochs $epochs --pt_epochs $epochs --patience $patience
done
