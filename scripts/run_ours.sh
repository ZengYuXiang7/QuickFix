#!/bin/bash
clear
ulimit -s unlimited
ulimit -a

# =======================
# QuickFix (4 datasets)
# =======================

for density in 0.02 0.04 0.06 0.08 0.10
do
  python run_quickfix.py --density $density --dataset geant --num_users 23 --num_servs 23 --num_slots 10000 --rounds 1 --device cuda --model LightRepair-t --rank 30 --batchsize 128 --num_times 200 --num_preds 75 --num_offsets 50
  python run_quickfix.py --density $density --dataset abilene --num_users 12 --num_servs 12 --num_slots 48000 --rounds 1 --device cuda --model LightRepair-t --rank 20 --batchsize 128 --num_times 400 --num_preds 125 --num_offsets 100
done

for density in 0.01 0.02 0.03 0.04 0.05
do
  python run_quickfix.py --density $density --dataset harvard226 --num_users 226 --num_servs 226 --num_slots 800 --rounds 1 --device cuda --model LightRepair-t --rank 50 --batchsize 512 --num_times 100 --num_preds 35 --num_offsets 25
  python run_quickfix.py --density $density --dataset wsdream --num_users 142 --num_servs 4500 --num_slots 64 --rounds 1 --device cuda --model LightRepair-t --rank 40 --batchsize 512 --num_times 18 --num_preds 8 --num_offsets 6
done
