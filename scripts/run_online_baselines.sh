#!/bin/bash
clear
ulimit -s unlimited
ulimit -a

# =======================
# Baselines (4 datasets)
# =======================

for density in 0.02 0.04 0.06 0.08 0.10
do
  # geant
  python train_finetune.py --dataset geant --users 23 --items 23 --times 10000 --window 50 --density $density --dim 40 --device cuda --batchsize 128
  python train_newonly.py --dataset geant --users 23 --items 23 --times 10000 --window 50 --density $density --dim 40 --device cuda --batchsize 128
  python train_lightnestle.py --dataset geant --users 23 --items 23 --times 10000 --window 50 --density $density --dim 20 --device cuda --batchsize 128

  # abilene
  python train_finetune.py --dataset abilene --users 12 --items 12 --times 48000 --window 50 --density $density --dim 40 --device cuda --batchsize 128
  python train_newonly.py --dataset abilene --users 12 --items 12 --times 48000 --window 50 --density $density --dim 40 --device cuda --batchsize 128
  python train_lightnestle.py --dataset abilene --users 12 --items 12 --times 48000 --window 50 --density $density --dim 20 --device cuda --batchsize 128
done

for density in 0.01 0.02 0.03 0.04 0.05
do
  # harvard226
  python train_finetune.py --dataset harvard226 --users 226 --items 226 --times 800 --window 50 --density $density --dim 40 --device cuda --batchsize 512
  python train_newonly.py --dataset harvard226 --users 226 --items 226 --times 800 --window 50 --density $density --dim 40 --device cuda --batchsize 512
  python train_lightnestle.py --dataset harvard226 --users 226 --items 226 --times 800 --window 50 --density $density --dim 20 --device cuda --batchsize 512

  # wsdream
  python train_finetune.py --dataset wsdream --users 142 --items 4500 --times 64 --window 6 --density $density --dim 40 --device cuda --batchsize 512
  python train_newonly.py --dataset wsdream --users 142 --items 4500 --times 64 --window 6 --density $density --dim 40 --device cuda --batchsize 512
  python train_lightnestle.py --dataset wsdream --users 142 --items 4500 --times 64 --window 6 --density $density --dim 20 --device cuda --batchsize 512
done
