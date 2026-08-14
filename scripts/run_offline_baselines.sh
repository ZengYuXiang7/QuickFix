#!/bin/bash
clear
ulimit -s unlimited
ulimit -a

# 定义变量
device='cuda'
rounds=5 epochs=100
lr=0.001
bs=256
for density in 0.02 0.04 0.06 0.08 0.10
do
    bs=1024
    uv run python run_offline_ntc.py --density $density --dataset abilene --num_users 12 --num_items 12 --num_times 48000 --rounds $rounds --epochs $epochs --model NTC       --rank 10 --window -1 --bs $bs --lr $lr --device $device
    uv run python run_offline_ntc.py --density $density --dataset abilene --num_users 12 --num_items 12 --num_times 48000 --rounds $rounds --epochs $epochs --model NTM       --rank 10 --window -1 --bs $bs --lr $lr --device $device
    uv run python run_offline_ntc.py --density $density --dataset abilene --num_users 12 --num_items 12 --num_times 48000 --rounds $rounds --epochs $epochs --model CoSTCo    --rank 10 --window -1 --bs $bs --lr $lr --device $device
    uv run python run_offline_ntc.py --density $density --dataset abilene --num_users 12 --num_items 12 --num_times 48000 --rounds $rounds --epochs $epochs --model LTP       --rank 40 --window 48 --bs $bs --lr $lr --device $device

    uv run python run_offline_ntc.py --density $density --dataset geant --num_users 23 --num_items 23 --num_times 10000 --rounds $rounds --epochs $epochs --model NTC         --rank 10 --window -1 --bs $bs --lr $lr --device $device
    uv run python run_offline_ntc.py --density $density --dataset geant --num_users 23 --num_items 23 --num_times 10000 --rounds $rounds --epochs $epochs --model NTM         --rank 10 --window -1 --bs $bs --lr $lr --device $device
    uv run python run_offline_ntc.py --density $density --dataset geant --num_users 23 --num_items 23 --num_times 10000 --rounds $rounds --epochs $epochs --model CoSTCo      --rank 10 --window -1 --bs $bs --lr $lr --device $device
    uv run python run_offline_ntc.py --density $density --dataset geant --num_users 23 --num_items 23 --num_times 10000 --rounds $rounds --epochs $epochs --model LTP         --rank 40 --window 48 --bs $bs --lr $lr --device $device
done

for density in 0.01 0.02 0.03 0.04 0.05
do
    bs=4096
    uv run python run_offline_ntc.py --density $density --dataset harvard226 --num_users 226 --num_items 226 --num_times 800 --rounds $rounds --epochs $epochs --model NTC    --rank 10 --window -1 --bs $bs --lr $lr --device $device
    uv run python run_offline_ntc.py --density $density --dataset harvard226 --num_users 226 --num_items 226 --num_times 800 --rounds $rounds --epochs $epochs --model NTM    --rank 10 --window -1 --bs $bs --lr $lr --device $device
    uv run python run_offline_ntc.py --density $density --dataset harvard226 --num_users 226 --num_items 226 --num_times 800 --rounds $rounds --epochs $epochs --model CoSTCo --rank 10 --window -1 --bs $bs --lr $lr --device $device
    uv run python run_offline_ntc.py --density $density --dataset harvard226 --num_users 226 --num_items 226 --num_times 800 --rounds $rounds --epochs $epochs --model LTP    --rank 40 --window 48 --bs $bs --lr $lr --device $device

    uv run python run_offline_ntc.py --density $density --dataset wsdream --num_users 142 --num_items 4500 --num_times 64 --rounds $rounds --epochs $epochs --model NTC       --rank 10 --window -1 --bs $bs --lr $lr --device $device
    uv run python run_offline_ntc.py --density $density --dataset wsdream --num_users 142 --num_items 4500 --num_times 64 --rounds $rounds --epochs $epochs --model NTM       --rank 10 --window -1 --bs $bs --lr $lr --device $device
    uv run python run_offline_ntc.py --density $density --dataset wsdream --num_users 142 --num_items 4500 --num_times 64 --rounds $rounds --epochs $epochs --model CoSTCo    --rank 10 --window -1 --bs $bs --lr $lr --device $device
    uv run python run_offline_ntc.py --density $density --dataset wsdream --num_users 142 --num_items 4500 --num_times 64 --rounds $rounds --epochs $epochs --model LTP       --rank 40 --window 48 --bs $bs --lr $lr --device $device
done
