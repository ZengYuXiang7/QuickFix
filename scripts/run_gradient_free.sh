#!/bin/bash
clear
ulimit -s unlimited
ulimit -a
set -e

device='cuda'
rank=10

uv run python run_gradient_free.py --methods interp knn l-knn r-knn --rank $rank --knn-k 3 --latent-k 10 --interp-method cubic --interp-window 60 --device $device
