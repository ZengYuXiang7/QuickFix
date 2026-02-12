# coding : utf-8
# Author : yuxiang Zeng
import argparse
from time import time

import numpy as np
import torch

from modules.online.quickfix.memory.hnsw_memory import IndexHamHNSWErrorCompensation


def log_results_to_file(file_path, mode, base_num, query_num, avg_insert_time, avg_search_time, avg_single_add_time, method):
    with open(file_path, mode) as f:
        f.write(
            f"{method} Base: {base_num}, Query: {query_num}, "
            f"Insert time: {avg_insert_time:.6f}, "
            f"Search time: {avg_search_time:.6f}\n"
            f"Single add time: {avg_single_add_time:.6f}\n"
        )
    print(
        f"{method} Base: {base_num}, Query: {query_num}, "
        f"Insert time: {avg_insert_time:.6f}, "
        f"Search time: {avg_search_time:.6f}, "
        f"Single add time: {avg_single_add_time:.6f}"
    )


def search_speed(config, times=50):
    file_path = "results_log.txt"
    mode = "a"

    rank = config.rank  # 用配置，不写死
    base_sizes = [10 ** 2, 10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6]
    query_sizes = [128]

    for base_num in base_sizes:
        insert_time = []
        single_add_time = []

        for _ in range(times):
            memory = IndexHamHNSWErrorCompensation(config)

            base = torch.randn((base_num, rank)).cpu().numpy()
            t1 = time()
            memory.index.add(base)
            t2 = time()
            insert_time.append(t2 - t1)

            # 你注释写 single sample，但这里是 1000 条；保留原逻辑
            single_sample = torch.randn((1000, rank)).cpu().numpy()
            t1 = time()
            memory.index.add(single_sample)
            t2 = time()
            single_add_time.append(t2 - t1)

        avg_insert_time = np.mean(insert_time)
        avg_single_add_time = np.mean(single_add_time)

        for query_num in query_sizes:
            search_time = []
            memory = IndexHamHNSWErrorCompensation(config)

            # 给 search 前先加一些数据，避免空索引不稳定
            warmup_base = torch.randn((base_num, rank)).cpu().numpy()
            memory.index.add(warmup_base)

            for _ in range(times):
                query = torch.randn((query_num, rank)).cpu().numpy()
                t1 = time()
                _dists, _ids = memory.index.search(query, 200)
                t2 = time()
                search_time.append(t2 - t1)

            avg_search_time = np.mean(search_time)

            log_results_to_file(
                file_path=file_path,
                mode=mode,
                base_num=base_num,
                query_num=query_num,
                avg_insert_time=avg_insert_time,
                avg_search_time=avg_search_time,
                avg_single_add_time=avg_single_add_time,
                method="HNSW"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # ---- Minimal safe args for IndexHamHNSWErrorCompensation + this script ----
    parser.add_argument("--topk", type=int, default=1)
    parser.add_argument("--lmda", type=float, default=0.73)
    parser.add_argument("--rank", type=int, default=30)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--extender", type=int, default=1)

    config = parser.parse_args()
    search_speed(config)