#!/usr/bin/env python3
"""Benchmark all eight Table 5 methods on one fixed CUDA query batch.

Each method returns the same fixed batch of held-out coordinate predictions at
the end of the selected dataset's prediction horizon. Offline methods and the
three baseline online methods time complete prediction. QuickFix times retrieval
through corrected output; its predictor and hidden CUDA-to-CPU transfer run
before the timer. Model/state construction, lazy-layer materialization, memory
append, index training/insertion, online updates, metrics, and file I/O are also
outside the timed region.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.offline import get_model
from modules.online.lightnestle.LightNMMF import LightTC
from modules.online.quickfix.cuda_inference import (
    FaissQuickFixInference,
    RETRIEVAL_CORRECTION_CONTRACT,
    make_fixed_query_batch,
    online_memory_size,
)
from modules.online.quickfix.tensor.quick_fix import QuickFix
from modules.online.stf.model import (
    STFConfig,
    SliceObservations,
    StreamingTensorFactorization,
)


def unfold_cuda(tensor, mode):
    if mode == 2:
        return torch.movedim(tensor, mode, 0).reshape(tensor.shape[mode], -1).T
    return torch.movedim(tensor, mode, 0).reshape(tensor.shape[mode], -1)


def fold_cuda(matrix, mode, shape):
    if mode == 2:
        moved = matrix.T.reshape(shape[mode], shape[0], shape[1])
        return torch.movedim(moved, 0, mode)
    moved_shape = (
        shape[mode],
        *(shape[index] for index in range(3) if index != mode),
    )
    return torch.movedim(matrix.reshape(moved_shape), 0, mode)


class CudaDSTCInference:
    """CUDA float32 implementation of the DSTC current-slice predict path."""

    def __init__(self, observed, rank, ridge, generator):
        self.observed = observed
        self.shape = (*observed.shape, 1)
        self.ridge = ridge
        self.bases = []
        self.unfolded = []
        rows_by_mode = (
            observed.shape[0],
            observed.shape[1],
            observed.numel(),
        )
        for mode, rows in enumerate(rows_by_mode):
            random_basis = torch.randn(
                (rows, rank),
                generator=generator,
                device=observed.device,
            )
            self.bases.append(torch.linalg.qr(random_basis, mode="reduced").Q)
            unfolded = unfold_cuda(observed[:, :, None], mode)
            self.unfolded.append(unfolded)

    def predict(self):
        reconstructions = []
        for mode in range(3):
            basis = self.bases[mode]
            unfolded = self.unfolded[mode]
            observed_mask = (unfolded != 0.0).to(unfolded.dtype)
            normal = torch.einsum(
                "rc,ri,rj->cij",
                observed_mask,
                basis,
                basis,
            )
            normal = normal + self.ridge * torch.eye(
                basis.shape[1],
                device=basis.device,
            )[None, :, :]
            vector = unfolded.T @ basis
            weights = torch.linalg.solve(normal, vector[:, :, None]).squeeze(-1)
            completed = basis @ weights.T
            reconstructions.append(fold_cuda(completed, mode, self.shape))
        prediction = torch.stack(reconstructions).mean(dim=0)[:, :, 0]
        return torch.where(self.observed != 0.0, self.observed, prediction)


def make_shared_workload(args, device, state_generator):
    query_time, query_user, query_item = make_fixed_query_batch(
        args.batch_size,
        args.num_users,
        args.num_items,
        args.quickfix_horizon,
        args.input_seed,
        device,
    )
    query_flat = query_user * args.num_items + query_item
    all_flat = torch.arange(args.num_users * args.num_items, device=device)
    available_mask = torch.ones(
        args.num_users * args.num_items,
        dtype=torch.bool,
        device=device,
    )
    available_mask[query_flat] = False
    available = all_flat[available_mask]
    observed_count = int(args.density * args.num_users * args.num_items)
    selection = torch.randperm(
        available.numel(),
        generator=state_generator,
        device=device,
    )[:observed_count]
    observed_flat = torch.zeros(args.num_users * args.num_items, device=device)
    observed_flat[available[selection]] = torch.rand(
        observed_count,
        generator=state_generator,
        device=device,
    )
    observed = observed_flat.reshape(args.num_users, args.num_items)
    return observed, query_time, query_user, query_item


class OfflineBenchmark:
    def __init__(
        self,
        args,
        method,
        rank,
        window,
        query_time,
        query_user,
        query_item,
        device,
    ):
        torch.manual_seed(args.model_seed)
        torch.cuda.manual_seed_all(args.model_seed)
        model_args = SimpleNamespace(
            model=method,
            device=str(device),
            window=window,
            num_users=args.num_users,
            num_items=args.num_items,
            num_times=args.offline_num_times,
            rank=rank,
            channels=args.offline_channels,
            amp=False,
            eps=0.0,
            lr=args.offline_lr,
        )
        self.model = get_model(model_args).eval()
        self.query_time = query_time
        self.query_user = query_user
        self.query_item = query_item
        with torch.inference_mode():
            self.model(self.query_user, self.query_item, self.query_time)

    def __call__(self):
        return self.model(
            self.query_user,
            self.query_item,
            self.query_time,
        ).reshape(-1)


class DSTCBenchmark:
    def __init__(self, args, observed, query_user, query_item, generator):
        self.model = CudaDSTCInference(
            observed,
            rank=args.dstc_rank,
            ridge=args.dstc_ridge,
            generator=generator,
        )
        self.query_user = query_user
        self.query_item = query_item

    def __call__(self):
        prediction = self.model.predict()
        return prediction[self.query_user, self.query_item]


class STFBenchmark:
    def __init__(self, args, observed, query_user, query_item, generator, device):
        config = STFConfig(
            rank=args.stf_rank,
            window=args.stf_window,
            penalty=args.stf_penalty,
            init_iterations=0,
        )
        self.model = StreamingTensorFactorization(
            args.num_users,
            args.num_items,
            config,
            device,
            args.model_seed,
        )
        self.model.time_factor = torch.randn(
            (args.stf_window + 1, args.stf_rank),
            generator=generator,
            device=device,
        )
        observed_user, observed_item = torch.nonzero(observed, as_tuple=True)
        self.observations = SliceObservations(
            users=observed_user,
            items=observed_item,
            values=observed[observed_user, observed_item],
        )
        self.query_user = query_user
        self.query_item = query_item
        self.window = args.stf_window
        self.rank = args.stf_rank
        self.device = device

    def __call__(self):
        history = self.model.time_factor[-(self.window + 1):].clone()
        future = torch.zeros((self.window, self.rank), device=self.device)
        local_factors = torch.cat((history, future))
        current_factor = self.model._solve_temporal_row(
            self.window,
            self.observations,
            local_factors,
        )
        prediction = (self.model.user_factor * current_factor) @ self.model.item_factor.T
        return prediction[self.query_user, self.query_item]


class LightNestleBenchmark:
    def __init__(self, args, query_time, query_user, query_item, device):
        torch.manual_seed(args.model_seed)
        torch.cuda.manual_seed_all(args.model_seed)
        model_args = SimpleNamespace(
            users=args.num_users,
            items=args.num_items,
            times=args.lightnestle_times,
            dim=args.lightnestle_rank,
            attention=True,
            device=str(device),
        )
        self.model = LightTC(model_args).to(device).eval()
        self.query_time = query_time
        self.query_user = query_user
        self.query_item = query_item

    def __call__(self):
        return self.model(self.query_user, self.query_item, self.query_time)


class QuickFixBenchmark:
    def __init__(
        self,
        args,
        query_time,
        query_user,
        query_item,
        memory_generator,
        device,
    ):
        config = SimpleNamespace(
            num_users=args.num_users,
            num_servs=args.num_items,
            num_times=args.quickfix_window_size,
            rank=args.quickfix_rank,
            window=args.quickfix_local_window,
            num_preds=args.quickfix_horizon,
            num_offsets=args.quickfix_stride,
            extender=1,
            device=str(device),
            lmda=args.quickfix_lambda,
            retrieved_method="mean",
        )
        torch.manual_seed(args.model_seed)
        torch.cuda.manual_seed_all(args.model_seed)
        model = QuickFix(config).eval()
        model.light_tc.setup_cache(select="predict")
        self.inference = FaissQuickFixInference(
            predictor=model.light_tc,
            error_memory=model.online_error_memory,
            query_time=query_time,
            query_user=query_user,
            query_service=query_item,
            memory_size=args.memory_size,
            topk=args.quickfix_topk,
            generator=memory_generator,
        )

    def prepare(self):
        self.inference.prepare()

    def __call__(self):
        return self.inference()


def measure_inference(
    category,
    method,
    implementation,
    method_scope,
    inference,
    args,
    device,
):
    with torch.inference_mode():
        if method == "QuickFix":
            for _ in range(args.warmup):
                inference.prepare()
                torch.cuda.synchronize(device)
                output = inference()
            torch.cuda.synchronize(device)

            latency_ms = np.empty(args.repeats, dtype=np.float64)
            for repeat_index in range(args.repeats):
                inference.prepare()
                torch.cuda.synchronize(device)
                started = time.perf_counter()
                output = inference()
                torch.cuda.synchronize(device)
                latency_ms[repeat_index] = (
                    time.perf_counter() - started
                ) * 1000.0
        else:
            for _ in range(args.warmup):
                output = inference()
            torch.cuda.synchronize(device)

            latency_ms = np.empty(args.repeats, dtype=np.float64)
            for repeat_index in range(args.repeats):
                started = time.perf_counter()
                output = inference()
                torch.cuda.synchronize(device)
                latency_ms[repeat_index] = (time.perf_counter() - started) * 1000.0

    if method == "QuickFix":
        timed_scope = "retrieval_to_corrected_output"
        excluded_scope = (
            "predictor, hidden CUDA-to-CPU transfer, model and state construction, "
            "cache construction, memory append, index training/insertion, updates, "
            "metrics, and file I/O"
        )
    else:
        timed_scope = "complete_prediction_to_output"
        excluded_scope = (
            "model and state construction, lazy-layer materialization, updates, "
            "metrics, and file I/O"
        )

    mean_ms = float(latency_ms.mean())
    return {
        "dataset": args.dataset,
        "category": category,
        "method": method,
        "benchmark_contract": RETRIEVAL_CORRECTION_CONTRACT,
        "implementation": implementation,
        "measurement_unit": "one fixed batch of held-out coordinate predictions for one current slice",
        "method_scope": method_scope,
        "timed_scope": timed_scope,
        "excluded_scope": excluded_scope,
        "timer": "time.perf_counter with torch.cuda.synchronize after every inference call",
        "device": str(output.device),
        "dtype": str(output.dtype),
        "batch_size": args.batch_size,
        "full_slice_entries": args.num_users * args.num_items,
        "warmup_repetitions": args.warmup,
        "measured_repetitions": args.repeats,
        "mean_ms": mean_ms,
        "median_ms": float(np.median(latency_ms)),
        "std_ms": float(latency_ms.std()),
        "p95_ms": float(np.percentile(latency_ms, 95)),
        "min_ms": float(latency_ms.min()),
        "max_ms": float(latency_ms.max()),
        "samples_per_second": args.batch_size * 1000.0 / mean_ms,
        "prediction_checksum": float(output.sum().detach().cpu()),
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=str, default="abilene")
    parser.add_argument("--cuda-device", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=2000)
    parser.add_argument("--model-seed", type=int, default=2023)
    parser.add_argument("--input-seed", type=int, default=2026)
    parser.add_argument("--memory-seed", type=int, default=2027)
    parser.add_argument("--num-users", type=int, default=12)
    parser.add_argument("--num-items", type=int, default=12)
    parser.add_argument("--density", type=float, default=0.02)
    parser.add_argument("--offline-num-times", type=int, default=48_000)
    parser.add_argument("--offline-channels", type=int, default=32)
    parser.add_argument("--offline-lr", type=float, default=1e-3)
    parser.add_argument("--offline-window", type=int, default=-1)
    parser.add_argument("--costco-rank", type=int, default=10)
    parser.add_argument("--ntm-rank", type=int, default=10)
    parser.add_argument("--ntc-rank", type=int, default=10)
    parser.add_argument("--ltp-rank", type=int, default=40)
    parser.add_argument("--ltp-window", type=int, default=48)
    parser.add_argument("--dstc-rank", type=int, default=20)
    parser.add_argument("--dstc-initial-rank", type=int, default=5)
    parser.add_argument("--dstc-ridge", type=float, default=1e-3)
    parser.add_argument("--stf-rank", type=int, default=5)
    parser.add_argument("--stf-window", type=int, default=1)
    parser.add_argument("--stf-penalty", type=float, default=0.1)
    parser.add_argument("--lightnestle-rank", type=int, default=20)
    parser.add_argument("--lightnestle-times", type=int, default=48_000)
    parser.add_argument("--quickfix-rank", type=int, default=20)
    parser.add_argument("--quickfix-window-size", type=int, default=400)
    parser.add_argument("--quickfix-horizon", type=int, default=60)
    parser.add_argument("--quickfix-stride", type=int, default=45)
    parser.add_argument("--quickfix-local-window", type=int, default=12)
    parser.add_argument("--quickfix-topk", type=int, default=6)
    parser.add_argument("--quickfix-lambda", type=float, default=0.8)
    parser.add_argument(
        "--memory-size",
        type=int,
        default=None,
        help=(
            "QuickFix retrieval items; defaults to the full batches observed "
            "across the prediction horizon"
        ),
    )
    parser.add_argument("--lsh-bits", type=int, default=64)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/cuda_inference_speed_abilene.json"),
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.memory_size is None:
        args.memory_size = online_memory_size(
            args.density,
            args.quickfix_horizon,
            args.num_users,
            args.num_items,
            args.batch_size,
        )

    torch.cuda.set_device(args.cuda_device)
    device = torch.device(f"cuda:{args.cuda_device}")
    torch.manual_seed(args.model_seed)
    torch.cuda.manual_seed_all(args.model_seed)
    torch.backends.cudnn.benchmark = True
    state_generator = torch.Generator(device=device)
    state_generator.manual_seed(args.model_seed)
    memory_generator = torch.Generator(device=device)
    memory_generator.manual_seed(args.memory_seed)
    torch.set_float32_matmul_precision("highest")

    observed, query_time, query_user, query_item = make_shared_workload(
        args,
        device,
        state_generator,
    )
    benchmarks = [
        (
            "Offline",
            "CoSTCo",
            "project CoSTCo eager CUDA forward",
            "one forward pass over the shared coordinate batch",
            OfflineBenchmark(
                args,
                "CoSTCo",
                args.costco_rank,
                args.offline_window,
                query_time,
                query_user,
                query_item,
                device,
            ),
        ),
        (
            "Offline",
            "NTM",
            "project NTM eager CUDA forward",
            "one forward pass over the shared coordinate batch",
            OfflineBenchmark(
                args,
                "NTM",
                args.ntm_rank,
                args.offline_window,
                query_time,
                query_user,
                query_item,
                device,
            ),
        ),
        (
            "Offline",
            "NTC",
            "project NTC eager CUDA forward",
            "one forward pass over the shared coordinate batch",
            OfflineBenchmark(
                args,
                "NTC",
                args.ntc_rank,
                args.offline_window,
                query_time,
                query_user,
                query_item,
                device,
            ),
        ),
        (
            "Offline",
            "LTP",
            "project LTP eager CUDA forward",
            (
                "48-slot temporal encoding and one forward pass over the "
                "shared coordinate batch"
            ),
            OfflineBenchmark(
                args,
                "LTP",
                args.ltp_rank,
                args.ltp_window,
                query_time,
                query_user,
                query_item,
                device,
            ),
        ),
        (
            "Online",
            "DSTC",
            "CUDA float32 port of SequentialTensorCompletion.predict",
            (
                f"complete the full {args.num_users}x{args.num_items} current "
                "slice, then gather the shared queries"
            ),
            DSTCBenchmark(args, observed, query_user, query_item, state_generator),
        ),
        (
            "Online",
            "STF",
            "project STF CUDA infer_current and factorized prediction",
            (
                "infer the current temporal factor, reconstruct the full "
                "current slice, then gather the shared queries"
            ),
            STFBenchmark(
                args,
                observed,
                query_user,
                query_item,
                state_generator,
                device,
            ),
        ),
        (
            "Online",
            "LightNestle",
            "project LightNestle eager CUDA forward",
            "one forward pass over the shared coordinate batch",
            LightNestleBenchmark(args, query_time, query_user, query_item, device),
        ),
        (
            "Online",
            "QuickFix",
            (
                "project production CPU FAISS IndexBinaryHNSW search over "
                "IndexLSH codes plus CUDA correction"
            ),
            (
                "FAISS query encoding and top-k retrieval, distance-threshold "
                "selection, vectorized NumPy Mean aggregation, CPU-to-CUDA "
                "transfer, and final error correction"
            ),
            QuickFixBenchmark(
                args,
                query_time,
                query_user,
                query_item,
                memory_generator,
                device,
            ),
        ),
    ]

    records = []
    for category, method, implementation, scope, inference in benchmarks:
        record = measure_inference(
            category,
            method,
            implementation,
            scope,
            inference,
            args,
            device,
        )
        record["gpu"] = torch.cuda.get_device_name(device)
        record["torch_version"] = torch.__version__
        record["cuda_version"] = torch.version.cuda
        record["model_seed"] = args.model_seed
        record["input_seed"] = args.input_seed
        record["memory_seed"] = args.memory_seed
        record["density"] = args.density
        record["observed_entries"] = int(torch.count_nonzero(observed).item())
        record["model_state"] = "fixed-seed random parameters; no checkpoint or training in benchmark"
        record["rank"] = {
            "CoSTCo": args.costco_rank,
            "NTM": args.ntm_rank,
            "NTC": args.ntc_rank,
            "LTP": args.ltp_rank,
            "DSTC": args.dstc_rank,
            "STF": args.stf_rank,
            "LightNestle": args.lightnestle_rank,
            "QuickFix": args.quickfix_rank,
        }[method]
        if category == "Offline":
            record["config_source"] = (
                f"scripts/run_offline_baselines.sh {args.dataset.upper()} configuration"
            )
        elif method == "QuickFix":
            record["config_source"] = (
                f"scripts/run_ours.sh {args.dataset.upper()} configuration"
            )
        else:
            record["config_source"] = (
                f"scripts/run_online_baselines.sh {args.dataset.upper()} configuration"
            )
        record["memory_size"] = args.memory_size if method == "QuickFix" else 0
        record["query_time_index"] = int(query_time[0].item())
        record["unique_coordinate_count"] = int(
            torch.unique(query_user * args.num_items + query_item).numel()
        )
        if method == "LTP":
            record["temporal_window"] = args.ltp_window
        if method == "DSTC":
            record["initial_rank"] = args.dstc_initial_rank
            record["effective_rank"] = args.dstc_rank
        if method == "QuickFix":
            record["topk"] = args.quickfix_topk
            record["lambda"] = args.quickfix_lambda
            record["lsh_bits"] = args.lsh_bits
            record["retrieval"] = (
                "CPU FAISS IndexBinaryHNSW search over IndexLSH codes"
            )
            record["aggregation"] = "vectorized NumPy mean"
        records.append(record)
        print(
            f"{category:7s} {method:11s} mean={record['mean_ms']:.4f} ms "
            f"median={record['median_ms']:.4f} ms",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(f"results={args.output}", flush=True)


if __name__ == "__main__":
    main()
