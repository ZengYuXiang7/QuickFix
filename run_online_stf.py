#!/usr/bin/env python3
"""Run STF under QuickFix's strict predict-before-update online protocol."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from utils.reproduction_protocol import (
    SCENARIOS,
    ErrorTotals,
    load_normalized_tensor,
    per_slice_metrics,
    resolve_output_dir,
    resolve_round_group_dir,
    set_seed,
    split_coordinates,
    state_to_cpu,
    validate_output_dir,
    write_json,
    write_round_summary,
)
from modules.online.stf.model import STFConfig, StreamingTensorFactorization


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(SCENARIOS), default="geant")
    parser.add_argument("--density", type=float, default=None)
    parser.add_argument("--num-times", type=int, default=0)
    parser.add_argument("--warmup-times", type=int, default=0)
    parser.add_argument("--rank", type=int, default=5)
    parser.add_argument("--window", type=int, default=1)
    parser.add_argument(
        "--penalty",
        type=float,
        default=0.1,
        help="STF regularization penalty; 0.1 is the paper's Beijing setting and the QuickFix default.",
    )
    parser.add_argument("--init-iterations", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument(
        "--rounds",
        type=int,
        default=1,
        help="Run consecutive seeds seed, seed+1, ...; every round keeps its own artifacts.",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--quantile", type=int, default=99)
    parser.add_argument("--valid-fraction", type=float, default=0.10)
    parser.add_argument("--report-every", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def resolve_config(args: argparse.Namespace) -> tuple[float, int, int]:
    scenario = SCENARIOS[args.dataset]
    density = scenario.density if args.density is None else args.density
    num_times = scenario.num_slots if args.num_times == 0 else args.num_times
    warmup_times = scenario.warmup_times if args.warmup_times == 0 else args.warmup_times
    if args.debug:
        num_times = min(num_times, 32)
        warmup_times = min(20, num_times - 1)
        args.init_iterations = min(args.init_iterations, 2)
        args.report_every = 1
    return density, num_times, warmup_times


def run_one(
    args: argparse.Namespace,
    *,
    seed: int,
    output_dir: Path,
    density: float,
    num_times: int,
    warmup_times: int,
) -> dict[str, Any]:
    set_seed(seed)
    device = torch.device(args.device)
    validate_output_dir(output_dir)

    data = load_normalized_tensor(args.dataset, num_times=num_times, quantile=args.quantile)
    split, audit = split_coordinates(
        data,
        density=density,
        valid_fraction=args.valid_fraction,
        seed=seed,
    )
    del data

    config = STFConfig(
        rank=args.rank,
        window=args.window,
        penalty=args.penalty,
        init_iterations=args.init_iterations,
    )
    model = StreamingTensorFactorization(
        split.train.shape[1], split.train.shape[2], config, device, seed
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "split_audit.json", audit)

    started = time.perf_counter()
    initial = model.fit_initial(split.train[:warmup_times])
    print(
        f"[warmup-summary] model=STF dataset={args.dataset} times={warmup_times} "
        f"iterations={initial['iterations']} train_NRE={initial['train_NRE']:.8f}",
        flush=True,
    )

    valid_totals = ErrorTotals()
    test_totals = ErrorTotals()
    online_start = time.perf_counter()
    online_count = num_times - warmup_times
    last_update: dict[str, Any]
    with (output_dir / "per_slice.jsonl").open("w", encoding="utf-8") as handle:
        for time_index in range(warmup_times, num_times):
            current_train = split.train[time_index]
            current_factor = model.infer_current(current_train)
            prediction = model.predict(current_factor)
            valid_totals.add(prediction, split.valid[time_index])
            test_totals.add(prediction, split.test[time_index])
            last_update = model.update(current_train, current_factor)
            item = {
                "time_index": time_index,
                "train_count": int(np.count_nonzero(current_train)),
                "valid": per_slice_metrics(prediction, split.valid[time_index]),
                "test": per_slice_metrics(prediction, split.test[time_index]),
                "update": last_update,
            }
            handle.write(json.dumps(item, sort_keys=True) + "\n")

            done = time_index - warmup_times + 1
            if done % args.report_every == 0 or done == online_count:
                elapsed = time.perf_counter() - online_start
                progress = test_totals.metrics()
                test_nmae = f"{progress['NMAE']:.8f}"
                test_nrmse = f"{progress['NRMSE']:.8f}"
                print(
                    f"[online-progress] model=STF dataset={args.dataset} "
                    f"time={time_index}/{num_times - 1} slices={done}/{online_count} "
                    f"test_NMAE={test_nmae} test_NRMSE={test_nrmse} elapsed_s={elapsed:.1f}",
                    flush=True,
                )

    result: dict[str, Any] = {
        "protocol": {
            "name": "project-mask-strict-causal-current-slice-completion",
            "prediction_order": "infer current temporal factor and score held-out coordinates before shared/recent factor update",
            "input": "current partial train slice plus factors learned from slices <= t-1",
            "optimization_data": "train coordinates only",
            "validation_or_test_used_for_optimization": False,
            "official_differences": [
                "official code evaluates after online_update; this adapter evaluates before it",
                "paper assigns validation to early stopping; this adapter keeps validation out of fitting and runs fixed initialization iterations",
            ],
        },
        "sampling": {
            "source": "QuickFix datasets/*.npy with the NMMF global coordinate split",
            "normalization": (
                f"clip at q{args.quantile} and divide by that threshold over all selected "
                "slices at startup; exposure is causal but normalization is not fully online"
            ),
            "train_rule": "floor(num_times * num_users * num_items * density) globally permuted nonzero coordinates",
            "valid_rule": "floor(num_times * num_users * num_items * valid_fraction) subsequent globally permuted nonzero coordinates",
            "test_rule": "all remaining nonzero coordinates",
            "per_slice_rule": "no fixed per-slice quota",
        },
        "provenance": {
            "implementation": "independent adapter checked against author source",
            "author_repository": "https://github.com/snudatalab/STF",
            "author_commit": "5e4d8bf8e09bf0531eecbf220738c1ec44dba714",
            "author_license": "no standard license; source headers permit research evaluation",
            "parameter_discrepancy": "paper states penalty 0.1 for Beijing; audited source sets 0.01",
            "quickfix_default": "penalty 0.1 is the paper's Beijing value and remained stable under QuickFix sparsity",
            "current_factor_initialization": "copy the latest temporal factor inside the source default branch's local history-and-zero-padded attention window",
            "factor_initialization": "seeded Gaussian factors per round; author gen_random instead resets NumPy RANDOM=1 on every call",
            "initialization_validation": "audited source computes validation NRE but its stop counter is never incremented; adapter never reads validation during fitting",
            "source_zero_threshold": 1e-6,
            "evaluation_metrics": "QuickFix NMAE and NRMSE for NMMF comparability; the paper reports NRE",
        },
        "config": {
            **{key: value for key, value in vars(args).items() if key != "output_dir"},
            "seed": seed,
            "output_dir": str(output_dir),
            "density": density,
            "num_times": num_times,
            "num_users": int(split.train.shape[1]),
            "num_items": int(split.train.shape[2]),
            "warmup_times": warmup_times,
            "split_id": split.split_id,
            "device": str(device),
            "train_count": split.train_count,
            "valid_count": split.valid_count,
            "test_count": split.test_count,
            "checkpoint_supports_online_continuation": True,
        },
        "valid": valid_totals.metrics(),
        "test": test_totals.metrics(),
        "last_update": last_update,
        "elapsed_s": time.perf_counter() - started,
        "output_dir": str(output_dir),
    }
    write_json(output_dir / "metrics.json", result)
    torch.save(state_to_cpu(model.state_dict()), output_dir / "final_model.pt")
    print(
        f"[online-summary] model=STF dataset={args.dataset} density={density:g} seed={seed} "
        f"test_NMAE={result['test']['NMAE']:.4f} test_NRMSE={result['test']['NRMSE']:.4f} "
        f"test_points={result['test']['count']} output_dir={output_dir}",
        flush=True,
    )
    return result


def main() -> None:
    args = parse_args()
    density, num_times, warmup_times = resolve_config(args)
    seeds = [args.seed + round_index for round_index in range(args.rounds)]

    if args.rounds == 1:
        output_dir = resolve_output_dir(
            "STF",
            args.dataset,
            density,
            seeds[0],
            args.output_dir,
        )
        run_one(
            args,
            seed=seeds[0],
            output_dir=output_dir,
            density=density,
            num_times=num_times,
            warmup_times=warmup_times,
        )
        return

    group_dir = resolve_round_group_dir(
        "STF",
        args.dataset,
        density,
        seeds,
        args.output_dir,
    )
    validate_output_dir(group_dir)
    group_dir.mkdir(parents=True, exist_ok=True)
    results = [
        run_one(
            args,
            seed=seed,
            output_dir=group_dir / f"round_{round_index}_seed_{seed}",
            density=density,
            num_times=num_times,
            warmup_times=warmup_times,
        )
        for round_index, seed in enumerate(seeds, start=1)
    ]
    write_round_summary(
        group_dir,
        model_name="STF",
        dataset=args.dataset,
        density=density,
        seeds=seeds,
        results=results,
    )


if __name__ == "__main__":
    main()
