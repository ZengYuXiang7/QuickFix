#!/usr/bin/env python3
"""Run NMMF-Stream with QuickFix's strict online evaluation protocol.

QuickFix owns the global train/valid/test sampling mask.  The author model only
receives the partially observed train stream: held-out validation and test
values are scored before the current slice is used for an online update.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from modules.online.nmmf_stream import NMMFStreamOnline, state_dict_to_cpu


PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Scenario:
    density: float
    num_slots: int
    warmup_times: int


SCENARIOS: dict[str, Scenario] = {
    "abilene": Scenario(density=0.02, num_slots=48_000, warmup_times=400),
    "geant": Scenario(density=0.02, num_slots=10_000, warmup_times=200),
    "harvard226": Scenario(density=0.01, num_slots=800, warmup_times=100),
    "wsdream": Scenario(density=0.01, num_slots=64, warmup_times=18),
}


@dataclass
class TensorSplit:
    train: np.ndarray
    valid: np.ndarray
    test: np.ndarray
    train_count: int
    valid_count: int
    test_count: int
    split_id: str


@dataclass
class ErrorTotals:
    count: int = 0
    abs_error: float = 0.0
    squared_error: float = 0.0
    abs_true: float = 0.0
    squared_true: float = 0.0

    def add(self, prediction: np.ndarray, target: np.ndarray) -> None:
        mask = target != 0.0
        predicted = prediction[mask].astype(np.float64, copy=False)
        observed = target[mask].astype(np.float64, copy=False)
        error = predicted - observed
        self.count += int(observed.size)
        self.abs_error += float(np.abs(error).sum())
        self.squared_error += float(np.square(error).sum())
        self.abs_true += float(np.abs(observed).sum())
        self.squared_true += float(np.square(observed).sum())

    def metrics(self, split_name: str) -> dict[str, float | int]:
        return {
            "count": self.count,
            "NMAE": self.abs_error / self.abs_true,
            "NRMSE": float(np.sqrt(self.squared_error / self.squared_true)),
        }

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(SCENARIOS), default="geant")
    parser.add_argument(
        "--density",
        type=float,
        default=None,
        help="Defaults to the fixed four-scenario density; only use an explicit value for a new run.",
    )
    parser.add_argument(
        "--num-times",
        type=int,
        default=0,
        help="Defaults to the corresponding main-experiment num_slots.",
    )
    parser.add_argument(
        "--warmup-times",
        type=int,
        default=0,
        help="Defaults to the corresponding main-experiment history length.",
    )
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--author-epochs", type=int, default=50)
    parser.add_argument(
        "--online-steps",
        type=int,
        default=1,
        help="Legal author updates after each newly arrived slice; 1 is the strict online setting.",
    )
    parser.add_argument("--latent-dim", type=int, default=36)
    parser.add_argument("--hidden-dim", type=int, default=36)
    parser.add_argument("--gru-layers", type=int, default=1)
    parser.add_argument("--negative-samples", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=7e-4)
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument(
        "--rounds",
        type=int,
        default=1,
        help="Run with seeds seed, seed+1, ...; when > 1 prints mean±std across rounds "
        "and writes a summary json under results/NMMFStreamOnline.",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--quantile", type=int, default=99)
    parser.add_argument("--valid-fraction", type=float, default=0.10)
    parser.add_argument("--report-every", type=int, default=100)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Must be empty or absent. Defaults to a timestamped directory under results/NMMFStreamOnline.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Use at most 32 slices, two warmup epochs, and per-slice progress.",
    )
    return parser.parse_args()


def load_normalized_tensor(
    dataset: str,
    *,
    num_times: int,
    quantile: int,
) -> np.ndarray:
    path = PROJECT_ROOT / "datasets" / f"{dataset}.npy"
    raw = np.load(path, mmap_mode="r")
    if dataset == "wsdream":
        # WS-DREAM is [2, U, I, T]; the response-time channel is raw[0].
        selected = raw[0, :, :, :num_times].transpose(2, 0, 1)
    else:
        selected = raw[:num_times]

    data = np.array(selected, copy=True)
    threshold = float(np.percentile(data, quantile))
    data[data > threshold] = threshold
    data /= threshold
    return data.astype(np.float32)


def split_coordinates(
    data: np.ndarray,
    *,
    density: float,
    valid_fraction: float,
    seed: int,
) -> tuple[TensorSplit, dict[str, Any]]:
    nonzero = np.vstack(data.nonzero()).T
    tensor_size = int(np.prod(data.shape))
    train_size = int(tensor_size * density)
    valid_size = int(tensor_size * valid_fraction)

    generator = np.random.RandomState(seed)
    nonzero = nonzero[generator.permutation(len(nonzero))]
    train_index = nonzero[:train_size]
    valid_index = nonzero[train_size:train_size + valid_size]
    test_index = nonzero[train_size + valid_size:]

    train = np.zeros(data.shape, dtype=np.float32)
    valid = np.zeros(data.shape, dtype=np.float32)
    test = np.zeros(data.shape, dtype=np.float32)
    train[tuple(train_index.T)] = data[tuple(train_index.T)]
    valid[tuple(valid_index.T)] = data[tuple(valid_index.T)]
    test[tuple(test_index.T)] = data[tuple(test_index.T)]

    # Build-time audit: the split artifact must be pairwise disjoint and
    # cover every normalized coordinate exactly once.
    for time_index in range(data.shape[0]):
        train_mask = train[time_index] != 0.0
        valid_mask = valid[time_index] != 0.0
        test_mask = test[time_index] != 0.0
        if np.any(train_mask & valid_mask):
            raise AssertionError(f"train/valid overlap at time {time_index}")
        if np.any(train_mask & test_mask):
            raise AssertionError(f"train/test overlap at time {time_index}")
        if np.any(valid_mask & test_mask):
            raise AssertionError(f"valid/test overlap at time {time_index}")

    split_id = split_digest(train, valid, test)
    split = TensorSplit(
        train=train,
        valid=valid,
        test=test,
        train_count=int(np.count_nonzero(train)),
        valid_count=int(np.count_nonzero(valid)),
        test_count=int(np.count_nonzero(test)),
        split_id=split_id,
    )
    normalized_count = int(np.count_nonzero(data))
    assigned_count = split.train_count + split.valid_count + split.test_count
    if assigned_count != normalized_count:
        raise AssertionError(
            f"split lost coordinates: assigned={assigned_count}, nonzero={normalized_count}"
        )
    audit: dict[str, Any] = {
        "shape": list(data.shape),
        "normalized_nonzero_count": normalized_count,
        "train_count": split.train_count,
        "valid_count": split.valid_count,
        "test_count": split.test_count,
        "all_coordinates_assigned_once": True,
        "pairwise_disjoint": True,
        "split_id_sha256": split_id,
    }
    return split, audit


def split_digest(train: np.ndarray, valid: np.ndarray, test: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray(train.shape, dtype=np.int64).tobytes())
    for name, tensor in (("train", train), ("valid", valid), ("test", test)):
        digest.update(name.encode("ascii"))
        for time_index in range(tensor.shape[0]):
            packed = np.packbits((tensor[time_index] != 0.0).reshape(-1))
            digest.update(packed.tobytes())
    return digest.hexdigest()


def resolve_output_dir(args: argparse.Namespace, density: float, seed: int) -> Path:
    if args.output_dir is not None:
        return args.output_dir.expanduser().resolve()
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    density_label = f"{density:g}".replace(".", "p")
    run_name = f"{timestamp}_{args.dataset}_d{density_label}_seed{seed}"
    dest = PROJECT_ROOT / "results" / "NMMFStreamOnline" / args.dataset / run_name
    return dest


def resolve_config(args: argparse.Namespace) -> tuple[float, int, int]:
    scenario = SCENARIOS[args.dataset]
    density = scenario.density if args.density is None else args.density
    num_times = scenario.num_slots if args.num_times == 0 else args.num_times
    warmup_times = scenario.warmup_times if args.warmup_times == 0 else args.warmup_times
    if args.debug:
        num_times = min(num_times, 32)
        warmup_times = min(max(args.window, args.negative_samples) + 4, num_times - 1)
        args.author_epochs = min(args.author_epochs, 2)
        args.report_every = 1
    return density, num_times, warmup_times


def validate_output_dir(output_dir: Path) -> None:
    """Refuse to silently overwrite an existing non-empty result directory."""
    if output_dir.exists():
        if not output_dir.is_dir():
            raise NotADirectoryError(f"output path is not a directory: {output_dir}")
        if any(output_dir.iterdir()):
            raise FileExistsError(
                "output directory already contains data and will not be "
                f"overwritten: {output_dir}"
            )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class CausalTrainStream:
    """Expose only legal train observations from a dense globally sampled tensor."""

    def __init__(self, train: np.ndarray, *, window: int, negative_samples: int, device: torch.device, seed: int):
        self.window = int(window)
        self.negative_samples = int(negative_samples)
        self.device = device
        self.train = torch.as_tensor(np.ascontiguousarray(train), dtype=torch.float32, device=device)
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(seed + 1)

    def history_at(self, time_index: int) -> torch.Tensor:
        left = max(0, time_index - self.window + 1)
        history = self.train[left:time_index + 1]
        if history.shape[0] < self.window:
            padding = torch.zeros(
                (self.window - history.shape[0], *self.train.shape[1:]),
                dtype=self.train.dtype,
                device=self.device,
            )
            history = torch.cat((padding, history), dim=0)
        return history.unsqueeze(0)

    def target_at(self, time_index: int) -> tuple[torch.Tensor, torch.Tensor]:
        target = self.train[time_index].unsqueeze(0)
        return target, target != 0.0

    def negatives_at(self, time_index: int) -> torch.Tensor:
        # With-replacement sampling matches author get_negative_set.  The upper
        # bound is t+1, so neither the negative bank nor its values contain a
        # future train slice.
        indices = torch.randint(
            low=0,
            high=time_index + 1,
            size=(self.negative_samples,),
            generator=self.generator,
            device=self.device,
        )
        return self.train.index_select(0, indices).unsqueeze(0)


def mean_losses(losses: list[dict[str, float]]) -> dict[str, float]:
    keys = ("cpc_loss", "mse_loss", "relative_loss", "reconstruction_loss", "mse_weight")
    return {key: float(np.mean([loss[key] for loss in losses])) for key in keys}


def update_one_slice(
    model: NMMFStreamOnline,
    stream: CausalTrainStream,
    *,
    time_index: int,
    epoch_indices: range,
    total_author_epochs: int,
) -> dict[str, float]:
    target, _ = stream.target_at(time_index)
    history = stream.history_at(time_index)
    losses: list[dict[str, float]] = []
    for epoch_index in epoch_indices:
        losses.append(
            model.online_update(
                history=history,
                target_train=target,
                negative_matrices=stream.negatives_at(time_index),
                epoch_index=epoch_index,
                total_epochs=total_author_epochs,
            )
        )
    return mean_losses(losses)


def per_slice_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float | int]:
    totals = ErrorTotals()
    totals.add(prediction, target)
    return totals.metrics("per-slice")


def write_json(path: Path, content: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(content, handle, indent=2, sort_keys=True)
        handle.write("\n")


def run_one(args: argparse.Namespace, seed: int, save_outputs: bool) -> dict[str, Any]:
    density, num_times, warmup_times = resolve_config(args)
    set_seed(seed)
    device = torch.device(args.device)

    output_dir = resolve_output_dir(args, density, seed) if save_outputs else None
    if output_dir is not None:
        validate_output_dir(output_dir)

    data = load_normalized_tensor(
        args.dataset,
        num_times=num_times,
        quantile=args.quantile,
    )

    split, audit = split_coordinates(
        data,
        density=density,
        valid_fraction=args.valid_fraction,
        seed=seed,
    )

    del data

    first_trainable_time = max(args.window, args.negative_samples)

    model = NMMFStreamOnline(
        num_users=split.train.shape[1],
        num_items=split.train.shape[2],
        window=args.window,
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        gru_layers=args.gru_layers,
        negative_samples=args.negative_samples,
        learning_rate=args.learning_rate,
        device=device,
    ).to(device)

    stream = CausalTrainStream(
        split.train,
        window=args.window,
        negative_samples=args.negative_samples,
        device=device,
        seed=seed,
    )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        write_json(output_dir / "split_audit.json", audit)

    started = time.perf_counter()

    warmup_updates = 0
    # The initial history is fully available before the online period, so it
    # follows the author source order exactly: epoch outer, chronological time
    # inner.  The only causal change is that CPC negatives are train-only and
    # bounded by the currently processed time.
    warmup_indices = range(first_trainable_time, warmup_times)
    warmup_total_updates = args.author_epochs * len(warmup_indices)
    completed_warmup_updates = 0


    for epoch_index in range(args.author_epochs):

        for time_index in warmup_indices:
            update_one_slice(
                model,
                stream,
                time_index=time_index,
                epoch_indices=range(epoch_index, epoch_index + 1),
                total_author_epochs=args.author_epochs,
            )
            completed_warmup_updates += 1
            warmup_updates += 1
            if (
                completed_warmup_updates % args.report_every == 0
                or completed_warmup_updates == warmup_total_updates
            ):
                elapsed = time.perf_counter() - started
                rate = completed_warmup_updates / elapsed
                eta = (warmup_total_updates - completed_warmup_updates) / rate
                print(
                    "[warmup-progress] "
                    f"dataset={args.dataset} epoch={epoch_index + 1}/{args.author_epochs} "
                    f"time={time_index}/{warmup_times - 1} "
                    f"updates={completed_warmup_updates}/{warmup_total_updates} "
                    f"train_test_metric=none elapsed_s={elapsed:.1f} eta_s={eta:.1f}",
                    flush=True,
                )

    valid_totals = ErrorTotals()
    test_totals = ErrorTotals()
    online_updates = 0
    last_loss: dict[str, float]
    online_start = time.perf_counter()
    online_count = num_times - warmup_times

    per_slice_file = (
        (output_dir / "per_slice.jsonl").open("w", encoding="utf-8")
        if output_dir is not None
        else None
    )
    for time_index in range(warmup_times, num_times):
            # The current partial train slice is already in the encoder input,
            # matching current-slice completion.  Held-out valid/test values are
            # scored before gradient updates and never enter the update path.
            prediction = model.predict(stream.history_at(time_index)).squeeze(0)
            prediction_np = prediction.detach().cpu().numpy()
            valid_totals.add(prediction_np, split.valid[time_index])
            test_totals.add(prediction_np, split.test[time_index])

            current = update_one_slice(
                model,
                stream,
                time_index=time_index,
                epoch_indices=range(
                    args.author_epochs - args.online_steps,
                    args.author_epochs,
                ),
                total_author_epochs=args.author_epochs,
            )
            online_updates += args.online_steps
            last_loss = current

            item: dict[str, Any] = {
                "time_index": time_index,
                "train_count": int(np.count_nonzero(split.train[time_index])),
                "valid": per_slice_metrics(prediction_np, split.valid[time_index]),
                "test": per_slice_metrics(prediction_np, split.test[time_index]),
                "update": current,
            }
            if per_slice_file is not None:
                per_slice_file.write(json.dumps(item, sort_keys=True) + "\n")

            done = time_index - warmup_times + 1
            if done % args.report_every == 0 or done == online_count:
                elapsed = time.perf_counter() - online_start
                rate = done / elapsed
                eta = (online_count - done) / rate
                valid_progress = valid_totals.metrics("validation")
                test_progress = test_totals.metrics("test")
                test_points = test_progress["count"]
                test_nmae = f"{test_progress['NMAE']:.8f}"
                test_nrmse = f"{test_progress['NRMSE']:.8f}"
                valid_nmae = f"{valid_progress['NMAE']:.8f}"
                update_text = f"{current['reconstruction_loss']:.8f}"
                print(
                    "[online-progress] "
                    f"dataset={args.dataset} time={time_index}/{num_times - 1} "
                    f"slices={done}/{online_count} test_points={test_points} "
                    f"test_NMAE={test_nmae} "
                    f"test_NRMSE={test_nrmse} "
                    f"valid_NMAE={valid_nmae} "
                    f"update_loss={update_text} elapsed_s={elapsed:.1f} eta_s={eta:.1f}",
                    flush=True,
                )

    elapsed = time.perf_counter() - started
    if per_slice_file is not None:
        per_slice_file.close()
    result: dict[str, Any] = {
        "protocol": {
            "name": "project-mask-strict-causal-current-slice-completion",
            "prediction_order": "predict held-out valid/test coordinates at t before updating on train coordinates at t",
            "input": "train-only window ending at t, including the partial current train slice",
            "author_epoch_schedule": (
                "the initial historical window runs the source epoch-major schedule 0..author_epochs-1; "
                "each later arriving slice runs online_steps final source epoch update(s)"
            ),
            "negative_sampling": "with replacement from train slices [0, t] only",
            "optimization_data": "train coordinates only",
            "validation_or_test_used_for_optimization": False,
        },
        "sampling": {
            "source": "QuickFix datasets/*.npy with dataset.seq_tensor-compatible normalization and global split",
            "train_rule": "floor(num_slots * num_users * num_items * density) globally permuted nonzero coordinates",
            "valid_rule": "floor(num_slots * num_users * num_items * valid_fraction) subsequent globally permuted nonzero coordinates",
            "test_rule": "all remaining nonzero coordinates",
            "per_slice_rule": "no fixed quota; each slice receives exactly however many global train coordinates it was assigned",
            "author_produce_a_mask_used": False,
        },
        "config": {
            "dataset": args.dataset,
            "density": density,
            "valid_fraction": args.valid_fraction,
            "quantile": args.quantile,
            "num_times": num_times,
            "num_users": int(split.train.shape[1]),
            "num_items": int(split.train.shape[2]),
            "warmup_times": warmup_times,
            "first_trainable_time": first_trainable_time,
            "window": args.window,
            "author_epochs": args.author_epochs,
            "online_steps": args.online_steps,
            "online_source_epoch_indices": list(
                range(args.author_epochs - args.online_steps, args.author_epochs)
            ),
            "latent_dim": args.latent_dim,
            "hidden_dim": args.hidden_dim,
            "gru_layers": args.gru_layers,
            "negative_samples": args.negative_samples,
            "learning_rate": args.learning_rate,
            "seed": seed,
            "device": str(device),
            "debug": args.debug,
            "output_dir": str(output_dir) if output_dir is not None else "",
            "split_id": split.split_id,
            "train_count": split.train_count,
            "valid_count": split.valid_count,
            "test_count": split.test_count,
        },
        "valid": valid_totals.metrics("validation"),
        "test": test_totals.metrics("test"),
        "warmup_updates": warmup_updates,
        "online_updates": online_updates,
        "last_update_loss": last_loss,
        "elapsed_s": elapsed,
        "output_dir": str(output_dir) if output_dir is not None else "",
    }
    if output_dir is not None:
        write_json(output_dir / "metrics.json", result)
        torch.save(state_dict_to_cpu(model), output_dir / "final_model.pt")
        print(
            f"[online-summary] dataset={args.dataset} density={density:g} seed={seed} "
            f"test_NMAE={result['test']['NMAE']:.4f} test_NRMSE={result['test']['NRMSE']:.4f} "
            f"test_points={result['test']['count']} "
            f"valid_NMAE={result['valid']['NMAE']:.4f} valid_NRMSE={result['valid']['NRMSE']:.4f} "
            f"warmup_updates={warmup_updates} online_updates={online_updates} "
            f"elapsed_s={elapsed:.1f} output_dir={output_dir}",
            flush=True,
        )
    return result


def summarize(args: argparse.Namespace, results: list[dict[str, Any]]) -> None:
    """Aggregate per-round metrics into a mean±std report and a summary json."""
    density, num_times, warmup_times = resolve_config(args)
    seeds = [args.seed + round_idx for round_idx in range(args.rounds)]

    summary: dict[str, Any] = {
        "dataset": args.dataset,
        "density": density,
        "rounds": args.rounds,
        "seeds": seeds,
    }
    for split_name in ("test", "valid"):
        summary[split_name] = {}
        for metric in ("NMAE", "NRMSE"):
            values = [result[split_name][metric] for result in results]
            summary[split_name][metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "values": [float(v) for v in values],
            }
            print(
                f"[summary] {split_name} {metric}: "
                f"{np.mean(values):.4f} ± {np.std(values):.4f}",
                flush=True,
            )

    density_label = f"{density:g}".replace(".", "p")
    full_ts = time.strftime("%Y%m%d_%H%M%S")
    summary_name = f"summary_{args.dataset}_d{density_label}_seeds{seeds[0]}-{seeds[-1]}_{full_ts}.log"
    summary_path = PROJECT_ROOT / "results" / "NMMFStreamOnline" / args.dataset / summary_name
    lines = [
        f"NMMF-Stream summary: dataset={args.dataset} density={density:g} "
        f"rounds={args.rounds} seeds={seeds[0]}-{seeds[-1]}",
        f"protocol: predict-then-update, online_steps={args.online_steps}, "
        f"warmup_epochs={args.author_epochs}, window={args.window}, quantile={args.quantile}",
    ]

    for split_name in ("test", "valid"):
        for metric in ("NMAE", "NRMSE"):
            values = [result[split_name][metric] for result in results]
            lines.append(
                f"{split_name} {metric}: {np.mean(values):.4f} ± {np.std(values):.4f}  "
                f"(values: " + ", ".join(f"{v:.4f}" for v in values) + ")"
            )
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[summary] written to {summary_path}", flush=True)


def run(args: argparse.Namespace) -> None:
    results = [
        run_one(args, args.seed + round_idx, save_outputs=(args.rounds == 1))
        for round_idx in range(args.rounds)
    ]
    if args.rounds > 1:
        summarize(args, results)


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
