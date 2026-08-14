"""Shared strict-online data and artifact protocol for reproduced baselines."""

from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]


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
        if not np.any(mask):
            return
        predicted = prediction[mask].astype(np.float64, copy=False)
        observed = target[mask].astype(np.float64, copy=False)
        error = predicted - observed
        self.count += int(observed.size)
        self.abs_error += float(np.abs(error).sum())
        self.squared_error += float(np.square(error).sum())
        self.abs_true += float(np.abs(observed).sum())
        self.squared_true += float(np.square(observed).sum())

    def metrics(self) -> dict[str, float | int]:
        return {
            "count": self.count,
            "NMAE": self.abs_error / self.abs_true,
            "NRMSE": float(np.sqrt(self.squared_error / self.squared_true)),
        }

    def metrics_or_none(self) -> dict[str, float | int] | None:
        if self.count == 0 or self.abs_true == 0.0 or self.squared_true == 0.0:
            return None
        return self.metrics()


def load_normalized_tensor(dataset: str, *, num_times: int, quantile: int) -> np.ndarray:
    path = PROJECT_ROOT / "datasets" / f"{dataset}.npy"
    raw = np.load(path, mmap_mode="r")
    if dataset == "wsdream":
        selected = raw[0, :, :, :num_times].transpose(2, 0, 1)
    else:
        selected = raw[:num_times]

    data = np.array(selected, copy=True)
    threshold = float(np.percentile(data, quantile))
    data[data > threshold] = threshold
    data /= threshold
    return data.astype(np.float32)


def split_digest(train: np.ndarray, valid: np.ndarray, test: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray(train.shape, dtype=np.int64).tobytes())
    for name, tensor in (("train", train), ("valid", valid), ("test", test)):
        digest.update(name.encode("ascii"))
        for time_index in range(tensor.shape[0]):
            packed = np.packbits((tensor[time_index] != 0.0).reshape(-1))
            digest.update(packed.tobytes())
    return digest.hexdigest()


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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_output_dir(
    model_name: str,
    dataset: str,
    density: float,
    seed: int,
    requested: Path | None,
) -> Path:
    if requested is not None:
        return requested.expanduser().resolve()
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    short_ts = time.strftime("%m%d-%H%M")
    density_label = f"{density:g}".replace(".", "p")
    run_name = f"{short_ts}_{dataset}_d{density_label}_seed{seed}"
    destination = PROJECT_ROOT / "results" / model_name / dataset / run_name
    if destination.exists():
        run_name = f"{timestamp}_{dataset}_d{density_label}_seed{seed}"
        destination = PROJECT_ROOT / "results" / model_name / dataset / run_name
    return destination


def resolve_round_group_dir(
    model_name: str,
    dataset: str,
    density: float,
    seeds: list[int],
    requested: Path | None,
) -> Path:
    if requested is not None:
        return requested.expanduser().resolve()
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    short_ts = time.strftime("%m%d-%H%M")
    density_label = f"{density:g}".replace(".", "p")
    run_name = (
        f"{short_ts}_{dataset}_d{density_label}_seeds{seeds[0]}-{seeds[-1]}"
    )
    destination = PROJECT_ROOT / "results" / model_name / dataset / run_name
    if destination.exists():
        run_name = (
            f"{timestamp}_{dataset}_d{density_label}_seeds{seeds[0]}-{seeds[-1]}"
        )
        destination = PROJECT_ROOT / "results" / model_name / dataset / run_name
    return destination


def validate_output_dir(output_dir: Path) -> None:
    if output_dir.exists():
        if not output_dir.is_dir():
            raise NotADirectoryError(f"output path is not a directory: {output_dir}")
        if any(output_dir.iterdir()):
            raise FileExistsError(f"output directory must be empty: {output_dir}")


def per_slice_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float | int] | None:
    totals = ErrorTotals()
    totals.add(prediction, target)
    return totals.metrics_or_none()


def write_json(path: Path, content: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(content, handle, indent=2, sort_keys=True)
        handle.write("\n")


def write_round_summary(
    output_dir: Path,
    *,
    model_name: str,
    dataset: str,
    density: float,
    seeds: list[int],
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "model": model_name,
        "dataset": dataset,
        "density": density,
        "rounds": len(results),
        "seeds": seeds,
        "round_output_dirs": [result["output_dir"] for result in results],
    }
    lines = [
        f"{model_name} summary: dataset={dataset} density={density:g} "
        f"rounds={len(results)} seeds={seeds[0]}-{seeds[-1]}",
        "protocol: strict predict-before-update current-slice completion",
    ]
    for split_name in ("test", "valid"):
        summary[split_name] = {}
        for metric in ("NMAE", "NRMSE"):
            values = np.asarray(
                [result[split_name][metric] for result in results],
                dtype=np.float64,
            )
            metric_summary = {
                "mean": float(values.mean()),
                "std": float(values.std()),
                "values": values.tolist(),
            }
            summary[split_name][metric] = metric_summary
            lines.append(
                f"{split_name} {metric}: {values.mean():.4f} ± {values.std():.4f} "
                f"(values: {', '.join(f'{value:.4f}' for value in values)})"
            )
            print(
                f"[summary] {split_name} {metric}: "
                f"{values.mean():.4f} ± {values.std():.4f}",
                flush=True,
            )
    write_json(output_dir / "summary.json", summary)
    (output_dir / "summary.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[summary] written to {output_dir}", flush=True)
    return summary


def state_to_cpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: state_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [state_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(state_to_cpu(item) for item in value)
    return value
