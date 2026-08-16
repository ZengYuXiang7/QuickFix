"""Evaluate the Interp., kNN, L-kNN, and R-kNN gradient-free baselines.

Interp. performs cubic interpolation independently along each source-
destination time series. Plain kNN performs user-neighbor matrix completion
from overlapping observations in each time slice. L-kNN and R-kNN use a
pretrained NCP only to construct latent retrieval keys; neither method uses
the NCP numeric prediction.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import faiss
import numpy as np
import torch as t
from scipy.interpolate import CubicSpline

from modules.offline import get_model
from utils.data import DataModule


CHECKPOINT_ROOT = Path("saved/ntc")
DATASET_SPECS = {
    "abilene": (12, 12, 48_000, 256),
    "geant": (23, 23, 10_000, 256),
    "harvard226": (226, 226, 800, 4096),
    "wsdream": (142, 4500, 64, 256),
}
GRADIENT_FREE_SWEEP = (
    [("geant", density) for density in (0.02, 0.04, 0.06, 0.08, 0.10)]
    + [("abilene", density) for density in (0.02, 0.04, 0.06, 0.08, 0.10)]
    + [("harvard226", density) for density in (0.01, 0.02, 0.03, 0.04, 0.05)]
    + [("wsdream", density) for density in (0.01, 0.02, 0.03, 0.04, 0.05)]
)


def make_ncp_args(dataset, density, rank, device):
    num_users, num_items, num_times, batch_size = DATASET_SPECS[dataset]
    return SimpleNamespace(
        model="NCP",
        seed=0,
        rounds=1,
        rank=rank,
        window=-1,
        channels=32,
        eps=0.0,
        density=density,
        num_users=num_users,
        num_items=num_items,
        num_times=num_times,
        dataset=dataset,
        bs=batch_size,
        device=device,
        amp=False,
    )


def dataset_values(dataset):
    indices = dataset.indices
    return dataset.tensor[tuple(indices.T)].astype(np.float32, copy=False)


def normalized_errors(true, prediction):
    true = np.asarray(true, dtype=np.float64).reshape(-1)
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    nmae = np.abs(true - prediction).sum() / np.abs(true).sum()
    nrmse = np.sqrt(np.square(true - prediction).sum() / np.square(true).sum())
    return float(nmae), float(nrmse)


def interpolation_1d(values, method):
    values = np.asarray(values, dtype=np.float64)
    positions = np.arange(len(values))
    known = values != 0.0
    known_count = int(known.sum())
    if known_count == 0:
        return np.zeros_like(values)
    if known_count == 1:
        filled = values.copy()
        filled[~known] = values[known][0]
        return filled

    known_positions = positions[known]
    known_values = values[known]
    if method == "linear":
        estimated = np.interp(positions, known_positions, known_values)
    elif method == "nearest":
        insertion = np.searchsorted(known_positions, positions, side="left")
        left = np.clip(insertion - 1, 0, len(known_positions) - 1)
        right = np.clip(insertion, 0, len(known_positions) - 1)
        choose_right = np.abs(positions - known_positions[right]) < np.abs(
            positions - known_positions[left]
        )
        estimated = known_values[np.where(choose_right, right, left)]
    else:
        estimated = CubicSpline(
            known_positions,
            known_values,
            bc_type="natural",
            extrapolate=True,
        )(positions)

    filled = values.copy()
    filled[~known] = estimated[~known]
    return filled


def run_interpolation_case(dataset, density, data_module, method, window_size):
    started = time.perf_counter()
    train = np.moveaxis(data_module.trainset.tensor, 0, -1)
    prediction = np.zeros_like(train, dtype=np.float32)
    num_times = train.shape[-1]
    num_windows = (num_times + window_size - 1) // window_size
    for user_index in range(train.shape[0]):
        for item_index in range(train.shape[1]):
            for window_index in range(num_windows):
                start = window_index * window_size
                stop = min(start + window_size, num_times)
                prediction[user_index, item_index, start:stop] = interpolation_1d(
                    train[user_index, item_index, start:stop],
                    method,
                )

    test_indices = data_module.testset.indices
    test_prediction = prediction[
        test_indices[:, 1],
        test_indices[:, 2],
        test_indices[:, 0],
    ]
    test_true = dataset_values(data_module.testset)
    nmae, nrmse = normalized_errors(test_true, test_prediction)
    return {
        "dataset": dataset,
        "density": density,
        "method": "Interp.",
        "NMAE": nmae,
        "NRMSE": nrmse,
        "interpolation": method,
        "window_size": window_size,
        "test_points_evaluated": len(test_indices),
        "elapsed_s": time.perf_counter() - started,
    }


def cosine_on_overlap(left, right, overlap):
    left_values = left[overlap].astype(np.float64)
    right_values = right[overlap].astype(np.float64)
    denominator = np.linalg.norm(left_values) * np.linalg.norm(right_values)
    if denominator == 0.0:
        return 0.0
    return float(np.dot(left_values, right_values) / denominator)


def knn_complete_matrix(matrix, k, min_common):
    matrix = matrix.astype(np.float64, copy=True)
    observed = matrix != 0.0
    if not np.any(observed):
        return np.zeros_like(matrix, dtype=np.float32)
    observed_count = observed.sum(axis=1)
    row_sum = matrix.sum(axis=1)
    global_mean = matrix[observed].mean()
    row_mean = np.divide(
        row_sum,
        observed_count,
        out=np.full(matrix.shape[0], global_mean, dtype=np.float64),
        where=observed_count != 0,
    )
    completed = matrix.copy()

    for user_index in range(matrix.shape[0]):
        similarities = np.zeros(matrix.shape[0], dtype=np.float64)
        for neighbor_index in range(matrix.shape[0]):
            if neighbor_index == user_index:
                continue
            overlap = observed[user_index] & observed[neighbor_index]
            if int(overlap.sum()) >= min_common:
                similarities[neighbor_index] = max(
                    0.0,
                    cosine_on_overlap(
                        matrix[user_index],
                        matrix[neighbor_index],
                        overlap,
                    ),
                )

        for item_index in np.flatnonzero(~observed[user_index]):
            candidates = np.flatnonzero(observed[:, item_index] & (similarities > 0.0))
            if len(candidates) == 0:
                completed[user_index, item_index] = row_mean[user_index]
                continue
            candidate_similarity = similarities[candidates]
            if len(candidates) > k:
                selected = np.argpartition(-candidate_similarity, k - 1)[:k]
                candidates = candidates[selected]
                candidate_similarity = candidate_similarity[selected]
            completed[user_index, item_index] = np.sum(
                candidate_similarity * matrix[candidates, item_index]
            ) / candidate_similarity.sum()
    return completed.astype(np.float32)


def run_plain_knn_case(dataset, density, data_module, k, min_common):
    started = time.perf_counter()
    train = data_module.trainset.tensor
    prediction = np.zeros_like(train, dtype=np.float32)
    for time_index in range(train.shape[0]):
        prediction[time_index] = knn_complete_matrix(
            train[time_index],
            k=k,
            min_common=min_common,
        )

    test_indices = data_module.testset.indices
    test_prediction = prediction[tuple(test_indices.T)]
    test_true = dataset_values(data_module.testset)
    nmae, nrmse = normalized_errors(test_true, test_prediction)
    return {
        "dataset": dataset,
        "density": density,
        "method": "kNN",
        "NMAE": nmae,
        "NRMSE": nrmse,
        "k": k,
        "min_common": min_common,
        "test_points_evaluated": len(test_indices),
        "elapsed_s": time.perf_counter() - started,
    }


@t.inference_mode()
def latent_embeddings(model, indices, batch_size):
    indices = np.asarray(indices, dtype=np.int64)
    chunks = []
    for start in range(0, len(indices), batch_size):
        batch = indices[start:start + batch_size]
        time_index = t.as_tensor(batch[:, 0], dtype=t.long, device=model.device)
        user_index = t.as_tensor(batch[:, 1], dtype=t.long, device=model.device)
        item_index = t.as_tensor(batch[:, 2], dtype=t.long, device=model.device)
        chunks.append(
            t.cat(
                (
                    model.get_embeddings(time_index, "time"),
                    model.get_embeddings(user_index, "user"),
                    model.get_embeddings(item_index, "item"),
                ),
                dim=1,
            ).float().cpu().numpy()
        )
    return np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32)


class LatentKNNRegressor:
    def __init__(self, k, epsilon=1e-8):
        self.k = k
        self.epsilon = epsilon
        self.index = None
        self.targets = None

    def fit(self, latents, targets):
        latents = np.ascontiguousarray(latents, dtype=np.float32)
        self.index = faiss.IndexFlatL2(latents.shape[1])
        self.index.add(latents)
        self.targets = np.asarray(targets, dtype=np.float32).reshape(-1)

    def search(self, latents):
        return self.index.search(
            np.ascontiguousarray(latents, dtype=np.float32),
            self.k,
        )

    def average(self, distances, neighbor_indices, targets):
        weights = 1.0 / (np.sqrt(distances) + self.epsilon)
        return np.sum(weights * targets[neighbor_indices], axis=1) / weights.sum(axis=1)


class AdditiveBiasBaseline:
    def __init__(self, num_times, num_users, num_items, regularization, iterations):
        self.num_times = num_times
        self.num_users = num_users
        self.num_items = num_items
        self.regularization = regularization
        self.iterations = iterations

    def fit(self, indices, targets):
        indices = np.asarray(indices, dtype=np.int64)
        targets = np.asarray(targets, dtype=np.float64).reshape(-1)
        time_index, user_index, item_index = indices.T
        self.global_mean = float(targets.mean())
        self.time_bias = np.zeros(self.num_times, dtype=np.float64)
        self.user_bias = np.zeros(self.num_users, dtype=np.float64)
        self.item_bias = np.zeros(self.num_items, dtype=np.float64)
        time_count = np.bincount(time_index, minlength=self.num_times)
        user_count = np.bincount(user_index, minlength=self.num_users)
        item_count = np.bincount(item_index, minlength=self.num_items)
        for _ in range(self.iterations):
            self.time_bias = np.bincount(
                time_index,
                weights=targets - self.global_mean - self.user_bias[user_index] - self.item_bias[item_index],
                minlength=self.num_times,
            ) / (time_count + self.regularization)
            self.user_bias = np.bincount(
                user_index,
                weights=targets - self.global_mean - self.time_bias[time_index] - self.item_bias[item_index],
                minlength=self.num_users,
            ) / (user_count + self.regularization)
            self.item_bias = np.bincount(
                item_index,
                weights=targets - self.global_mean - self.time_bias[time_index] - self.user_bias[user_index],
                minlength=self.num_items,
            ) / (item_count + self.regularization)

    def predict(self, indices):
        time_index, user_index, item_index = np.asarray(indices, dtype=np.int64).T
        return (
            self.global_mean
            + self.time_bias[time_index]
            + self.user_bias[user_index]
            + self.item_bias[item_index]
        ).astype(np.float32)


def subsample(indices, targets, cap, seed):
    if cap is None or cap >= len(indices):
        return indices, targets
    selected = np.random.default_rng(seed).choice(len(indices), size=cap, replace=False)
    return indices[selected], targets[selected]


def run_ncp_knn_case(args, data_module, methods, k, train_cap, eval_cap, batch_size, bias_regularization, bias_iterations):
    started = time.perf_counter()
    checkpoint = CHECKPOINT_ROOT / f"{args.dataset}_d{args.density}_NCP_r{args.rank}_s0.pt"
    model = get_model(args)
    model.load_state_dict(
        t.load(checkpoint, map_location=args.device, weights_only=True),
        strict=True,
    )
    model.eval()

    train_indices, train_targets = subsample(
        data_module.trainset.indices,
        dataset_values(data_module.trainset),
        train_cap,
        0,
    )
    test_indices, test_targets = subsample(
        data_module.testset.indices,
        dataset_values(data_module.testset),
        eval_cap,
        1,
    )
    train_latents = latent_embeddings(model, train_indices, batch_size)
    knn = LatentKNNRegressor(k)
    knn.fit(train_latents, train_targets)

    residual_targets = None
    additive = None
    if "r-knn" in methods:
        additive = AdditiveBiasBaseline(
            args.num_times,
            args.num_users,
            args.num_items,
            bias_regularization,
            bias_iterations,
        )
        additive.fit(train_indices, train_targets)
        residual_targets = train_targets - additive.predict(train_indices)

    latent_true = []
    latent_prediction = []
    residual_true = []
    residual_prediction = []
    for start in range(0, len(test_indices), batch_size):
        indices = test_indices[start:start + batch_size]
        targets = test_targets[start:start + batch_size]
        distances, neighbor_indices = knn.search(
            latent_embeddings(model, indices, batch_size)
        )
        if "l-knn" in methods:
            latent_true.append(targets)
            latent_prediction.append(
                np.clip(
                    knn.average(distances, neighbor_indices, knn.targets),
                    0.0,
                    1.0,
                )
            )
        if "r-knn" in methods:
            residual_true.append(targets)
            residual_prediction.append(
                np.clip(
                    additive.predict(indices)
                    + knn.average(distances, neighbor_indices, residual_targets),
                    0.0,
                    1.0,
                )
            )

    rows = []
    shared_elapsed = time.perf_counter() - started
    if "l-knn" in methods:
        nmae, nrmse = normalized_errors(
            np.concatenate(latent_true),
            np.concatenate(latent_prediction),
        )
        rows.append({
            "dataset": args.dataset,
            "density": args.density,
            "method": "L-kNN",
            "NMAE": nmae,
            "NRMSE": nrmse,
            "checkpoint": str(checkpoint),
            "k": k,
            "train_points_used": len(train_indices),
            "test_points_evaluated": len(test_indices),
            "elapsed_s": shared_elapsed,
        })
    if "r-knn" in methods:
        nmae, nrmse = normalized_errors(
            np.concatenate(residual_true),
            np.concatenate(residual_prediction),
        )
        rows.append({
            "dataset": args.dataset,
            "density": args.density,
            "method": "R-kNN",
            "NMAE": nmae,
            "NRMSE": nrmse,
            "checkpoint": str(checkpoint),
            "k": k,
            "train_points_used": len(train_indices),
            "test_points_evaluated": len(test_indices),
            "elapsed_s": shared_elapsed,
        })
    return rows


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("interp", "knn", "l-knn", "r-knn"),
        default=("interp", "knn", "l-knn", "r-knn"),
    )
    parser.add_argument("--dataset", choices=tuple(DATASET_SPECS), default=None)
    parser.add_argument("--density", type=float, default=None)
    parser.add_argument("--rank", type=int, default=10)
    parser.add_argument("--knn-k", type=int, default=3)
    parser.add_argument("--min-common", type=int, default=2)
    parser.add_argument("--latent-k", type=int, default=10)
    parser.add_argument("--interp-method", choices=("linear", "nearest", "cubic"), default="cubic")
    parser.add_argument("--interp-window", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=262_144)
    parser.add_argument("--train-cap", type=int, default=None)
    parser.add_argument("--eval-cap", type=int, default=200_000)
    parser.add_argument("--bias-regularization", type=float, default=10.0)
    parser.add_argument("--bias-iterations", type=int, default=10)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    return parser.parse_args()


def main():
    cli = parse_args()
    if (cli.dataset is None) != (cli.density is None):
        raise ValueError("--dataset and --density must be provided together")
    cases = GRADIENT_FREE_SWEEP if cli.dataset is None else ((cli.dataset, cli.density),)
    rows = []
    for dataset, density in cases:
        ncp_args = make_ncp_args(dataset, density, cli.rank, cli.device)
        data_module = DataModule(ncp_args, seed=ncp_args.seed)
        case_rows = []
        if "interp" in cli.methods:
            case_rows.append(
                run_interpolation_case(
                    dataset,
                    density,
                    data_module,
                    cli.interp_method,
                    cli.interp_window,
                )
            )
        if "knn" in cli.methods:
            case_rows.append(
                run_plain_knn_case(
                    dataset,
                    density,
                    data_module,
                    cli.knn_k,
                    cli.min_common,
                )
            )
        if "l-knn" in cli.methods or "r-knn" in cli.methods:
            case_rows.extend(
                run_ncp_knn_case(
                    ncp_args,
                    data_module,
                    cli.methods,
                    cli.latent_k,
                    cli.train_cap,
                    cli.eval_cap,
                    cli.batch_size,
                    cli.bias_regularization,
                    cli.bias_iterations,
                )
            )
        rows.extend(case_rows)
        for row in case_rows:
            print("[gradient-free-case] " + json.dumps(row, sort_keys=True), flush=True)
    print("[gradient-free-summary] " + json.dumps(rows, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
