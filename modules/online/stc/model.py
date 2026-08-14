"""Paper-driven STC/DSTC implementation for sequential tensor completion."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


def unfold(tensor: np.ndarray, mode: int) -> np.ndarray:
    """Return the paper's append-friendly unfolding.

    The time-mode unfolding is transposed as described below Figure 6, so all
    three matrices gain columns while their row counts stay fixed.
    """
    if mode == 2:
        return np.moveaxis(tensor, mode, 0).reshape(tensor.shape[mode], -1).T
    return np.moveaxis(tensor, mode, 0).reshape(tensor.shape[mode], -1)


def fold(matrix: np.ndarray, mode: int, shape: tuple[int, int, int]) -> np.ndarray:
    if mode == 2:
        moved = matrix.T.reshape(shape[mode], shape[0], shape[1])
        return np.moveaxis(moved, 0, mode)
    moved_shape = (shape[mode], *(shape[index] for index in range(3) if index != mode))
    return np.moveaxis(matrix.reshape(moved_shape), 0, mode)


def initial_subspace(matrix: np.ndarray, rank: int, generator: np.random.RandomState) -> np.ndarray:
    filled = matrix.copy()
    observed_per_row = np.count_nonzero(filled, axis=1)
    row_sums = filled.sum(axis=1)
    row_means = np.divide(
        row_sums,
        observed_per_row,
        out=np.zeros_like(row_sums),
        where=observed_per_row != 0,
    )
    missing = filled == 0.0
    filled[missing] = np.broadcast_to(row_means[:, None], filled.shape)[missing]
    u, _, _ = np.linalg.svd(filled, full_matrices=False)
    usable = min(rank, u.shape[1])
    basis = u[:, :usable]
    if usable < rank:
        extra = generator.standard_normal((matrix.shape[0], rank - usable))
        basis = np.concatenate((basis, extra), axis=1)
    basis, _ = np.linalg.qr(basis)
    return basis[:, :rank].astype(np.float64, copy=False)


def complete_from_subspace(
    basis: np.ndarray,
    observed: np.ndarray,
    ridge: float,
) -> np.ndarray:
    completed = np.empty(observed.shape, dtype=np.float64)
    for column_index in range(observed.shape[1]):
        column = observed[:, column_index]
        mask = column != 0.0
        if np.any(mask):
            design = basis[mask]
            normal = design.T @ design + ridge * np.eye(basis.shape[1])
            weight = np.linalg.solve(normal, design.T @ column[mask])
            completed[:, column_index] = basis @ weight
        else:
            completed[:, column_index] = 0.0
    return completed


def grouse_update(basis: np.ndarray, column: np.ndarray, step_size: float) -> np.ndarray:
    mask = column != 0.0
    if not np.any(mask):
        return basis
    weight = np.linalg.lstsq(basis[mask], column[mask], rcond=None)[0]
    prediction = basis @ weight
    residual = np.zeros(column.shape, dtype=np.float64)
    residual[mask] = column[mask] - prediction[mask]
    residual_norm = float(np.linalg.norm(residual))
    prediction_norm = float(np.linalg.norm(prediction))
    weight_norm = float(np.linalg.norm(weight))
    if residual_norm == 0.0 or prediction_norm == 0.0 or weight_norm == 0.0:
        return basis
    sigma = residual_norm * prediction_norm
    basis = basis + (
        (np.cos(sigma * step_size) - 1.0) * prediction / prediction_norm
        + np.sin(sigma * step_size) * residual / residual_norm
    )[:, None] @ (weight / weight_norm)[None, :]
    basis, _ = np.linalg.qr(basis)
    return basis


@dataclass
class STCConfig:
    rank: int = 5
    cycles: int = 1
    step_size: float = 0.01
    dynamic: bool = False
    dynamic_alpha: float = 2.0
    epsilon: float = 1e-6
    max_rank: int = 20
    completion_ridge: float = 1e-3


class SequentialTensorCompletion:
    """Algorithms 1 and 2 from Xie et al. (TON 2018).

    The paper does not publish initialization details for the first incomplete
    tensor.  This implementation initializes each unfolding subspace from a
    row-mean-filled SVD, then follows the paper's GROUSE update equations.
    """

    def __init__(self, shape: tuple[int, int], config: STCConfig, seed: int):
        self.spatial_shape = shape
        self.config = config
        self.generator = np.random.RandomState(seed)
        self.bases: list[np.ndarray] | None = None

    @property
    def ranks(self) -> list[int]:
        return [int(basis.shape[1]) for basis in self.bases]

    def fit_initial(self, observed: np.ndarray) -> dict[str, float | list[int]]:
        initial_tensor = np.moveaxis(observed.astype(np.float64, copy=False), 0, 2)
        self.bases = [
            initial_subspace(unfold(initial_tensor, mode), self.config.rank, self.generator)
            for mode in range(3)
        ]
        for _ in range(self.config.cycles):
            self._update_bases(initial_tensor, allow_growth=False)
        reconstructed = self._reconstruct_tensor(initial_tensor)
        return {"train_NRE": self.train_nre(reconstructed, initial_tensor), "ranks": self.ranks}

    def predict(self, current_observed: np.ndarray) -> np.ndarray:
        completed = self._complete_tensor(current_observed.astype(np.float64, copy=False)[:, :, None])
        prediction = completed[:, :, -1]
        mask = current_observed != 0.0
        prediction[mask] = current_observed[mask]
        return prediction.astype(np.float32)

    def update(self, current_observed: np.ndarray) -> dict[str, float | list[int]]:
        current_tensor = current_observed.astype(np.float64, copy=False)[:, :, None]
        if self.config.dynamic:
            self._update_bases(current_tensor[:, :, -1:], allow_growth=True)
        for _ in range(self.config.cycles):
            self._update_bases(current_tensor[:, :, -1:], allow_growth=False)
        reconstructed = self._reconstruct_tensor(current_tensor)
        return {"train_NRE": self.train_nre(reconstructed, current_tensor), "ranks": self.ranks}

    def _update_bases(self, new_tensor: np.ndarray, *, allow_growth: bool) -> None:
        for mode in range(3):
            basis = self.bases[mode]
            previous_residual_norm = 0.0
            for column in unfold(new_tensor, mode).T:
                update_column = column.astype(np.float64, copy=True)
                if allow_growth:
                    update_column[update_column == 0.0] = self.config.epsilon
                    weight = np.linalg.lstsq(basis, update_column, rcond=None)[0]
                    residual = update_column - basis @ weight
                    residual_norm = float(np.linalg.norm(residual))
                    basis = grouse_update(basis, update_column, self.config.step_size)
                    if (
                        residual_norm > self.config.dynamic_alpha * previous_residual_norm
                        and basis.shape[1] < min(self.config.max_rank, basis.shape[0])
                        and residual_norm > 0.0
                    ):
                        basis = np.column_stack((basis, residual / residual_norm))
                        basis, _ = np.linalg.qr(basis)
                    previous_residual_norm = residual_norm
                else:
                    basis = grouse_update(basis, update_column, self.config.step_size)
            self.bases[mode] = basis

    def _complete_tensor(self, observed: np.ndarray) -> np.ndarray:
        completed = self._reconstruct_tensor(observed)
        mask = observed != 0.0
        completed[mask] = observed[mask]
        return completed

    def _reconstruct_tensor(self, observed: np.ndarray) -> np.ndarray:
        reconstructions = [
            fold(
                complete_from_subspace(
                    self.bases[mode],
                    unfold(observed, mode),
                    self.config.completion_ridge,
                ),
                mode,
                observed.shape,
            )
            for mode in range(3)
        ]
        return np.mean(reconstructions, axis=0)

    @staticmethod
    def train_nre(completed: np.ndarray, observed: np.ndarray) -> float:
        mask = observed != 0.0
        return float(np.linalg.norm(completed[mask] - observed[mask]) / np.linalg.norm(observed[mask]))

    def state_dict(self) -> dict[str, object]:
        return {
            "spatial_shape": self.spatial_shape,
            "config": self.config.__dict__,
            "bases": [torch.from_numpy(basis) for basis in self.bases],
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        self.bases = [basis.detach().cpu().numpy() for basis in state["bases"]]
