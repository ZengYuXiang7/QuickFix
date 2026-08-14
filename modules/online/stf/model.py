"""Strict-online adapter for Streaming Tensor Factorization (STF)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


ZERO_THRESHOLD = 1e-6


@dataclass
class STFConfig:
    rank: int = 5
    window: int = 1
    penalty: float = 0.1
    init_iterations: int = 300


@dataclass
class SliceObservations:
    users: torch.Tensor
    items: torch.Tensor
    values: torch.Tensor


def slice_observations(slice_: np.ndarray, device: torch.device) -> SliceObservations:
    users, items = np.nonzero(slice_)
    return SliceObservations(
        users=torch.as_tensor(users, dtype=torch.long, device=device),
        items=torch.as_tensor(items, dtype=torch.long, device=device),
        values=torch.as_tensor(slice_[users, items], dtype=torch.float32, device=device),
    )


class StreamingTensorFactorization:
    """CP-ALS implementation of Ahn et al. (CIKM 2021).

    The initialization and online sufficient-statistic update follow the
    equations and the authors' public implementation.  Prediction of held-out
    current-slice coordinates is deliberately separated from the subsequent
    update of shared factors to satisfy QuickFix's predict-before-update rule.
    """

    def __init__(
        self,
        num_users: int,
        num_items: int,
        config: STFConfig,
        device: torch.device,
        seed: int,
    ):
        self.num_users = num_users
        self.num_items = num_items
        self.config = config
        self.device = device
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(seed)
        self.user_factor = torch.randn(
            (num_users, config.rank), generator=self.generator, device=device
        )
        self.item_factor = torch.randn(
            (num_items, config.rank), generator=self.generator, device=device
        )
        self.time_factor = torch.empty((0, config.rank), device=device)
        self.slices: list[SliceObservations] = []
        self.helper_b = [
            torch.zeros((num_users, config.rank, config.rank), device=device),
            torch.zeros((num_items, config.rank, config.rank), device=device),
        ]
        self.helper_c = [
            torch.zeros((num_users, config.rank), device=device),
            torch.zeros((num_items, config.rank), device=device),
        ]

    def fit_initial(self, observed: np.ndarray) -> dict[str, float | int]:
        self.slices = [slice_observations(slice_, self.device) for slice_ in observed]
        self.time_factor = torch.randn(
            (len(self.slices), self.config.rank),
            generator=self.generator,
            device=self.device,
        )
        for _ in range(self.config.init_iterations):
            self._update_all_temporal()
            self._update_spatial_from_times(range(len(self.slices)), include_helpers=False)
        pin_stop = max(0, len(self.slices) - self.config.window)
        for mode in range(2):
            b_part, c_part = self._spatial_statistics(mode, range(pin_stop))
            self.helper_b[mode] = b_part
            self.helper_c[mode] = c_part
        return {
            "iterations": self.config.init_iterations,
            "train_NRE": self._nre(range(len(self.slices))),
        }

    def infer_current(self, current_observed: np.ndarray) -> torch.Tensor:
        current = slice_observations(current_observed, self.device)
        history_and_initial = self.time_factor[-(self.config.window + 1):].clone()
        future_padding = torch.zeros(
            (self.config.window, self.config.rank),
            device=self.device,
        )
        local_factors = torch.cat((history_and_initial, future_padding), dim=0)
        return self._solve_temporal_row(
            self.config.window,
            current,
            local_factors,
        )

    def predict(self, current_factor: torch.Tensor) -> np.ndarray:
        prediction = (self.user_factor * current_factor) @ self.item_factor.T
        return prediction.detach().cpu().numpy().astype(np.float32, copy=False)

    def update(
        self,
        current_observed: np.ndarray,
        current_factor: torch.Tensor,
    ) -> dict[str, float | int]:
        self.slices.append(slice_observations(current_observed, self.device))
        self.time_factor = torch.cat((self.time_factor, current_factor[None, :]), dim=0)
        current_index = len(self.slices) - 1

        recent_start = max(0, current_index - self.config.window)
        previous_time_factor = self.time_factor.clone()
        recent_factors = [
            self._solve_temporal_row(
                index,
                self.slices[index],
                previous_time_factor,
            )
            for index in range(recent_start, current_index)
        ]
        if recent_factors:
            self.time_factor[recent_start:current_index] = torch.stack(recent_factors)

        recent_times = range(recent_start, current_index + 1)
        newly_pinned = current_index - self.config.window
        pin_times = range(newly_pinned, newly_pinned + 1) if newly_pinned >= 0 else range(0)
        self._update_spatial_from_times(
            recent_times,
            include_helpers=True,
            pin_times=pin_times,
        )

        return {
            "train_NRE": self._nre(range(current_index, current_index + 1)),
            "time_index": current_index,
        }

    def _update_all_temporal(self) -> None:
        previous = self.time_factor.clone()
        updated = [
            self._solve_temporal_row(index, observations, previous)
            for index, observations in enumerate(self.slices)
        ]
        self.time_factor = torch.stack(updated)

    def _solve_temporal_row(
        self,
        index: int,
        observations: SliceObservations,
        temporal_factors: torch.Tensor,
    ) -> torch.Tensor:
        delta = self.user_factor[observations.users] * self.item_factor[observations.items]
        matrix = delta.T @ delta
        vector = delta.T @ observations.values
        neighbor, coefficient = self._attention_regularizer(index, temporal_factors)
        identity = torch.eye(self.config.rank, device=self.device)
        factor = torch.linalg.solve(matrix + coefficient * identity, vector + neighbor)
        return torch.where(factor.abs() < ZERO_THRESHOLD, torch.zeros_like(factor), factor)

    def _attention_regularizer(
        self,
        index: int,
        temporal_factors: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        offsets = range(-self.config.window, self.config.window + 1)
        neighbors: list[torch.Tensor] = []
        target_position = self.config.window
        for offset in offsets:
            neighbor_index = index + offset
            if 0 <= neighbor_index < temporal_factors.shape[0]:
                neighbors.append(temporal_factors[neighbor_index])
            else:
                neighbors.append(torch.zeros(self.config.rank, device=self.device))
        block = torch.stack(neighbors)
        block = block / torch.linalg.vector_norm(block)
        weights = torch.softmax(block @ temporal_factors[index], dim=0)
        target_weight = weights[target_position]
        selector = torch.ones(len(neighbors), dtype=torch.bool, device=self.device)
        selector[target_position] = False
        weighted_neighbors = (weights[selector, None] * block[selector]).sum(dim=0)
        vector = self.config.penalty * (1.0 - target_weight) * weighted_neighbors
        coefficient = self.config.penalty * (1.0 - target_weight).square()
        return vector, coefficient

    def _update_spatial_from_times(
        self,
        time_indices: range,
        *,
        include_helpers: bool,
        pin_times: range = range(0),
    ) -> None:
        identity = torch.eye(self.config.rank, device=self.device)
        for mode in range(2):
            matrix, vector = self._spatial_statistics(mode, time_indices)
            pin_matrix, pin_vector = self._spatial_statistics(mode, pin_times)
            if include_helpers:
                matrix = matrix + self.helper_b[mode]
                vector = vector + self.helper_c[mode]
            matrix = matrix + self.config.penalty * identity[None, :, :]
            factor = torch.linalg.solve(matrix, vector[:, :, None]).squeeze(-1)
            factor = torch.where(
                factor.abs() < ZERO_THRESHOLD,
                torch.zeros_like(factor),
                factor,
            )
            if mode == 0:
                self.user_factor = factor
            else:
                self.item_factor = factor
            if include_helpers:
                self.helper_b[mode] += pin_matrix
                self.helper_c[mode] += pin_vector

    def _spatial_statistics(
        self,
        mode: int,
        time_indices: range,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows = self.num_users if mode == 0 else self.num_items
        matrix = torch.zeros((rows, self.config.rank, self.config.rank), device=self.device)
        vector = torch.zeros((rows, self.config.rank), device=self.device)
        other_factor = self.item_factor if mode == 0 else self.user_factor
        for time_index in time_indices:
            observations = self.slices[time_index]
            row_indices = observations.users if mode == 0 else observations.items
            other_indices = observations.items if mode == 0 else observations.users
            delta = other_factor[other_indices] * self.time_factor[time_index]
            outer = delta[:, :, None] * delta[:, None, :]
            matrix.index_add_(0, row_indices, outer)
            vector.index_add_(0, row_indices, delta * observations.values[:, None])
        return matrix, vector

    def _nre(self, time_indices: range) -> float:
        squared_error = torch.zeros((), device=self.device)
        squared_true = torch.zeros((), device=self.device)
        for time_index in time_indices:
            observations = self.slices[time_index]
            predicted = (
                self.user_factor[observations.users]
                * self.item_factor[observations.items]
                * self.time_factor[time_index]
            ).sum(dim=1)
            squared_error += (predicted - observations.values).square().sum()
            squared_true += observations.values.square().sum()
        return float(torch.sqrt(squared_error / squared_true).item())

    def state_dict(self) -> dict[str, Any]:
        slice_lengths = torch.as_tensor(
            [observations.values.numel() for observations in self.slices],
            dtype=torch.long,
            device=self.device,
        )
        slice_offsets = torch.cat(
            (
                torch.zeros(1, dtype=torch.long, device=self.device),
                slice_lengths.cumsum(dim=0),
            )
        )
        return {
            "num_users": self.num_users,
            "num_items": self.num_items,
            "config": self.config.__dict__,
            "user_factor": self.user_factor,
            "item_factor": self.item_factor,
            "time_factor": self.time_factor,
            "slice_offsets": slice_offsets,
            "slice_users": torch.cat(
                [observations.users for observations in self.slices]
            ),
            "slice_items": torch.cat(
                [observations.items for observations in self.slices]
            ),
            "slice_values": torch.cat(
                [observations.values for observations in self.slices]
            ),
            "helper_b": self.helper_b,
            "helper_c": self.helper_c,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.user_factor = state["user_factor"].to(self.device)
        self.item_factor = state["item_factor"].to(self.device)
        self.time_factor = state["time_factor"].to(self.device)
        offsets = state["slice_offsets"].tolist()
        users = state["slice_users"].to(self.device)
        items = state["slice_items"].to(self.device)
        values = state["slice_values"].to(self.device)
        self.slices = [
            SliceObservations(
                users=users[offsets[index]:offsets[index + 1]],
                items=items[offsets[index]:offsets[index + 1]],
                values=values[offsets[index]:offsets[index + 1]],
            )
            for index in range(len(offsets) - 1)
        ]
        self.helper_b = [value.to(self.device) for value in state["helper_b"]]
        self.helper_c = [value.to(self.device) for value in state["helper_c"]]
