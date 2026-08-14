import numpy as np

from datasets.seq_tensor import SequentialTensorDataModule


def perturb_training_tensor(train_tensor, noise_ratio, noise_amplitude):
    """Perturb sampled training values by a bounded relative amplitude."""
    if not 0.0 <= noise_ratio <= 1.0:
        raise ValueError(f"noise_ratio must be within [0, 1], got {noise_ratio}")
    if not 0.0 <= noise_amplitude <= 1.0:
        raise ValueError(
            f"noise_amplitude must be within [0, 1], got {noise_amplitude}"
        )
    if not np.issubdtype(train_tensor.dtype, np.floating):
        raise TypeError(
            f"Training tensor must have a floating dtype, got {train_tensor.dtype}"
        )

    sampled_indices = np.flatnonzero(train_tensor)
    num_train_samples = sampled_indices.size
    num_noisy = int(round(num_train_samples * noise_ratio))
    if num_noisy == 0:
        return num_train_samples, 0

    noisy_indices = np.random.choice(
        sampled_indices, size=num_noisy, replace=False
    )
    factors = np.random.uniform(
        1.0 - noise_amplitude,
        1.0 + noise_amplitude,
        size=num_noisy,
    ).astype(train_tensor.dtype, copy=False)
    train_tensor.flat[noisy_indices] = train_tensor.flat[noisy_indices] * factors
    return num_train_samples, num_noisy


class NoisySequentialTensorDataModule(SequentialTensorDataModule):
    """Sequential data module that perturbs only sampled training values."""

    def __init__(self, config):
        super().__init__(config)
        self.num_train_samples, self.num_noisy = perturb_training_tensor(
            self.train_tensor, config.noise_ratio, config.noise_amplitude
        )
