"""Strict-causal adapter of the author-supplied NMMF-Stream network.

The four source files supplied by the author remain untouched in this
directory.  This module reproduces their active ``ae_tm_new.train`` branch
and changes only data exposure: callers provide a chronological train-only
matrix window and train-only CPC negatives.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def author_nonzero_position(inputs: torch.Tensor) -> torch.Tensor:
    """Exact ``util.get_not_zero_position`` from the supplied source."""

    return torch.clamp(torch.clamp(torch.abs(inputs), 0, 1e-32) * 1e36, 0, 1)


def author_missed_mse(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Exact ``loss.MissedMSE.forward`` including its full-matrix mean."""

    source = source.reshape(-1)
    target = target.reshape(-1)
    observed = author_nonzero_position(target)
    return torch.mean(torch.square(source * observed - target))


def author_relative_error(
    source: torch.Tensor,
    target: torch.Tensor,
    bias: float = 1.0,
) -> torch.Tensor:
    """Exact ``loss.RelativeErrorLoss.forward`` including full-matrix mean."""
    source = source.reshape(-1)
    target = target.reshape(-1)
    observed = author_nonzero_position(target)
    masked_source = source * observed
    shifted_target = target + (1 - observed)
    relative = torch.abs(masked_source - shifted_target) / torch.abs(
        masked_source + shifted_target + bias
    )
    return torch.mean(relative * observed)


class MatrixEncoder(nn.Module):
    """Author ``Encoder`` with the original four Linear/ReLU blocks."""

    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        self.input_dim = int(input_dim)
        self.linear1 = nn.Linear(self.input_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.linear3 = nn.Linear(hidden_dim, latent_dim)
        self.linear4 = nn.Linear(latent_dim, latent_dim)

    def forward(self, matrices: torch.Tensor) -> torch.Tensor:
        x = matrices.reshape(-1, self.input_dim)
        x = F.relu(self.linear1(x))
        x = F.relu(self.linear2(x))
        x = F.relu(self.linear3(x))
        return F.relu(self.linear4(x))


class MatrixDecoder(nn.Module):
    """Author ``Decoder`` using the active training branch's 2D latent input."""

    def __init__(self, latent_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.linear1 = nn.Linear(2 * latent_dim, hidden_dim)
        self.linear12 = nn.Linear(hidden_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.linear1(latents))
        x = F.relu(self.linear12(x))
        return torch.sigmoid(self.linear2(x))


class NMMFStreamOnline(nn.Module):
    """Author network with one legal update on a current train-only slice."""

    def __init__(
        self,
        *,
        num_users: int,
        num_items: int,
        window: int,
        latent_dim: int,
        hidden_dim: int,
        gru_layers: int,
        negative_samples: int,
        learning_rate: float,
        device: torch.device,
    ):
        super().__init__()

        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.window = int(window)
        self.latent_dim = int(latent_dim)
        self.negative_samples = int(negative_samples)
        self.device = device
        self.num_nodes = self.num_users * self.num_items

        self.encoder = MatrixEncoder(self.num_nodes, hidden_dim, self.latent_dim)
        self.decoder = MatrixDecoder(self.latent_dim, hidden_dim, self.num_nodes)
        self.gru = nn.GRU(
            input_size=self.latent_dim,
            hidden_size=self.latent_dim,
            num_layers=int(gru_layers),
            batch_first=True,
        )

        # The author source owns three separate Adam instances at lr=0.0007.
        self.encoder_optimizer = torch.optim.Adam(self.encoder.parameters(), lr=learning_rate)
        self.decoder_optimizer = torch.optim.Adam(self.decoder.parameters(), lr=learning_rate)
        self.gru_optimizer = torch.optim.Adam(self.gru.parameters(), lr=learning_rate)

    def _encode_for_prediction(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = history.shape[0]
        encoded = self.encoder(history).reshape(batch_size, self.window, self.latent_dim)
        context = self.gru(encoded[:, :-1, :])[0][:, -1, :]
        return encoded[:, -1, :], context

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        current, context = self._encode_for_prediction(history)
        return self.decoder(torch.cat((current, context), dim=-1)).reshape(
            -1, self.num_users, self.num_items
        )

    def online_update(
        self,
        *,
        history: torch.Tensor,
        target_train: torch.Tensor,
        negative_matrices: torch.Tensor,
        epoch_index: int,
        total_epochs: int,
    ) -> dict[str, float]:
        """Run the author discriminator and generator update once.

        ``epoch_index`` is the source epoch used in
        ``a = 1 - epoch / epochs``.  The runner makes the loop causal by
        processing all source epochs for one time slice before moving to the
        next slice; it does not alter this coefficient.
        """

        batch_size = history.shape[0]
        self.train()

        # This is the same single encoder call as the source:
        # encoder(torch.cat([negative_set, batch_miss])).
        z_set = self.encoder(
            torch.cat((negative_matrices, history), dim=1)
        ).reshape(batch_size, self.negative_samples + self.window, self.latent_dim)
        history_latents = z_set[:, self.negative_samples:-1, :]
        context = self.gru(history_latents)[0][:, -1, :]
        candidate_latents = torch.cat(
            (z_set[:, :self.negative_samples, :], z_set[:, -1:, :]), dim=1
        )
        logits = torch.bmm(candidate_latents, context.unsqueeze(-1)).squeeze(-1)
        author_softmax = F.softmax(logits, dim=-1)
        discriminator_loss = -torch.mean(
            torch.log(author_softmax[:, -1] / torch.sum(author_softmax, dim=-1))
        )

        # Reassignment to detached names happens after CPC logits have been
        # built in the original source.  Thus CPC updates encoder/GRU while the
        # decoder sees the pre-update detached current representation.
        decoder_current = z_set[:, -1, :].detach()
        decoder_context = context.detach()
        self.encoder_optimizer.zero_grad(set_to_none=True)
        self.gru_optimizer.zero_grad(set_to_none=True)
        discriminator_loss.backward()
        self.encoder_optimizer.step()
        self.gru_optimizer.step()

        prediction = self.decoder(
            torch.cat((decoder_current, decoder_context), dim=-1)
        ).reshape(batch_size, self.num_users, self.num_items)
        mse_loss = author_missed_mse(prediction, target_train)
        relative_loss = author_relative_error(prediction, target_train)
        mse_weight = 1.0 - float(epoch_index) / float(total_epochs)
        reconstruction_loss = (
            (1.0 - mse_weight) * relative_loss + mse_weight * mse_loss
        )
        self.decoder_optimizer.zero_grad(set_to_none=True)
        reconstruction_loss.backward()
        self.decoder_optimizer.step()

        return {
            "cpc_loss": float(discriminator_loss.detach().cpu()),
            "mse_loss": float(mse_loss.detach().cpu()),
            "relative_loss": float(relative_loss.detach().cpu()),
            "reconstruction_loss": float(reconstruction_loss.detach().cpu()),
            "mse_weight": mse_weight,
        }

    @torch.inference_mode()
    def predict(self, history: torch.Tensor) -> torch.Tensor:
        self.eval()
        return self(history)


def state_dict_to_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    """Save final model weights without retaining the accelerator buffers."""

    return {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
