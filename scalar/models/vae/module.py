"""Variational autoencoder between slab units and latent vectors, one per atom."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from lightning import LightningModule
from torch import Tensor, nn

from scalar.data.slab_units import SlabUnits
from scalar.models.layers import atom_mask
from scalar.models.vae.decoder import Decoder, Reconstruction
from scalar.models.vae.encoder import Encoder, Posterior
from scalar.utils.optimization import adamw


class VAE(LightningModule):
    """Encode slab units as latent vectors and decode them again.

    Args:
        latent_dim: Length of a latent vector.
        width: Width of the transformers.
        num_heads: Number of attention heads.
        num_layers: Number of layers in the encoder and in the decoder.
        loss_weights: Weights of the losses "elements", "lengths", "angles",
            "frac_coords" and "kl".
        shift_probability: Probability that a training batch is translated in the plane
            of the surface.
        optimizer: Arguments of `scalar.utils.optimization.adamw`.
    """

    def __init__(
        self,
        latent_dim: int = 8,
        width: int = 512,
        num_heads: int = 8,
        num_layers: int = 8,
        loss_weights: Mapping[str, float] | None = None,
        shift_probability: float = 1.0,
        optimizer: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        # Lightning would find the names by itself, but it would mix them up with the
        # arguments of a diffusion model that builds its autoencoder.
        settings = {
            "latent_dim": latent_dim,
            "width": width,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "loss_weights": loss_weights,
            "shift_probability": shift_probability,
        }
        self.save_hyperparameters(settings)
        self.optimizer_settings = optimizer
        self.latent_dim = latent_dim
        self.encoder = Encoder(width, num_heads, num_layers)
        self.decoder = Decoder(width, num_heads, num_layers)
        self.to_posterior = nn.Linear(width, 2 * latent_dim, bias=False)
        self.from_latents = nn.Linear(latent_dim, width, bias=False)

    def encode(self, slab_units: SlabUnits) -> Posterior:
        """Encode slab units.

        Args:
            slab_units: The slab units.

        Returns:
            Distribution of the latent vector of each atom.
        """
        return Posterior(self.to_posterior(self.encoder(slab_units)))

    def decode(self, latents: Tensor, num_atoms: Tensor) -> Reconstruction:
        """Decode latent vectors.

        Args:
            latents: One latent vector per atom, shape (atoms, latent_dim).
            num_atoms: Number of atoms in each slab unit, shape (units,).

        Returns:
            The predicted slab units.
        """
        return self.decoder(self.from_latents(latents), num_atoms)

    def losses(
        self, slab_units: SlabUnits, predicted: Reconstruction, posterior: Posterior
    ) -> dict[str, Tensor]:
        """Compare predicted slab units with the true ones.

        Args:
            slab_units: The true slab units.
            predicted: Output of `decode`.
            posterior: Output of `encode`.

        Returns:
            Each loss before weighting, and their weighted sum under "loss".
        """
        difference = coordinate_difference(
            predicted.frac_coords, slab_units.frac_coords
        )
        losses = {
            "kl": posterior.kl_divergence().mean(),
            "elements": F.cross_entropy(
                predicted.element_scores, slab_units.atomic_numbers
            ),
            "lengths": F.mse_loss(predicted.scaled_lengths, slab_units.scaled_lengths),
            "angles": F.mse_loss(predicted.angles, torch.deg2rad(slab_units.angles)),
            "frac_coords": difference.pow(2).mean(),
        }
        weights = self.hparams.loss_weights
        losses["loss"] = sum(weights[name] * loss for name, loss in losses.items())
        return losses

    def training_step(self, slab_units: SlabUnits, batch_idx: int) -> Tensor:
        """Compute the loss of a training batch."""
        if torch.rand(()) < self.hparams.shift_probability:
            slab_units = slab_units.shifted_in_plane()
        posterior = self.encode(slab_units)
        predicted = self.decode(posterior.sample(), slab_units.num_atoms)
        losses = self.losses(slab_units, predicted, posterior)
        self._log("train", losses, len(slab_units))
        return losses["loss"]

    def validation_step(self, slab_units: SlabUnits, batch_idx: int) -> None:
        """Log the losses and the reconstruction error of a validation batch."""
        posterior = self.encode(slab_units)
        predicted = self.decode(posterior.mean, slab_units.num_atoms)
        losses = self.losses(slab_units, predicted, posterior)
        losses["rmsd"] = reconstruction_rmsd(slab_units, predicted)
        self._log("val", losses, len(slab_units))

    def _log(self, split: str, values: dict[str, Tensor], batch_size: int) -> None:
        named = {f"{split}/{name}": value for name, value in values.items()}
        self.log_dict(named, batch_size=batch_size, sync_dist=split == "val")

    def configure_optimizers(self) -> dict[str, Any]:
        """Build the optimizer and its learning rate schedule."""
        return adamw(self, **self.optimizer_settings)


def coordinate_difference(predicted: Tensor, true: Tensor) -> Tensor:
    """Subtract fractional coordinates that are periodic only in the surface plane.

    Args:
        predicted: Predicted coordinates, shape (atoms, 3).
        true: True coordinates, shape (atoms, 3).

    Returns:
        Differences, shape (atoms, 3). The first two are those to the nearest image.
    """
    difference = predicted - true
    in_plane = difference[:, :2] - torch.round(difference[:, :2])
    return torch.cat([in_plane, difference[:, 2:]], dim=1)


@torch.no_grad()
def reconstruction_rmsd(slab_units: SlabUnits, predicted: Reconstruction) -> Tensor:
    """Measure how far the predicted atoms are from the true ones.

    Args:
        slab_units: The true slab units. Their cells convert the differences to
            angstrom.
        predicted: The predicted slab units, with the atoms in the same order.

    Returns:
        Root-mean-square deviation in angstrom, averaged over the slab units.
    """
    unit = atom_mask(slab_units.num_atoms).nonzero(as_tuple=True)[0]
    difference = coordinate_difference(predicted.frac_coords, slab_units.frac_coords)
    shift = torch.einsum("ni,nij->nj", difference, slab_units.cell[unit])
    squares = shift.new_zeros(len(slab_units)).index_add_(
        0, unit, shift.pow(2).sum(dim=-1)
    )
    return (squares / slab_units.num_atoms).sqrt().mean()
