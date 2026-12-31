"""Latent diffusion model that generates slab units."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import torch
from lightning import LightningModule
from torch import Tensor

from scalar.data.slab_units import SlabUnits, cell_vectors, length_scale
from scalar.models.diffusion.conditioning import Conditioner
from scalar.models.diffusion.dit import DiT
from scalar.models.diffusion.gaussian_diffusion import (
    DDIM,
    NUM_TIMESTEPS,
    ForwardProcess,
)
from scalar.models.diffusion.noise import RandomNoise, SharedNoise
from scalar.models.layers import atom_mask, pad
from scalar.models.vae.module import VAE
from scalar.utils.optimization import adamw


class LatentDiffusion(LightningModule):
    """Diffusion model over the latent vectors of a trained autoencoder.

    Args:
        vae: Constructor arguments of the autoencoder. Its weights are stored with the
            model and are not trained.
        latent_std: Standard deviation of the latent vectors in the training set.
        target_statistics: Mean and standard deviation of the numeric targets in the
            training set, as `Conditioner` expects them.
        width: Width of the denoiser.
        num_heads: Number of attention heads of the denoiser.
        num_layers: Number of transformer blocks of the denoiser.
        embedding_dim: Width of the embedding of one target channel.
        drop_channel: Probability that one target channel is dropped in training.
        drop_all: Probability that all targets of a slab unit are dropped in training.
        shift_probability: Probability that a training batch is translated in the plane
            of the surface.
        optimizer: Arguments of `scalar.utils.optimization.adamw`.
    """

    def __init__(
        self,
        vae: Mapping[str, Any],
        latent_std: float,
        target_statistics: Mapping[str, Mapping[str, list[float]]],
        width: int = 768,
        num_heads: int = 12,
        num_layers: int = 12,
        embedding_dim: int = 128,
        drop_channel: float = 0.15,
        drop_all: float = 0.10,
        shift_probability: float = 1.0,
        optimizer: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore="optimizer")
        self.optimizer_settings = optimizer
        self.vae = VAE(**vae).eval().requires_grad_(False)
        # The conditioner is created first, because the order in which the networks draw
        # random numbers decides their initial weights.
        conditioner = Conditioner(
            width, embedding_dim, target_statistics, drop_channel, drop_all
        )
        self.denoiser = DiT(self.vae.latent_dim, width, num_heads, num_layers)
        self.conditioner = conditioner
        self.forward_process = ForwardProcess()
        self.register_buffer("latent_std", torch.tensor(latent_std), persistent=False)

    def train(self, mode: bool = True) -> LatentDiffusion:
        """Switch the training mode of all parts except the autoencoder.

        Args:
            mode: Whether the model is trained or evaluated.

        Returns:
            The model.
        """
        super().train(mode)
        self.vae.eval()
        return self

    def _loss(self, slab_units: SlabUnits, training: bool) -> Tensor:
        if training and torch.rand(()) < self.hparams.shift_probability:
            slab_units = slab_units.shifted_in_plane()
        is_atom = atom_mask(slab_units.num_atoms)
        # The latent vectors are computed in full precision, as they are in generation.
        with torch.no_grad(), torch.autocast(self.device.type, enabled=False):
            latents = self.vae.encode(slab_units).sample() / self.latent_std
        latents = pad(latents, is_atom)
        timesteps = torch.randint(
            NUM_TIMESTEPS, (len(slab_units),), device=latents.device
        )
        targets = {**slab_units.targets, "elements": slab_units.element_sets()}
        condition = self.conditioner(targets, len(slab_units), training)
        noise = torch.randn_like(latents) * is_atom[..., None]
        noisy = self.forward_process(latents, noise, timesteps)
        error = noise - self.denoiser(noisy, timesteps, condition, is_atom)
        per_unit = error.pow(2).sum(dim=(1, 2)) / (
            slab_units.num_atoms * self.vae.latent_dim
        )
        return per_unit.mean()

    def training_step(self, slab_units: SlabUnits, batch_idx: int) -> Tensor:
        """Compute the loss of a training batch."""
        loss = self._loss(slab_units, training=True)
        self.log("train/loss", loss, batch_size=len(slab_units), prog_bar=True)
        return loss

    def validation_step(self, slab_units: SlabUnits, batch_idx: int) -> None:
        """Log the loss of a validation batch."""
        loss = self._loss(slab_units, training=False)
        self.log("val/loss", loss, batch_size=len(slab_units), sync_dist=True)

    def configure_optimizers(self) -> dict[str, Any]:
        """Build the optimizer and its learning rate schedule."""
        return adamw(self, **self.optimizer_settings)

    @torch.no_grad()
    def sample(
        self,
        num_atoms: Tensor,
        targets: Mapping[str, Tensor] | None = None,
        guidance_scale: float | None = None,
        num_steps: int = 250,
        stochasticity: float = 1.0,
        noise: RandomNoise | SharedNoise | None = None,
    ) -> SlabUnits:
        """Generate slab units.

        Args:
            num_atoms: Number of atoms in each slab unit, shape (units,).
            targets: Requested properties, as `Conditioner` expects them.
            guidance_scale: Strength of classifier-free guidance toward the targets.
                None samples without guidance.
            num_steps: Number of DDIM steps.
            stochasticity: Amount of new noise per step, from 0 to 1.
            noise: Source of the noise. By default the global random numbers are used.

        Returns:
            The generated slab units.
        """
        noise = noise or RandomNoise()
        sampler = DDIM(num_steps, stochasticity, self.device)
        num_atoms = num_atoms.to(self.device)
        is_atom = atom_mask(num_atoms)
        condition = self.conditioner(targets or {}, len(num_atoms))
        nothing = self.conditioner.without_targets().expand_as(condition)

        def predict_noise(latents: Tensor, timesteps: Tensor) -> Tensor:
            if guidance_scale is None:
                return self.denoiser(latents, timesteps, condition, is_atom)
            predicted, unguided = self.denoiser(
                latents.repeat(2, 1, 1),
                timesteps.repeat(2),
                torch.cat([condition, nothing]),
                is_atom.repeat(2, 1),
            ).chunk(2)
            return unguided + guidance_scale * (predicted - unguided)

        latents = noise.start(is_atom, self.vae.latent_dim)
        for step in reversed(range(num_steps)):
            mean = sampler.mean(predict_noise, latents, step)
            new_noise = noise.step(latents, is_atom, step, guidance_scale is not None)
            latents = mean + sampler.std[step] * new_noise
        return self.decode(latents[is_atom], num_atoms)

    @torch.no_grad()
    def decode(self, latents: Tensor, num_atoms: Tensor) -> SlabUnits:
        """Convert generated latent vectors to slab units.

        Args:
            latents: Latent vectors after the last step, shape (atoms, latent_dim).
            num_atoms: Number of atoms in each slab unit, shape (units,).

        Returns:
            The slab units. A cell that cannot exist is filled with NaN.
        """
        predicted = self.vae.decode(latents * self.latent_std, num_atoms)
        # Only the in-plane coordinates are periodic. The top atoms can lie at exactly
        # 1.0 along c, and wrapping would move them to the bottom.
        frac_coords = predicted.frac_coords.clone()
        frac_coords[:, :2] = torch.remainder(frac_coords[:, :2], 1.0)
        lengths = predicted.scaled_lengths * length_scale(num_atoms)
        angles = torch.rad2deg(predicted.angles)
        cells = [
            cell_vectors(*cell)
            for cell in zip(lengths.tolist(), angles.tolist(), strict=True)
        ]
        return SlabUnits(
            atomic_numbers=predicted.element_scores.argmax(dim=-1),
            frac_coords=frac_coords,
            num_atoms=num_atoms,
            cell=torch.from_numpy(np.stack(cells)).to(lengths),
            lengths=lengths,
            angles=angles,
        )


@torch.no_grad()
def latent_std(vae: VAE, batches: Iterable[SlabUnits]) -> float:
    """Measure the scale of the latent vectors, which the diffusion model divides out.

    Args:
        vae: The trained autoencoder.
        batches: Slab units of the training set.

    Returns:
        Square root of the variance averaged over the components of a latent vector.
    """
    total = torch.zeros(2, vae.latent_dim, dtype=torch.float64, device=vae.device)
    count = 0
    for slab_units in batches:
        latents = vae.encode(slab_units.to(vae.device)).sample().double()
        total += torch.stack([latents.sum(dim=0), latents.pow(2).sum(dim=0)])
        count += len(latents)
    mean, mean_square = total / count
    return float((mean_square - mean.pow(2)).mean().sqrt())
