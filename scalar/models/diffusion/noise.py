"""Sources of the noise that sampling starts from and adds in every step."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import torch
from torch import Tensor

from scalar.models.layers import pad


class RandomNoise:
    """Noise from one stream of random numbers.

    Args:
        generator: The stream, on the device of the model. By default the global one is
            used.
    """

    def __init__(self, generator: torch.Generator | None = None) -> None:
        self.generator = generator

    def start(self, is_atom: Tensor, latent_dim: int) -> Tensor:
        """Draw the latent vectors that sampling starts from.

        Args:
            is_atom: Mask from `scalar.models.layers.atom_mask`.
            latent_dim: Length of a latent vector.

        Returns:
            Noise with zeros as padding, shape (units, most atoms, latent_dim).
        """
        shape = (int(is_atom.sum()), latent_dim)
        noise = torch.randn(shape, device=is_atom.device, generator=self.generator)
        return pad(noise, is_atom)

    def step(self, latents: Tensor, is_atom: Tensor, step: int, guided: bool) -> Tensor:
        """Draw the noise of one step.

        Args:
            latents: Latent vectors before the step, shape
                (units, most atoms, latent_dim).
            is_atom: Mask from `scalar.models.layers.atom_mask`.
            step: Index of the step.
            guided: Whether the sampling is guided toward targets.

        Returns:
            Noise in the shape of `latents`.
        """
        # Guided sampling denoises every slab unit twice, with and without targets.
        # Noise is drawn for both, although only the first half is used.
        copies = 2 if guided else 1
        shape = (copies * len(latents), *latents.shape[1:])
        noise = torch.randn(shape, device=latents.device, generator=self.generator)
        return noise[: len(latents)] * is_atom[..., None]


class SharedNoise:
    """Noise that depends only on a seed per slab unit.

    Slab units with the same seed and number of atoms receive the same noise, so that
    they differ only through their targets.

    Args:
        seeds: Seed of each slab unit.
    """

    def __init__(self, seeds: Sequence[int]) -> None:
        self.seeds = list(seeds)

    def start(self, is_atom: Tensor, latent_dim: int) -> Tensor:
        """Draw the latent vectors that sampling starts from.

        Args:
            is_atom: Mask from `scalar.models.layers.atom_mask`.
            latent_dim: Length of a latent vector.

        Returns:
            Noise with zeros as padding, shape (units, most atoms, latent_dim).
        """
        return self._draw(is_atom, latent_dim, step=-1)

    def step(self, latents: Tensor, is_atom: Tensor, step: int, guided: bool) -> Tensor:
        """Draw the noise of one step.

        Args:
            latents: Latent vectors before the step, shape
                (units, most atoms, latent_dim).
            is_atom: Mask from `scalar.models.layers.atom_mask`.
            step: Index of the step.
            guided: Whether the sampling is guided toward targets.

        Returns:
            Noise in the shape of `latents`.
        """
        return self._draw(is_atom, latents.shape[-1], step)

    def _draw(self, is_atom: Tensor, latent_dim: int, step: int) -> Tensor:
        noise = torch.zeros(*is_atom.shape, latent_dim)
        drawn = {}
        for unit, key in enumerate(
            zip(self.seeds, is_atom.sum(dim=1).tolist(), strict=True)
        ):
            if key not in drawn:
                seed, num_atoms = key
                digest = hashlib.blake2b(f"{seed}:{step}".encode(), digest_size=8)
                generator = torch.Generator()
                generator.manual_seed(int(digest.hexdigest(), 16) % 2**63)
                shape = (num_atoms, latent_dim)
                drawn[key] = torch.randn(shape, generator=generator)
            noise[unit, : key[1]] = drawn[key]
        return noise.to(is_atom.device)
