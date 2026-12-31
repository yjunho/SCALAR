"""Gaussian diffusion with a linear schedule and its DDIM sampler.

Adapted from https://github.com/openai/guided-diffusion.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch
from torch import Tensor, nn

NUM_TIMESTEPS = 1000


def alpha_bars() -> Tensor:
    """Compute the fraction of the variance that is signal at each time step.

    Returns:
        Cumulative products of (1 - beta) in 64-bit precision, shape (NUM_TIMESTEPS,).
    """
    betas = np.linspace(1e-4, 0.02, NUM_TIMESTEPS)
    return torch.from_numpy(np.cumprod(1.0 - betas))


class ForwardProcess(nn.Module):
    """Mix noise into latent vectors."""

    def __init__(self) -> None:
        super().__init__()
        alpha_bar = alpha_bars()
        self.register_buffer("signal", alpha_bar.sqrt().float(), persistent=False)
        self.register_buffer("noise", (1 - alpha_bar).sqrt().float(), persistent=False)

    def forward(self, latents: Tensor, noise: Tensor, timesteps: Tensor) -> Tensor:
        """Mix noise into latent vectors.

        Args:
            latents: Clean latent vectors, shape (units, most atoms, latent_dim).
            noise: Standard normal noise in the same shape.
            timesteps: Time step of each slab unit, shape (units,).

        Returns:
            Noisy latent vectors in the same shape.
        """
        signal_scale = self.signal[timesteps][:, None, None]
        noise_scale = self.noise[timesteps][:, None, None]
        return signal_scale * latents + noise_scale * noise


class DDIM:
    """Sampler that visits evenly spaced time steps.

    Args:
        num_steps: Number of steps. The time steps are the multiples of an integer, so
            that not every number is possible.
        stochasticity: Amount of new noise in every step, from 0 (none) to 1 (as much as
            in ancestral sampling).
        device: Device of the latent vectors.
    """

    def __init__(
        self, num_steps: int, stochasticity: float, device: str | torch.device
    ) -> None:
        stride = math.ceil(NUM_TIMESTEPS / num_steps)
        self.timesteps = range(0, NUM_TIMESTEPS, stride)
        if len(self.timesteps) != num_steps:
            possible = {
                math.ceil(NUM_TIMESTEPS / stride)
                for stride in range(1, NUM_TIMESTEPS + 1)
            }
            closest = min(possible, key=lambda number: abs(number - num_steps))
            raise ValueError(
                f"No integer stride gives {num_steps} steps. The closest choice is "
                f"{closest}."
            )
        alpha_bar = alpha_bars()[::stride]
        previous = torch.cat([alpha_bar.new_ones(1), alpha_bar[:-1]])
        self._signal = (1 / alpha_bar).sqrt().float().to(device)
        self._noise = (1 / alpha_bar - 1).sqrt().float().to(device)
        alpha_bar, previous = alpha_bar.float().to(device), previous.float().to(device)
        self.std = (
            stochasticity
            * ((1 - previous) / (1 - alpha_bar)).sqrt()
            * (1 - alpha_bar / previous).sqrt()
        )
        self._previous_signal = previous.sqrt()
        self._previous_noise = (1 - previous - self.std**2).sqrt()

    def __len__(self) -> int:
        """Return the number of steps."""
        return len(self.timesteps)

    def mean(
        self,
        predict_noise: Callable[[Tensor, Tensor], Tensor],
        latents: Tensor,
        step: int,
    ) -> Tensor:
        """Compute the mean of the next latent vectors. Their spread is `std[step]`.

        Args:
            predict_noise: Function of the latent vectors and time steps, such as the
                denoiser with a fixed condition.
            latents: Noisy latent vectors, shape (units, most atoms, latent_dim).
            step: Index of the step. Sampling runs from the last index to zero.

        Returns:
            Means in the shape of `latents`.
        """
        timesteps = torch.full(
            (len(latents),), self.timesteps[step], device=latents.device
        )
        scaled = self._signal[step] * latents
        clean = scaled - self._noise[step] * predict_noise(latents, timesteps)
        # Dividing back gives the predicted noise again. The detour repeats the rounding
        # of the original implementation, so that seeds stay reproducible.
        predicted_noise = (scaled - clean) / self._noise[step]
        return (
            clean * self._previous_signal[step]
            + self._previous_noise[step] * predicted_noise
        )
