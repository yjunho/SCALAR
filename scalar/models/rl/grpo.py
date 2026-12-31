"""Group relative policy optimization (GRPO) of the diffusion model.

The diffusion model is the policy, and each denoising step is one of its actions. The
reward of a slab unit is compared with those of its group, whose members have the same
number of atoms. Adapted from https://github.com/hspark1212/chemeleon2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW

from scalar.data.slab_units import SlabUnits
from scalar.models.diffusion.dit import DiT
from scalar.models.diffusion.gaussian_diffusion import DDIM
from scalar.models.diffusion.module import LatentDiffusion
from scalar.models.diffusion.noise import RandomNoise
from scalar.models.layers import atom_mask

MIN_STD = 1e-4


@dataclass
class Rollout:
    """Slab units from the policy and the path of their latent vectors.

    Attributes:
        slab_units: The generated slab units.
        is_atom: Mask from `scalar.models.layers.atom_mask`.
        condition: Embeddings of the missing targets, shape (units, width).
        latents: Latent vectors at the start and after each step, shape
            (num_steps + 1, units, most atoms, latent_dim).
        log_probs: Log probabilities of all steps except the last, which has no noise,
            shape (num_steps - 1, units).
    """

    slab_units: SlabUnits
    is_atom: Tensor
    condition: Tensor
    latents: Tensor
    log_probs: Tensor


class GRPO:
    """Trainer of the denoiser of a diffusion model.

    Args:
        policy: The diffusion model.
        anchor: Diffusion model that the policy has to stay close to.
        group_size: Number of slab units in a group.
        num_steps: Number of DDIM steps in which a slab unit is generated.
        num_minibatches: Number of parts of a rollout, each of which gives one update.
        learning_rate: Learning rate.
        clip_range: Largest relative change in the probability of a step that the loss
            still rewards.
        kl_weight: Weight of the Kullback-Leibler divergence from the anchor.
    """

    def __init__(
        self,
        policy: LatentDiffusion,
        anchor: LatentDiffusion,
        group_size: int = 64,
        num_steps: int = 50,
        num_minibatches: int = 2,
        learning_rate: float = 1e-5,
        clip_range: float = 1e-3,
        kl_weight: float = 0.04,
    ) -> None:
        self.policy = policy
        # Rollouts and updates have to run the same implementation of attention. In
        # evaluation mode PyTorch takes a faster one that rounds differently, which
        # would look like a change of the policy.
        self.denoiser = policy.denoiser.train()
        self.anchor = anchor.denoiser.eval()
        self.sampler = DDIM(num_steps, stochasticity=1.0, device=policy.device)
        self.optimizer = AdamW(
            self.denoiser.parameters(), lr=learning_rate, weight_decay=0.0
        )
        self.group_size = group_size
        self.num_minibatches = num_minibatches
        self.clip_range = clip_range
        self.kl_weight = kl_weight

    def state_dict(self) -> dict[str, Any]:
        """Return the state of the training for a checkpoint."""
        return {
            "denoiser": self.denoiser.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Take the state of the training from a checkpoint."""
        self.denoiser.load_state_dict(state_dict["denoiser"])
        self.optimizer.load_state_dict(state_dict["optimizer"])

    @torch.no_grad()
    def rollout(self, num_atoms: Tensor, noise: RandomNoise) -> Rollout:
        """Generate slab units without targets.

        Args:
            num_atoms: Number of atoms in each slab unit, shape (units,). The members of
                a group follow one another.
            noise: Source of the noise.

        Returns:
            The slab units and what an update needs to know about their generation.
        """
        num_atoms = num_atoms.to(self.policy.device)
        is_atom = atom_mask(num_atoms)
        condition = self.policy.conditioner({}, len(num_atoms))
        latents = [noise.start(is_atom, self.policy.vae.latent_dim)]
        log_probs = []
        for step in reversed(range(len(self.sampler))):
            mean = self._mean(self.denoiser, latents[-1], condition, is_atom, step)
            new_noise = noise.step(latents[-1], is_atom, step, guided=False)
            latents.append(mean + self.sampler.std[step] * new_noise)
            if step > 0:
                log_probs.append(self._log_prob(latents[-1], mean, is_atom, step))
        slab_units = self.policy.decode(latents[-1][is_atom], num_atoms)
        return Rollout(
            slab_units,
            is_atom,
            condition,
            torch.stack(latents),
            torch.stack(log_probs),
        )

    def update(self, rollout: Rollout, rewards: Tensor) -> dict[str, float]:
        """Make steps with high rewards more likely.

        Args:
            rollout: The latest rollout.
            rewards: Reward of each slab unit, shape (units,).

        Returns:
            The fraction of the probabilities that changed by more than the clip range,
            "clip_fraction", and the divergence from the anchor, "kl_divergence".
        """
        advantages = torch.cat(
            [_standardize(group) for group in rewards.split(self.group_size)]
        )
        statistics = []
        for units in torch.arange(len(rewards)).chunk(self.num_minibatches):
            self.optimizer.zero_grad()
            for index in range(len(rollout.log_probs)):
                loss, clipped, divergence = self._loss(
                    rollout, units, advantages[units], index
                )
                (loss / len(self.sampler)).backward()
                statistics.append(torch.stack([clipped, divergence]))
            clip_grad_norm_(self.denoiser.parameters(), max_norm=1.0)
            self.optimizer.step()
        clip_fraction, kl_divergence = torch.stack(statistics).mean(dim=0).tolist()
        return {"clip_fraction": clip_fraction, "kl_divergence": kl_divergence}

    def _loss(
        self, rollout: Rollout, units: Tensor, advantages: Tensor, index: int
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute the loss of a step, its clipped fraction and its divergence."""
        step = len(self.sampler) - 1 - index
        before, after = rollout.latents[index : index + 2, units]
        condition, is_atom = rollout.condition[units], rollout.is_atom[units]
        mean = self._mean(self.denoiser, before, condition, is_atom, step)
        log_prob = self._log_prob(after, mean, is_atom, step)
        ratio = torch.exp(log_prob - rollout.log_probs[index, units])
        clipped = ratio.clamp(1.0 - self.clip_range, 1.0 + self.clip_range)
        gain = torch.min(ratio * advantages, clipped * advantages)
        with torch.no_grad():
            anchor_mean = self._mean(self.anchor, before, condition, is_atom, step)
        variance = self.sampler.std[step] ** 2
        divergence = _average((mean - anchor_mean) ** 2 / (2.0 * variance), is_atom)
        loss = (self.kl_weight * divergence - gain).mean()
        is_clipped = (ratio - 1.0).abs() > self.clip_range
        return loss, is_clipped.float().mean(), divergence.detach().mean()

    def _mean(
        self,
        denoiser: DiT,
        latents: Tensor,
        condition: Tensor,
        is_atom: Tensor,
        step: int,
    ) -> Tensor:
        return self.sampler.mean(
            lambda x, timesteps: denoiser(x, timesteps, condition, is_atom),
            latents,
            step,
        )

    def _log_prob(
        self, latents: Tensor, mean: Tensor, is_atom: Tensor, step: int
    ) -> Tensor:
        std = self.sampler.std[step]
        squares = ((latents - mean) / std) ** 2
        log_density = -0.5 * (torch.log(2 * torch.pi * std**2) + squares)
        return _average(log_density, is_atom)


def _average(values: Tensor, is_atom: Tensor) -> Tensor:
    """Average over the atoms and the latent dimensions of each slab unit."""
    sums = (values * is_atom[..., None]).sum(dim=(1, 2))
    return sums / (is_atom.sum(dim=1) * values.shape[2])


def _standardize(rewards: Tensor) -> Tensor:
    """Scale the rewards of a group to zero mean and unit variance."""
    std = rewards.std()
    if std < MIN_STD:
        return torch.zeros_like(rewards)
    return (rewards - rewards.mean()) / (std + MIN_STD)
