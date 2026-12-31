"""Total reward of the slab units of an RL loop.

The total is a weighted sum of terms. All of them except the creativity are scaled to
values from 0 for the worst slab unit of the loop to 1 for the best one.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch
from ase import Atoms
from torch import Tensor

from scalar.data.slab_units import SlabUnits
from scalar.models.surrogate.sevennet_features import SevenNetFeaturizer

MIN_RANGE = 1e-4
# With fewer slab units the diversity terms are not defined.
MIN_SAMPLES = 3


@dataclass
class Samples:
    """Valid slab units of an RL loop.

    Attributes:
        slab_units: The slab units, with SevenNet features if a term needs them.
        atoms: The same slab units as ASE atoms.
        loop: Index of the loop.
    """

    slab_units: SlabUnits
    atoms: list[Atoms]
    loop: int


# A term returns one value per slab unit and named numbers for the training curves.
RewardTerm = Callable[[Samples], tuple[Tensor, dict[str, float]]]


class TotalReward:
    """Weighted sum of reward terms.

    Args:
        terms: The terms.
        weights: Weight of each term.
        featurizer: Computes the SevenNet features that the surrogates read. It can be
            left out if no term uses a surrogate.
    """

    def __init__(
        self,
        terms: Mapping[str, RewardTerm],
        weights: Mapping[str, float],
        featurizer: SevenNetFeaturizer | None = None,
    ) -> None:
        self.terms = terms
        self.weights = weights
        self.featurizer = featurizer

    def __call__(
        self, slab_units: SlabUnits, loop: int
    ) -> tuple[Tensor, dict[str, float]]:
        """Compute the rewards of generated slab units.

        Args:
            slab_units: All slab units of the loop.
            loop: Index of the loop.

        Returns:
            Reward of each slab unit, shape (units,), and numbers for the training
            curves.
        """
        atoms = slab_units.to_atoms()
        valid = torch.tensor(
            [unit is not None for unit in atoms], device=slab_units.cell.device
        )
        rewards = torch.zeros(len(atoms), device=valid.device)
        statistics = {"valid": float(valid.float().mean())}
        if valid.sum() >= MIN_SAMPLES:
            samples = Samples(
                slab_units.select(valid),
                [unit for unit in atoms if unit is not None],
                loop,
            )
            if self.featurizer is not None:
                samples.slab_units.features = self.featurizer(samples.slab_units)
            total = rewards[valid]
            for name, term in self.terms.items():
                values, details = term(samples)
                total += self.weights[name] * values.to(total.device)
                statistics |= details
            rewards[valid] = total
            rewards[~valid] = total.min()
        return rewards, {"reward": float(rewards.mean()), **statistics}


def scale(values: Tensor) -> Tensor:
    """Scale values linearly to the range from 0 to 1.

    Args:
        values: Values of all slab units of a loop, shape (units,).

    Returns:
        Scaled values. They are zero if all values are equal.
    """
    lowest, highest = values.min(), values.max()
    if highest - lowest < MIN_RANGE:
        return torch.zeros_like(values)
    return ((values - lowest) / (highest - lowest + MIN_RANGE)).clamp(0.0, 1.0)
