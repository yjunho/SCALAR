"""Reward terms for slab units with a low overpotential."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor

from scalar.data.slab_units import ADSORBATES
from scalar.evaluation.adsorption.pool import SearchPool
from scalar.evaluation.adsorption.relaxation import most_stable
from scalar.evaluation.energy.electrochemistry import (
    REACTIONS,
    free_energies,
    overpotential,
)
from scalar.evaluation.pipeline import adsorption_searches
from scalar.models.rl.rewards.total import Samples, scale
from scalar.models.surrogate.module import Surrogate

# Slab units with this overpotential or a higher one get the lowest value.
WORST_OVERPOTENTIAL = 3.0  # V
# Adsorption free energy of O on Ag(111), which lies near the boundary between surfaces
# that reduce O2 to H2O2 and those that reduce it to water.
SELECTIVE_O_ENERGY = 1.82  # eV
# Number of loops after which the processes for relaxations are replaced, because the
# library for the dispersion corrections does not free all its memory.
RESTART_INTERVAL = 5


class Overpotential:
    """Reward for a low overpotential, with adsorption energies from a surrogate.

    Args:
        reaction: "her", "orr2e", "oer" or "orr4e".
        surrogate: Surrogate for the adsorption energies.
    """

    def __init__(self, reaction: str, surrogate: Surrogate) -> None:
        self.reaction = reaction
        self.surrogate = surrogate

    def __call__(self, samples: Samples) -> tuple[Tensor, dict[str, float]]:
        """Compute the term.

        Args:
            samples: The generated slab units.

        Returns:
            Values from 0 to 1, shape (units,), and the median overpotential in V.
        """
        gmae = self.surrogate.predict(samples.slab_units).cpu()
        return _reward(self.reaction, gmae)


class RelaxedOverpotential:
    """Reward for a low overpotential, with adsorption energies from relaxations.

    Args:
        reaction: "her", "orr2e", "oer" or "orr4e".
        pool: Processes that relax the adsorbates.
        configurations: Numbers of initial configurations at high-symmetry sites and at
            random positions for each adsorbate. Those that the reaction does not need
            are not used.
    """

    def __init__(
        self,
        reaction: str,
        pool: SearchPool,
        configurations: Mapping[str, tuple[int, int]],
    ) -> None:
        self.reaction = reaction
        self.pool = pool
        adsorbates = set(REACTIONS[reaction])
        if reaction == "orr2e":
            # The energy of O determines the selectivity.
            adsorbates.add("O")
        self.configurations = {
            adsorbate: numbers
            for adsorbate, numbers in configurations.items()
            if adsorbate in adsorbates
        }

    def __call__(self, samples: Samples) -> tuple[Tensor, dict[str, float]]:
        """Compute the term.

        Args:
            samples: The generated slab units.

        Returns:
            Values from 0 to 1, shape (units,), and the median overpotential in V.
        """
        if samples.loop % RESTART_INTERVAL == 0:
            self.pool.restart()
        seed = samples.loop * len(samples.atoms)
        searches = adsorption_searches(samples.atoms, self.configurations, seed)
        keys = list(searches)
        shape = (len(samples.atoms), len(ADSORBATES))
        gmae = torch.full(shape, torch.nan, dtype=torch.float64)
        for position, configurations in self.pool.run(list(searches.values())):
            unit, adsorbate = keys[position]
            best = most_stable(configurations)
            if best is not None:
                gmae[unit, ADSORBATES.index(adsorbate)] = best.energy
        return _reward(self.reaction, gmae)


def _reward(reaction: str, gmae: Tensor) -> tuple[Tensor, dict[str, float]]:
    """Convert adsorption energies, of which some may be NaN, to values of the term."""
    eta = overpotential(reaction, gmae.double())
    statistics = {"median_overpotential": float(eta.nanmedian())}
    excess = eta.nan_to_num(WORST_OVERPOTENTIAL).clamp(max=WORST_OVERPOTENTIAL)
    values = -excess.to(gmae.dtype) / WORST_OVERPOTENTIAL
    if reaction == "orr2e":
        # Surfaces that bind O strongly break the O-O bond and form water instead.
        o_energy = free_energies(gmae.double())[:, ADSORBATES.index("O")]
        selectivity = (o_energy / SELECTIVE_O_ENERGY).clamp(0.0, 1.0).nan_to_num(0.0)
        values = (1.0 + values) * selectivity.to(gmae.dtype) - 1.0
    return scale(values.float()), statistics
