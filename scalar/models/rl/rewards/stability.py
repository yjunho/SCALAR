"""Reward terms for stable slab units."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from itertools import chain

import numpy as np
import torch
from ase import Atoms
from pymatgen.io.ase import AseAtomsAdaptor
from torch import Tensor

from scalar.evaluation.energy.convex_hull import ConvexHull, mp2020_correction
from scalar.evaluation.energy.sevennet import EnergyFunction
from scalar.evaluation.energy.surface_energy import surface_energy
from scalar.evaluation.metrics.bulk_stability import bulk_energy_above_hull
from scalar.evaluation.pipeline import MAX_BEAH, MAX_SEAH
from scalar.evaluation.surface.slab_unit_to_slab import build_slab
from scalar.evaluation.surface.terminations import terminations
from scalar.models.rl.rewards.total import Samples, scale
from scalar.models.surrogate.module import Surrogate

# Slab units with these energies above hull or higher ones get the lowest value.
WORST_BEAH = 1.0  # eV/atom
WORST_SEAH = 1.0  # J/m^2


class BulkStability:
    """Reward for a low bulk energy above hull (bEAH).

    Args:
        energies: Function that computes the PBE energies of structures in eV.
        hull: Convex hull of energies that are corrected as in the Materials Project.
        map_function: Function that applies another one to many items, such as the `map`
            method of a process pool.
    """

    def __init__(
        self,
        energies: EnergyFunction,
        hull: ConvexHull,
        map_function: Callable[..., Iterable] = map,
    ) -> None:
        self.energies = energies
        self.hull = hull
        self.map_function = map_function

    def __call__(self, samples: Samples) -> tuple[Tensor, dict[str, float]]:
        """Compute the term.

        Args:
            samples: The generated slab units.

        Returns:
            Values from 0 to 1, shape (units,), and the median bEAH in eV/atom with the
            fraction of slab units that meet the criterion of the evaluation.
        """
        energies = np.array(self.energies(samples.atoms))
        energies += list(self.map_function(_correction, samples.atoms))
        beah = bulk_energy_above_hull(samples.atoms, energies, self.hull)
        excess = torch.from_numpy(beah).float().nan_to_num(WORST_BEAH)
        statistics = {
            "median_beah": float(np.nanmedian(beah)),
            "stable_bulk": float(np.mean(beah < MAX_BEAH)),
        }
        return scale(-excess.clamp(max=WORST_BEAH) / WORST_BEAH), statistics


class SurfaceStability:
    """Reward for a low surface energy above hull (sEAH).

    The energies of the other terminations are calculated. Those of other orientations
    would take too long and enter through a surrogate for the Wulff reference energy.

    Args:
        energies: Function that computes the RPBE energies of structures in eV.
        surrogate: Surrogate for the Wulff reference energy.
        map_function: Function that applies another one to many items, such as the `map`
            method of a process pool.
    """

    def __init__(
        self,
        energies: EnergyFunction,
        surrogate: Surrogate,
        map_function: Callable[..., Iterable] = map,
    ) -> None:
        self.energies = energies
        self.surrogate = surrogate
        self.map_function = map_function

    def __call__(self, samples: Samples) -> tuple[Tensor, dict[str, float]]:
        """Compute the term.

        Args:
            samples: The generated slab units.

        Returns:
            Values from 0 to 1, shape (units,), and the median sEAH in J/m^2 with the
            fraction of slab units that meet the criterion of the evaluation.
        """
        gamma, gamma_min = self._surface_energies(samples.atoms)
        gamma_ref = self.surrogate.predict(samples.slab_units)[:, 0].cpu()
        termination_term = (gamma - gamma_min).float()
        orientation_term = (gamma_min.float() - gamma_ref).clamp(min=0.0)
        seah = termination_term + orientation_term
        excess = seah.nan_to_num(WORST_SEAH).clamp(max=WORST_SEAH)
        statistics = {
            "median_seah": float(seah.nanmedian()),
            "stable_surface": float((seah < MAX_SEAH).float().mean()),
        }
        return scale(-excess / WORST_SEAH), statistics

    def _surface_energies(self, slab_units: list[Atoms]) -> tuple[Tensor, Tensor]:
        """Compute the energy of each surface and the lowest one of its orientation.

        Energies of zero or less have no physical meaning and count as missing.
        """
        slabs = list(self.map_function(_slabs, slab_units))
        structures = chain(
            *([bulk, *cuts] for bulk, cuts in zip(slab_units, slabs, strict=True))
        )
        energies = iter(self.energies(structures))
        results = []
        for bulk, cuts in zip(slab_units, slabs, strict=True):
            bulk_energy = next(energies) / len(bulk)
            gammas = [surface_energy(cut, next(energies), bulk_energy) for cut in cuts]
            positive = [gamma for gamma in gammas if gamma > 0]
            own = gammas[0] if gammas[0] > 0 else np.nan
            results.append((own, min(positive, default=np.nan)))
        return torch.tensor(results, dtype=torch.float64).unbind(dim=1)


def _correction(slab_unit: Atoms) -> float:
    return mp2020_correction(AseAtomsAdaptor.get_structure(slab_unit))


def _slabs(slab_unit: Atoms) -> list[Atoms]:
    """Build the slabs of all terminations. The first one is that of the slab unit."""
    return [build_slab(cut) for cut in terminations(slab_unit)]
