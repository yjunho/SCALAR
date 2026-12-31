"""Surface energy above hull (sEAH).

The sEAH is the energy of a surface above the lowest energy that competing surfaces of
the same parent bulk attain. A surface can lower its energy by changing its termination
or by forming facets of other orientations.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import chain

import numpy as np
from ase import Atoms
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

from scalar.evaluation.energy.sevennet import EnergyFunction
from scalar.evaluation.energy.surface_energy import surface_energy
from scalar.evaluation.surface.bulk_to_slab_unit import cut_bulk
from scalar.evaluation.surface.miller import Miller, MillerIndices
from scalar.evaluation.surface.slab_unit_to_bulk import parent_bulk
from scalar.evaluation.surface.slab_unit_to_slab import build_slab
from scalar.evaluation.surface.wulff import wulff_reference_energy


@dataclass
class CompetingSurfaces:
    """Surfaces of the parent bulk of a slab unit.

    Attributes:
        bulk: The parent bulk.
        indices: Miller indices of the parent bulk.
        orientation: Miller index of the slab unit, one of the keys of `slabs`.
        slabs: Slabs of all terminations of each orientation.
    """

    bulk: Atoms
    indices: MillerIndices
    orientation: Miller
    slabs: dict[Miller, list[Atoms]]


@dataclass
class SurfaceEnergies:
    """Surface energies in J/m^2 that determine the stability of a surface.

    Attributes:
        gamma: Surface energy.
        gamma_min: Lowest surface energy of all terminations of the same orientation.
        gamma_ref: Lowest energy of facets of other orientations. It is NaN if any
            orientation of the parent bulk has a surface energy of zero or less.
    """

    gamma: float = np.nan
    gamma_min: float = np.nan
    gamma_ref: float = np.nan

    @property
    def seah(self) -> float:
        """Surface energy above hull in J/m^2, NaN if it is not defined."""
        termination_term = self.gamma - self.gamma_min
        orientation_term = np.maximum(0.0, self.gamma_min - self.gamma_ref)
        return float(termination_term + orientation_term)


def surface_stability(
    slab_units: Sequence[Atoms],
    energies: EnergyFunction,
    map_function: Callable[..., Iterable] = map,
) -> list[SurfaceEnergies]:
    """Compute the surface energies that determine the sEAH of slab units.

    Args:
        slab_units: Slab units whose vectors a and b span the surface.
        energies: Function that computes the energies of structures in eV.
        map_function: Function that applies another one to many items, such as the `map`
            method of a process pool.

    Returns:
        One result per slab unit. All values are NaN if the symmetry of the parent bulk
        cannot be determined.
    """
    structures = [AseAtomsAdaptor.get_structure(atoms) for atoms in slab_units]
    competitors = list(map_function(_competing_surfaces, structures))
    slabs = [build_slab(atoms) for atoms in slab_units]
    stream = iter(
        energies(
            structure
            for slab, surfaces in zip(slabs, competitors, strict=True)
            if surfaces is not None
            for structure in (surfaces.bulk, slab, *chain(*surfaces.slabs.values()))
        )
    )
    return [
        SurfaceEnergies() if surfaces is None else _stability(slab, surfaces, stream)
        for slab, surfaces in zip(slabs, competitors, strict=True)
    ]


def competing_surfaces(slab_unit: Structure) -> CompetingSurfaces:
    """Enumerate the surfaces of the parent bulk of a slab unit.

    Args:
        slab_unit: Slab unit whose vectors a and b span the surface.

    Returns:
        Surfaces of all orientations up to a Miller index of 2 and of the orientation of
        the slab unit.
    """
    parent = parent_bulk(slab_unit)
    indices = MillerIndices(parent.cell.lattice.matrix, parent.space_group)
    orientations = indices.distinct()
    orientation = indices.equivalent(parent.miller, orientations)
    if orientation is None:
        orientation = parent.miller
        orientations.append(orientation)
    slabs = {
        miller: [build_slab(cut) for cut in cut_bulk(parent.cell, miller)]
        for miller in orientations
    }
    bulk = AseAtomsAdaptor.get_atoms(parent.crystal, msonable=False)
    return CompetingSurfaces(bulk, indices, orientation, slabs)


def _competing_surfaces(slab_unit: Structure) -> CompetingSurfaces | None:
    try:
        return competing_surfaces(slab_unit)
    except ValueError:
        return None


def _stability(
    slab: Atoms, surfaces: CompetingSurfaces, energies: Iterator[float]
) -> SurfaceEnergies:
    """Compare a slab with its competitors, taking their energies from a stream."""
    bulk_energy = next(energies) / len(surfaces.bulk)
    gamma = surface_energy(slab, next(energies), bulk_energy)
    lowest = {
        miller: min(
            surface_energy(other, next(energies), bulk_energy) for other in slabs
        )
        for miller, slabs in surfaces.slabs.items()
    }
    gamma_min = min(gamma, lowest[surfaces.orientation])
    lowest[surfaces.orientation] = gamma_min
    if not all(energy > 0 for energy in lowest.values()):
        return SurfaceEnergies(gamma, gamma_min)
    gamma_ref = wulff_reference_energy(surfaces.orientation, lowest, surfaces.indices)
    return SurfaceEnergies(gamma, gamma_min, gamma_ref)
