"""Bulk energy above hull (bEAH).

The bEAH is the energy of a crystal above the convex hull of known phases.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from ase import Atoms
from pymatgen.core import Composition

from scalar.evaluation.energy.convex_hull import ConvexHull


def bulk_energy_above_hull(
    slab_units: Sequence[Atoms], energies: Sequence[float], hull: ConvexHull
) -> np.ndarray:
    """Compute the bEAH of slab units, which are read as bulk crystals.

    Args:
        slab_units: The slab units.
        energies: Total energies of the slab units in eV.
        hull: Convex hull of energies at the same level of theory.

    Returns:
        The bEAH of each slab unit in eV/atom, NaN where the hull lacks an element.
    """
    compositions = [Composition(atoms.get_chemical_formula()) for atoms in slab_units]
    sizes = np.array([len(atoms) for atoms in slab_units])
    return np.maximum(0.0, np.array(energies) / sizes - hull.energies(compositions))
