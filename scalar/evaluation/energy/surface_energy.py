"""Surface energies of slabs."""

from __future__ import annotations

import numpy as np
from ase import Atoms

JOULE_PER_SQUARE_METER = 16.02176634  # per eV/angstrom^2


def surface_energy(slab: Atoms, energy: float, bulk_energy: float) -> float:
    """Compute the surface energy of a slab, averaged over its two sides.

    Args:
        slab: Slab whose vectors a and b span the surface.
        energy: Energy of the slab in eV.
        bulk_energy: Energy of the bulk crystal in eV/atom.

    Returns:
        Surface energy in J/m^2.
    """
    area = np.linalg.norm(np.cross(slab.cell[0], slab.cell[1]))
    excess = energy - len(slab) * bulk_energy
    return float(excess / (2.0 * area) * JOULE_PER_SQUARE_METER)
