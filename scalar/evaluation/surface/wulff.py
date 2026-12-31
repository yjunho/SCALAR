"""Wulff construction.

Each orientation of a crystal is represented by a plane whose distance from the center
is the surface energy of this orientation. The planes enclose the Wulff shape.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from pymatgen.analysis.wulff import WulffShape

from scalar.evaluation.surface.miller import SYMMETRY_TOLERANCE, Miller, MillerIndices


def wulff_reference_energy(
    miller: Miller, surface_energies: Mapping[Miller, float], indices: MillerIndices
) -> float:
    """Compute the lowest energy that a surface reaches by faceting.

    This is the distance from the center to the plane of the given orientation that
    touches the Wulff shape of all other orientations.

    Args:
        miller: Miller index of the orientation.
        surface_energies: Lowest surface energy of each orientation in J/m^2.
        indices: Miller indices of the crystal.

    Returns:
        Energy per unit of projected area in J/m^2.
    """
    others = sorted(set(surface_energies) - {miller})
    shape = WulffShape(
        indices.lattice,
        [indices.in_lattice(other) for other in others],
        [surface_energies[other] for other in others],
        symprec=SYMMETRY_TOLERANCE,
    )
    normal = indices.in_lattice(miller) @ np.linalg.inv(indices.lattice.matrix).T
    normal = normal / np.linalg.norm(normal)
    return float(np.max(np.asarray(shape.wulff_pt_list) @ normal))
