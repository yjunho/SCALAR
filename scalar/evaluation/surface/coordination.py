"""Surface atoms of a slab unit and their coordination.

Atoms are spheres with their covalent radii.
"""

from __future__ import annotations

import math
from itertools import product

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from ase.neighborlist import natural_cutoffs, neighbor_list

from scalar.evaluation.surface.slab_unit_to_slab import upright

# The lower side of a slab with this thickness does not change the coordination of its
# surface atoms.
THICKNESS = 20.0  # angstrom
PROBE_RADIUS = 1.0  # angstrom
GRID_SPACING = 0.2  # angstrom
MAX_BOND_RATIO = 1.2
CLOSE_PACKED = 12


def surface_atoms(slab_unit: Atoms) -> tuple[np.ndarray, np.ndarray]:
    """Find the surface atoms of a slab unit.

    A spherical probe with a radius of 1 angstrom descends onto the surface at the
    points of a grid. The atoms that it touches first are the surface atoms. Neighbors
    are closer than 1.2 times the sum of their covalent radii. The generalized
    coordination number of an atom is the sum of the coordination numbers of its
    neighbors divided by 12, the coordination number in a close-packed crystal.

    Args:
        slab_unit: Slab unit whose vectors a and b span the surface.

    Returns:
        Atomic numbers and generalized coordination numbers of the surface atoms.
    """
    slab = upright(slab_unit)
    copies = math.ceil(THICKNESS / abs(slab.cell[2, 2]))
    slab.positions -= (copies - 1) * slab.cell[2]
    slab = slab.repeat((1, 1, copies))
    slab.pbc = (True, True, False)
    surface = _touched_from_above(slab)
    return slab.numbers[surface], _generalized_coordination(slab)[surface]


def _touched_from_above(slab: Atoms) -> np.ndarray:
    cell = slab.cell[:2, :2]
    lengths = np.linalg.norm(cell, axis=1)
    steps = [max(1, int(length / GRID_SPACING)) for length in lengths]
    fractions = [(np.arange(number) + 0.5) / number for number in steps]
    grid = np.stack(np.meshgrid(*fractions, indexing="ij"), axis=-1).reshape(-1, 2)
    images = np.array(list(product((-1, 0, 1), repeat=2)))
    atoms = (slab.positions[:, :2] @ np.linalg.inv(cell)) % 1.0
    centers = (images[:, None] + atoms).reshape(-1, 2) @ cell
    contact = np.tile(covalent_radii[slab.numbers] + PROBE_RADIUS, len(images))
    distances = ((grid @ cell)[:, None] - centers) ** 2
    squares = contact**2 - distances.sum(axis=-1)
    rise = np.sqrt(squares, out=np.full_like(squares, -np.inf), where=squares > 0)
    heights = np.tile(slab.positions[:, 2], len(images)) + rise
    reached = np.isfinite(heights).any(axis=1)
    return np.unique(heights[reached].argmax(axis=1) % len(slab))


def _generalized_coordination(slab: Atoms) -> np.ndarray:
    cutoffs = natural_cutoffs(slab, mult=MAX_BOND_RATIO)
    atoms, neighbors = neighbor_list("ij", slab, cutoffs)
    coordination = np.bincount(atoms, minlength=len(slab))
    totals = np.bincount(atoms, coordination[neighbors], minlength=len(slab))
    return totals / CLOSE_PACKED
