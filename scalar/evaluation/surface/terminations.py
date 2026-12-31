"""Terminations of a surface.

A surface ends in the middle of a gap between two atomic layers, so that no layer is
split. Moving this position to the origin of c turns a slab unit into another one with
the same orientation and a different termination.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from ase import Atoms

MIN_GAP = 0.01  # angstrom
TOLERANCE = 1e-7  # angstrom


def gap_centers(heights: np.ndarray, period: float) -> list[float]:
    """Find the middle of each gap between neighboring atomic layers.

    Args:
        heights: Fractional coordinates of the atoms along c.
        period: Height of the cell in angstrom.

    Returns:
        Fractional coordinates of the middles in increasing order.
    """
    layers = np.unique(np.round(heights % 1.0 * period, 9))
    gaps = np.append(np.diff(layers), period - layers[-1] + layers[0])
    centers = (layers + gaps / 2) / period % 1.0
    return sorted(centers[gaps > MIN_GAP].tolist())


def terminations(slab_unit: Atoms) -> list[Atoms]:
    """Cut a slab unit at all of its gaps between atomic layers.

    Args:
        slab_unit: Slab unit with a and b in the xy plane.

    Returns:
        One slab unit for each different termination. The first one is the given slab
        unit as it is.
    """
    coords = slab_unit.get_scaled_positions(wrap=False)
    cuts = [slab_unit]
    for center in gap_centers(coords[:, 2], slab_unit.cell[2, 2]):
        if center > 1e-9:
            cut = slab_unit.copy()
            shifted = (coords[:, 2] - center) % 1.0
            cut.set_scaled_positions(np.column_stack([coords[:, :2], shifted]))
            cuts.append(cut)
    return distinct_surfaces(cuts)


def distinct_surfaces(cuts: Sequence[Atoms]) -> list[Atoms]:
    """Keep one of all cuts that expose the same surface.

    Two cuts expose the same surface if a rotation about the surface normal and a
    translation bring all atoms into coincidence. Surfaces that only match after a
    reflection or after turning the slab over are different.

    Args:
        cuts: Slab units of the same crystal with the same cell. The vectors a and b lie
            in the xy plane.

    Returns:
        The first slab unit of each kind.
    """
    rotations = _rotations(cuts[0].cell[:2, :2])
    distinct = []
    for cut in cuts:
        if not any(_is_same_surface(other, cut, rotations) for other in distinct):
            distinct.append(cut)
    return distinct


def _rotations(vectors: np.ndarray) -> list[np.ndarray]:
    """Find the rotations of a plane lattice, as matrices for fractional coordinates."""
    rotations = []
    for degrees in (0, 180, 60, 90, 120, 240, 270, 300):
        cosine, sine = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
        rotated = vectors @ np.array([[cosine, sine], [-sine, cosine]])
        matrix = np.rint(rotated @ np.linalg.inv(vectors))
        if np.abs(matrix @ vectors - rotated).max() < TOLERANCE:
            rotations.append(matrix)
    return rotations


def _is_same_surface(first: Atoms, second: Atoms, rotations: list[np.ndarray]) -> bool:
    """Check whether two surfaces coincide after a rotation and a translation."""
    depth, other_depth = (
        atoms.positions[:, 2].max() - atoms.positions[:, 2] for atoms in (first, second)
    )
    if np.abs(np.sort(depth) - np.sort(other_depth)).max() > 2 * TOLERANCE:
        return False
    vectors = first.cell[:2, :2]
    coords, other_coords = (
        atoms.positions[:, :2] @ np.linalg.inv(vectors) for atoms in (first, second)
    )
    same_element = first.numbers[:, None] == second.numbers
    depth_differences = depth[:, None] - other_depth
    # An atom of the rarest element leaves the fewest translations to try.
    anchor = same_element.sum(axis=0).argmin()
    for rotation in rotations:
        rotated = other_coords @ rotation
        for match in np.flatnonzero(same_element[:, anchor]):
            differences = coords[:, None] - rotated - (coords[match] - rotated[anchor])
            differences = (differences - np.rint(differences)) @ vectors
            distances = np.sqrt((differences**2).sum(axis=2) + depth_differences**2)
            if (same_element & (distances <= TOLERANCE)).any(axis=0).all():
                return True
    return False
