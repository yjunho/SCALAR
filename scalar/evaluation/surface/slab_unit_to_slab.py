"""Slabs built from slab units.

A slab repeats a slab unit along c up to a given thickness and adds vacuum. Its upper
side is the surface that the slab unit describes.
"""

from __future__ import annotations

import math

import numpy as np
from ase import Atoms

THICKNESS = 10.0  # angstrom
VACUUM = 15.0  # angstrom


def build_slab(slab_unit: Atoms, min_width: float = 0.0) -> Atoms:
    """Stack a slab unit and add vacuum.

    Args:
        slab_unit: Slab unit whose vectors a and b span the surface.
        min_width: Smallest length of the slab along a and b in angstrom. Adsorbates
            need some distance to their periodic images.

    Returns:
        Slab of at least 10 angstrom with 15 angstrom of vacuum. The surface normal is
        the z axis.
    """
    slab = upright(slab_unit)
    a, b, c = slab.cell
    slab = slab.repeat(
        (
            _repeats(min_width, np.linalg.norm(a)),
            _repeats(min_width, np.linalg.norm(b)),
            1,
        )
    )
    slab = slab.repeat((1, 1, _repeats(THICKNESS, abs(c[2]))))
    height = np.ptp(slab.positions[:, 2]) + VACUUM
    slab.set_cell([slab.cell[0], slab.cell[1], [0.0, 0.0, height]])
    slab.center(axis=2)
    slab.pbc = True
    return slab


def upright(slab_unit: Atoms) -> Atoms:
    """Rotate a slab unit so that its surface normal is the z axis.

    Args:
        slab_unit: Slab unit whose vectors a and b span the surface. The vector c points
            out of the surface.

    Returns:
        Copy of the slab unit, rotated if necessary.
    """
    slab_unit = slab_unit.copy()
    a, b, c = slab_unit.cell
    normal = np.cross(a, b)
    if normal @ c < 0:
        normal = -normal
    if np.abs(slab_unit.cell[:2, 2]).max() > 1e-6 or normal[2] < 0:
        slab_unit.rotate(normal, "z", rotate_cell=True)
    return slab_unit


def thickest_gap(slab_unit: Atoms) -> float:
    """Measure the thickest layer without atoms in a slab unit.

    Args:
        slab_unit: Slab unit whose vectors a and b span the surface.

    Returns:
        Thickness along the surface normal in angstrom.
    """
    a, b, c = slab_unit.cell
    normal = np.cross(a, b)
    heights = np.sort(slab_unit.get_scaled_positions()[:, 2])
    gaps = np.diff(heights, append=heights[0] + 1.0)
    return float(gaps.max() * abs(normal @ c) / np.linalg.norm(normal))


def _repeats(length: float, period: float) -> int:
    return max(1, math.ceil(length / period))
