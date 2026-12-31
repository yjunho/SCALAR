"""Parent bulks of slab units.

A slab unit contains no vacuum, so repeating it in all directions gives a bulk crystal.
This parent bulk determines which other surfaces compete with the one of the slab unit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from scalar.evaluation.surface.miller import Miller, smallest_integers

SYMPREC = 0.1  # angstrom
ANGLE_TOLERANCE = 0.1  # degrees


@dataclass
class ParentBulk:
    """Parent bulk of a slab unit.

    Attributes:
        crystal: Conventional standard cell of the slab unit.
        cell: Conventional standard cell of `crystal`, which Miller indices refer to.
        space_group: Number of the space group.
        miller: Miller index of the surface of the slab unit.
    """

    crystal: Structure
    cell: Structure
    space_group: int
    miller: Miller


def parent_bulk(slab_unit: Structure) -> ParentBulk:
    """Find the parent bulk of a slab unit and the orientation of its surface.

    Args:
        slab_unit: Slab unit whose vectors a and b span the surface.

    Returns:
        The parent bulk.

    Raises:
        ValueError: The symmetry of the crystal cannot be determined.
    """
    crystal, miller = _standardize(slab_unit, (0, 0, 1))
    cell, miller = _standardize(crystal, miller)
    return ParentBulk(crystal, cell, _symmetry(cell).get_space_group_number(), miller)


def _standardize(structure: Structure, miller: Miller) -> tuple[Structure, Miller]:
    """Convert a cell to the conventional standard cell and follow a lattice plane."""
    symmetry = _symmetry(structure)
    standard = symmetry.get_conventional_standard_structure()
    refined = symmetry.get_refined_structure()
    matcher = StructureMatcher(
        ltol=1e-5,
        stol=1e-5,
        angle_tol=1e-4,
        primitive_cell=False,
        scale=False,
        attempt_supercell=True,
    )
    match = matcher.get_transformation(standard, refined)
    if match is None:
        raise ValueError("The standard cell does not match the refined cell.")
    transformation = symmetry.get_symmetry_dataset().transformation_matrix
    refined_miller = np.linalg.inv(transformation.T) @ miller
    return standard, smallest_integers(match[0] @ refined_miller)


def _symmetry(structure: Structure) -> SpacegroupAnalyzer:
    return SpacegroupAnalyzer(structure, SYMPREC, ANGLE_TOLERANCE)
