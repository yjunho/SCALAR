"""Miller indices and their equivalence.

Two indices are equivalent when a symmetry operation of the lattice maps one onto the
other. A rhombohedral lattice is described by its primitive cell for this purpose,
because its hexagonal cell has other symmetry operations.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction
from itertools import product

import numpy as np
from pymatgen.core import Lattice

Miller = tuple[int, int, int]

MAX_INDEX = 2
RHOMBOHEDRAL_GROUPS = (146, 148, 155, 160, 161, 166, 167)
# Vectors of the primitive rhombohedral cell in the basis of the hexagonal cell.
PRIMITIVE_VECTORS = np.array([[-1, 1, 1], [2, 1, 1], [-1, -2, 1]]) / 3
SYMMETRY_TOLERANCE = 0.01


class MillerIndices:
    """Miller indices of a conventional cell.

    Args:
        cell: Vectors of the conventional cell in rows, in angstrom.
        space_group: Number of the space group.

    Attributes:
        lattice: The lattice whose symmetry decides which indices are equivalent.
    """

    def __init__(self, cell: np.ndarray, space_group: int) -> None:
        self.is_rhombohedral = space_group in RHOMBOHEDRAL_GROUPS
        self.lattice = Lattice(
            PRIMITIVE_VECTORS @ cell if self.is_rhombohedral else cell
        )
        operations = self.lattice.get_recp_symmetry_operation(SYMMETRY_TOLERANCE)
        self._rotations = [operation.rotation_matrix for operation in operations]

    def in_lattice(self, miller: Miller) -> Miller:
        """Express an index of the conventional cell in the basis of `lattice`.

        Args:
            miller: Miller index of the conventional cell.

        Returns:
            Miller index with respect to `lattice`.
        """
        if not self.is_rhombohedral:
            return miller
        index = np.rint(3 * PRIMITIVE_VECTORS).astype(int) @ miller
        index = index // math.gcd(*index.tolist())
        if np.count_nonzero(index < 0) > 1:
            index = -index
        return tuple(index.tolist())

    def distinct(self) -> list[Miller]:
        """List the indices up to `MAX_INDEX` that are not equivalent to each other.

        Returns:
            The first index of each family. Low indices come first.
        """
        values = range(MAX_INDEX, -MAX_INDEX - 1, -1)
        indices = [index for index in product(values, repeat=3) if any(index)]
        indices.sort(key=lambda index: max(map(abs, index)))
        distinct, known = [], set()
        for index in indices:
            index = smallest_integers(index)
            if self._key(index) not in known:
                distinct.append(index)
                known |= self._family(index)
        return distinct

    def equivalent(self, miller: Miller, choices: Sequence[Miller]) -> Miller | None:
        """Find an equivalent index in a list.

        Args:
            miller: Miller index of the conventional cell.
            choices: Miller indices of the conventional cell.

        Returns:
            The first of the choices that is equivalent, or None.
        """
        family = self._family(miller)
        return next((index for index in choices if self._key(index) in family), None)

    def _key(self, miller: Miller) -> Miller:
        return smallest_integers(self.in_lattice(miller))

    def _family(self, miller: Miller) -> set[Miller]:
        index = self.in_lattice(miller)
        return {smallest_integers(rotation @ index) for rotation in self._rotations}


def smallest_integers(vector: Sequence[float] | np.ndarray) -> Miller:
    """Scale a vector to the smallest integers with the same ratio.

    Args:
        vector: Three numbers with rational ratios.

    Returns:
        Integers without a common divisor. The first one that is not zero is positive.
    """
    vector = np.asarray(vector, dtype=float)
    ratios = [
        Fraction(ratio).limit_denominator(1000)
        for ratio in (vector / np.abs(vector).max()).tolist()
    ]
    multiple = math.lcm(*(ratio.denominator for ratio in ratios))
    integers = [int(ratio * multiple) for ratio in ratios]
    divisor = math.gcd(*integers)
    if next(integer for integer in integers if integer) < 0:
        divisor = -divisor
    return tuple(integer // divisor for integer in integers)
