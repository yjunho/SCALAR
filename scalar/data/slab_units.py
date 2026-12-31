"""Batches of slab units.

A slab unit is the smallest vacuum-free periodic unit that specifies the orientation and
termination of a surface. The cell vectors a and b lie in the plane of the surface,
and c points out of it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, fields, replace

import numpy as np
import torch
from ase import Atoms
from pymatgen.core import Lattice, Structure
from torch import Tensor

MAX_ATOMIC_NUMBER = 99
ADSORBATES = ("H", "O", "OH", "OOH")


@dataclass
class SlabUnits:
    """Slab units whose atoms are stored one after another.

    Attributes:
        atomic_numbers: Atomic numbers, shape (atoms,).
        frac_coords: Fractional coordinates, shape (atoms, 3).
        num_atoms: Number of atoms in each slab unit, shape (units,).
        cell: Cell vectors in angstrom, shape (units, 3, 3).
        lengths: Cell lengths in angstrom, shape (units, 3).
        angles: Cell angles in degrees, shape (units, 3).
        targets: Labels or requested values, one tensor of shape (units, channels) per
            name. Missing values are NaN.
        features: SevenNet features of each atom, shape (atoms, features).
    """

    atomic_numbers: Tensor
    frac_coords: Tensor
    num_atoms: Tensor
    cell: Tensor
    lengths: Tensor
    angles: Tensor
    targets: dict[str, Tensor] = field(default_factory=dict)
    features: Tensor | None = None

    def __len__(self) -> int:
        """Return the number of slab units."""
        return len(self.num_atoms)

    @property
    def scaled_lengths(self) -> Tensor:
        """Cell lengths divided by the cube root of the number of atoms."""
        return self.lengths / length_scale(self.num_atoms)

    def to(self, device: str | torch.device) -> SlabUnits:
        """Copy all tensors to a device.

        Args:
            device: Target device.

        Returns:
            The batch on the device.
        """
        return self._map(lambda x: x.to(device))

    def pin_memory(self) -> SlabUnits:
        """Copy all tensors to pinned memory.

        Returns:
            The batch in pinned memory.
        """
        return self._map(Tensor.pin_memory)

    def _map(self, function: Callable[[Tensor], Tensor]) -> SlabUnits:
        changed = {}
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, Tensor):
                changed[item.name] = function(value)
        targets = {name: function(value) for name, value in self.targets.items()}
        return replace(self, targets=targets, **changed)

    def select(self, wanted: Tensor) -> SlabUnits:
        """Keep some of the slab units.

        Args:
            wanted: True for each slab unit to keep, shape (units,).

        Returns:
            The kept slab units in the same order.
        """
        atoms = wanted.repeat_interleave(self.num_atoms)
        return SlabUnits(
            atomic_numbers=self.atomic_numbers[atoms],
            frac_coords=self.frac_coords[atoms],
            num_atoms=self.num_atoms[wanted],
            cell=self.cell[wanted],
            lengths=self.lengths[wanted],
            angles=self.angles[wanted],
            targets={name: values[wanted] for name, values in self.targets.items()},
            features=None if self.features is None else self.features[atoms],
        )

    def element_sets(self) -> Tensor:
        """Mark the elements present in each slab unit.

        Returns:
            Ones and zeros of shape (units, MAX_ATOMIC_NUMBER). Hydrogen comes first.
        """
        unit = torch.repeat_interleave(
            self.num_atoms, output_size=len(self.atomic_numbers)
        )
        sets = self.frac_coords.new_zeros(len(self), MAX_ATOMIC_NUMBER)
        sets[unit, self.atomic_numbers - 1] = 1.0
        return sets

    def shifted_in_plane(self) -> SlabUnits:
        """Translate all slab units by one random vector in the plane of the surface.

        The heights are kept, because they determine the exposed termination.

        Returns:
            The translated batch.
        """
        shift = torch.rand(1, 2, device=self.frac_coords.device) - 0.5
        frac_coords = self.frac_coords.clone()
        frac_coords[:, :2] = torch.remainder(frac_coords[:, :2] + shift, 1.0)
        return replace(self, frac_coords=frac_coords)

    def to_structures(self) -> list[Structure | None]:
        """Convert the slab units to pymatgen structures.

        Returns:
            One structure per slab unit. Impossible cells or elements give None.
        """
        sizes = self.num_atoms.tolist()
        numbers = np.split(self.atomic_numbers.cpu().numpy(), np.cumsum(sizes)[:-1])
        coords = np.split(self.frac_coords.cpu().numpy(), np.cumsum(sizes)[:-1])
        cells = self.cell.cpu().numpy()
        return [
            _structure(*parts) for parts in zip(cells, numbers, coords, strict=True)
        ]

    def to_atoms(self) -> list[Atoms | None]:
        """Convert the slab units to ASE atoms.

        Returns:
            One object per slab unit. Impossible cells or elements give None.
        """
        return [
            None
            if structure is None
            else Atoms(
                numbers=structure.atomic_numbers,
                scaled_positions=structure.frac_coords,
                cell=structure.lattice.matrix,
                pbc=True,
            )
            for structure in self.to_structures()
        ]


def length_scale(num_atoms: Tensor) -> Tensor:
    """Compute the factor by which the autoencoder scales the cell lengths.

    Args:
        num_atoms: Number of atoms in each slab unit, shape (units,).

    Returns:
        Cube roots of the numbers of atoms, shape (units, 1).
    """
    return num_atoms.double().pow(1 / 3).float()[:, None]


def cell_vectors(lengths: list[float], angles: list[float]) -> np.ndarray:
    """Build cell vectors in the frame of the training data.

    The vector a points along x and b lies in the xy plane. The encoder reads the
    components of the vectors, so a rotated cell would be a different input.

    Args:
        lengths: Lengths of a, b and c in angstrom.
        angles: Angles alpha, beta and gamma in degrees.

    Returns:
        Cell vectors in rows, shape (3, 3). All values are NaN when the lengths and
        angles do not form a cell.
    """
    a, b, c = lengths
    alpha, beta, gamma = (math.radians(angle) for angle in angles)
    impossible = np.full((3, 3), np.nan)
    if not all(math.isfinite(value) for value in (a, b, c, alpha, beta, gamma)):
        return impossible
    if min(a, b, c) <= 0 or math.sin(gamma) < 1e-12:
        return impossible
    x = math.cos(beta)
    y = (math.cos(alpha) - math.cos(beta) * math.cos(gamma)) / math.sin(gamma)
    z_squared = 1.0 - x * x - y * y
    if z_squared <= 0:
        return impossible
    return np.array(
        [
            [a, 0.0, 0.0],
            [b * math.cos(gamma), b * math.sin(gamma), 0.0],
            [c * x, c * y, c * math.sqrt(z_squared)],
        ]
    )


def _structure(
    cell: np.ndarray, numbers: np.ndarray, coords: np.ndarray
) -> Structure | None:
    finite = np.isfinite(cell).all() and np.isfinite(coords).all()
    if not finite or numbers.min() < 1 or abs(np.linalg.det(cell)) < 1e-8:
        return None
    return Structure(Lattice(cell), numbers.tolist(), coords)
