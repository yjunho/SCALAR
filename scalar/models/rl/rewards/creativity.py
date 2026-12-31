"""Reward term for unique and novel slab units.

Adapted from https://github.com/hspark1212/chemeleon2.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

import numpy as np
import torch
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from torch import Tensor

from scalar.evaluation.metrics.novelty import (
    KnownBulks,
    conventional_bulk,
    is_novel,
    is_unique,
)
from scalar.models.rl.rewards.total import Samples

NUM_NEIGHBORS = 100


class Creativity:
    """Reward for slab units that are unique in the loop and have a novel parent bulk.

    A slab unit with only one of the two properties gets the distance of its parent bulk
    to the most similar crystal of the same composition, among the known bulks and the
    other slab units of the loop.

    Args:
        known_bulks: Bulk crystals that count as known.
        map_function: Function that applies another one to many items, such as the `map`
            method of a process pool.
    """

    def __init__(
        self, known_bulks: KnownBulks, map_function: Callable[..., Iterable] = map
    ) -> None:
        self.known_bulks = known_bulks
        self.map_function = map_function

    def __call__(self, samples: Samples) -> tuple[Tensor, dict[str, float]]:
        """Compute the term.

        Args:
            samples: The generated slab units.

        Returns:
            One for unique and novel slab units, zero for those that are neither, and
            distances for the others, shape (units,). The fractions of unique and
            of novel slab units come with them.
        """
        bulks = list(self.map_function(conventional_bulk, samples.atoms))
        unique = is_unique(samples.atoms)
        novel = is_novel(bulks, self.known_bulks, self.map_function)
        # A slab unit without a parent bulk is itself a periodic crystal.
        crystals = [
            AseAtomsAdaptor.get_structure(atoms) if bulk is None else bulk
            for atoms, bulk in zip(samples.atoms, bulks, strict=True)
        ]
        values = (unique & novel).astype(np.float32)
        for index in np.flatnonzero(unique != novel):
            values[index] = self._distance(index, crystals)
        statistics = {"unique": float(unique.mean()), "novel": float(novel.mean())}
        return torch.from_numpy(values), statistics

    def _distance(self, index: int, crystals: Sequence[Structure]) -> float:
        """Compute the distance of a crystal to the most similar one."""
        composition = crystals[index].composition
        others = self.known_bulks.of_composition(composition) + [
            crystal
            for position, crystal in enumerate(crystals)
            if position != index
            and crystal.composition.reduced_formula == composition.reduced_formula
        ]
        if not others:
            return 1.0
        crystal, *others = map(average_minimum_distances, [crystals[index], *others])
        return float(np.abs(np.array(others) - crystal).max(axis=1).min())


def average_minimum_distances(crystal: Structure) -> np.ndarray:
    """Average the distances to the nearest neighbors over all atoms of a crystal.

    The averages do not depend on the choice of the cell. They were introduced by
    Widdowson et al., MATCH Commun. Math. Comput. Chem. 87, 529 (2022).

    Args:
        crystal: The crystal.

    Returns:
        Mean distances to the first, second and further neighbors in angstrom, shape
        (NUM_NEIGHBORS,).
    """
    radius = (NUM_NEIGHBORS * crystal.volume / len(crystal)) ** (1 / 3)
    while True:
        atoms, _, _, distances = crystal.get_neighbor_list(radius)
        neighbors = [np.sort(distances[atoms == atom]) for atom in range(len(crystal))]
        if min(len(row) for row in neighbors) >= NUM_NEIGHBORS:
            return np.mean([row[:NUM_NEIGHBORS] for row in neighbors], axis=0)
        radius *= 1.2
