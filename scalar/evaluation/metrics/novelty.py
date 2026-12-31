"""Uniqueness and novelty of slab units.

Slab units are compared as three-dimensional crystals. A slab unit is novel if its
parent bulk does not match any known bulk of the same reduced composition.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from ase import Atoms
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Composition, Lattice, Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

SYMPREC = 0.1  # angstrom


class KnownBulks:
    """Bulk crystals that count as known.

    Args:
        path: Parquet file with the columns `reduced_formula`, `atomic_numbers`,
            `frac_coords` and `cell`.
        only: Name of a column that marks the rows to use. All are used if the file does
            not have this column.
    """

    def __init__(self, path: str | Path, only: str | None = None) -> None:
        marked = only in pq.read_schema(path).names
        self._table = pq.read_table(
            path,
            columns=["reduced_formula", "atomic_numbers", "frac_coords", "cell"],
            filters=[(only, "==", True)] if marked else None,
        )
        self._rows = defaultdict(list)
        for row, formula in enumerate(self._table["reduced_formula"].to_pylist()):
            self._rows[formula].append(row)

    def of_composition(self, composition: Composition) -> list[Structure]:
        """Collect the known bulks of a composition.

        Args:
            composition: The composition. Its number of formula units does not matter.

        Returns:
            All known bulks with the same reduced composition.
        """
        bulks = []
        for row in self._rows.get(composition.reduced_formula, []):
            bulk = self._table.slice(row, 1).to_pylist()[0]
            lattice = Lattice(np.array(bulk["cell"], np.float32))
            coords = np.array(bulk["frac_coords"], np.float32)
            bulks.append(Structure(lattice, bulk["atomic_numbers"], coords))
        return bulks


def is_unique(slab_units: Sequence[Atoms]) -> np.ndarray:
    """Find the slab units that no earlier one in the sequence matches.

    Args:
        slab_units: The slab units.

    Returns:
        One boolean per slab unit, true for the first one of each kind.
    """
    structures = [AseAtomsAdaptor.get_structure(atoms) for atoms in slab_units]
    groups = StructureMatcher().group_structures(structures)
    first = {id(group[0]) for group in groups}
    return np.array([id(structure) in first for structure in structures])


def is_novel(
    bulks: Sequence[Structure | None],
    known_bulks: KnownBulks,
    map_function: Callable[..., Iterable] = map,
) -> np.ndarray:
    """Find the bulks that do not match any known bulk.

    Args:
        bulks: The bulks, None where the parent bulk of a slab unit is not defined.
        known_bulks: The known bulks.
        map_function: Function that applies another one to many items, such as the `map`
            method of a process pool.

    Returns:
        One boolean per bulk, false where there is no bulk.
    """
    tasks = [
        (bulk, [] if bulk is None else known_bulks.of_composition(bulk.composition))
        for bulk in bulks
    ]
    return np.array(list(map_function(_is_novel, tasks)))


def conventional_bulk(slab_unit: Atoms) -> Structure | None:
    """Convert a slab unit to the conventional cell of its parent bulk.

    Args:
        slab_unit: The slab unit.

    Returns:
        The parent bulk, or None if its symmetry cannot be determined.
    """
    structure = AseAtomsAdaptor.get_structure(slab_unit)
    try:
        analyzer = SpacegroupAnalyzer(structure, symprec=SYMPREC)
        return analyzer.get_conventional_standard_structure()
    except ValueError:
        return None


def _is_novel(task: tuple[Structure | None, list[Structure]]) -> bool:
    bulk, candidates = task
    matcher = StructureMatcher()
    return bulk is not None and not any(
        matcher.fit(candidate, bulk) for candidate in candidates
    )
