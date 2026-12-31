"""Convex hulls of known phases.

The hull energy at a composition is the lowest energy that a mixture of known phases
attains. A crystal of higher energy can lower it by decomposing into these phases.
"""

from __future__ import annotations

import warnings
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from functools import cache
from itertools import chain, combinations
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.core import Composition, Structure
from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
from pymatgen.entries.computed_entries import ComputedStructureEntry


class ConvexHull:
    """Convex hull of the phases in a table.

    Args:
        path: Parquet file with the columns `chemical_system`, `formula` and `energy`.
            The energy is that of one formula unit in eV.
        map_function: Function that applies another one to many items, such as the `map`
            method of a process pool.
    """

    def __init__(
        self, path: str | Path, map_function: Callable[..., Iterable] = map
    ) -> None:
        self._phases = pq.read_table(
            path, columns=["chemical_system", "formula", "energy"]
        )
        self._map = map_function
        self._energies: dict[str, float] = {}

    def energies(self, compositions: Sequence[Composition]) -> np.ndarray:
        """Compute the energy of the hull at given compositions.

        Args:
            compositions: The compositions.

        Returns:
            Energies in eV/atom, NaN where the table lacks an element.
        """
        formulas = [composition.reduced_formula for composition in compositions]
        missing = defaultdict(set)
        for formula, composition in zip(formulas, compositions, strict=True):
            if formula not in self._energies:
                missing[composition.chemical_system].add(formula)
        parts = {system: _subsystems(system) for system in sorted(missing)}
        phases = self._phases_of(set(chain(*parts.values())))
        tasks = [
            ([phase for part in names for phase in phases[part]], list(missing[system]))
            for system, names in parts.items()
        ]
        results = self._map(_hull_energies, tasks)
        for (_, names), energies in zip(tasks, results, strict=True):
            self._energies.update(zip(names, energies, strict=True))
        return np.array([self._energies[formula] for formula in formulas])

    def _phases_of(self, systems: set[str]) -> dict[str, list[tuple[str, float]]]:
        """Collect the formulas and energies of the phases by chemical system."""
        names = pa.array(systems, pa.string())
        rows = self._phases.filter(
            pc.is_in(self._phases["chemical_system"], value_set=names)
        )
        phases = defaultdict(list)
        for row in rows.to_pylist():
            phases[row["chemical_system"]].append((row["formula"], row["energy"]))
        return phases


def mp2020_correction(structure: Structure) -> float:
    """Compute the correction of the Materials Project to the PBE energy of a crystal.

    The scheme of 2020 removes systematic errors of PBE for compounds. The energy of a
    crystal has to be corrected if the energies of the hull are.

    Args:
        structure: The crystal.

    Returns:
        Energy in eV that has to be added to the PBE energy.
    """
    scheme = _mp2020_scheme()
    elements = sorted(structure.composition.elements, key=lambda element: element.X)
    # The Materials Project uses PBE+U for some oxides and fluorides.
    hubbards = scheme.u_settings.get(elements[-1].symbol)
    entry = ComputedStructureEntry(
        structure, 0.0, parameters={"run_type": "GGA+U", "hubbards": hubbards}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scheme.process_entry(entry, on_error="raise")
    return entry.correction


@cache
def _mp2020_scheme() -> MaterialsProject2020Compatibility:
    return MaterialsProject2020Compatibility(check_potcar=False)


def _subsystems(system: str) -> list[str]:
    """List the chemical systems that some or all elements of a system form."""
    elements = system.split("-")
    return [
        "-".join(part)
        for size in range(1, len(elements) + 1)
        for part in combinations(elements, size)
    ]


def _hull_energies(task: tuple[list[tuple[str, float]], list[str]]) -> list[float]:
    """Compute the hull energies of formulas from the phases of their elements."""
    phases, formulas = task
    try:
        diagram = PhaseDiagram(
            [PDEntry(Composition(formula), energy) for formula, energy in phases]
        )
        return [
            float(diagram.get_hull_energy_per_atom(Composition(formula)))
            for formula in formulas
        ]
    except ValueError:
        # The table has no phase of one of the elements.
        return [np.nan] * len(formulas)
