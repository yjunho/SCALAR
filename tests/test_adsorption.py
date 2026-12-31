"""Placement and relaxation of adsorbates."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from ase.data import covalent_radii
from pymatgen.core import Structure

from scalar.evaluation.adsorption.adsorbates import MOLECULES
from scalar.evaluation.adsorption.placement import (
    ADSORBATE,
    adsorption_slab,
    initial_configurations,
    place,
)
from scalar.evaluation.adsorption.pool import SearchPool
from scalar.evaluation.adsorption.relaxation import Search, most_stable
from scalar.evaluation.surface.bulk_to_slab_unit import cut_bulk


@pytest.fixture
def slab(platinum: Structure) -> Atoms:
    """Close-packed surface of platinum."""
    return adsorption_slab(cut_bulk(platinum, (1, 1, 1))[0])


class Springs(Calculator):
    """Springs that draw the atoms of some elements to a height.

    Args:
        heights: The height in angstrom for each element.
    """

    implemented_properties = ("energy", "forces")

    def __init__(self, heights: dict[str, float]) -> None:
        super().__init__()
        self.heights = heights

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] = ("energy",),
        system_changes: Sequence[str] = all_changes,
    ) -> None:
        """Compute the energy and the forces."""
        super().calculate(atoms, properties, system_changes)
        forces = np.zeros((len(atoms), 3))
        for symbol, height in self.heights.items():
            drawn = atoms.symbols == symbol
            forces[drawn, 2] = height - atoms.positions[drawn, 2]
        self.results = {"energy": 0.5 * (forces**2).sum(), "forces": forces}


def test_adsorbate_touches_the_slab(slab: Atoms) -> None:
    top = slab.positions[slab.positions[:, 2].argmax()]
    configuration = place(slab, MOLECULES["O"], top, np.random.RandomState(0))
    contact = covalent_radii[8] + covalent_radii[78]
    distance = np.linalg.norm(configuration.positions[-1] - top)
    assert distance == pytest.approx(contact + 0.1, abs=1e-6)


def test_initial_configurations_depend_only_on_the_seed(slab: Atoms) -> None:
    first, again, other = (
        initial_configurations(slab, MOLECULES["OH"], 3, 4, np.random.RandomState(seed))
        for seed in (1, 1, 2)
    )
    assert len(first) == 7
    assert first == again
    assert first != other
    for configuration in first:
        assert str(configuration[configuration.get_tags() == ADSORBATE].symbols) == "OH"
        assert np.array_equal(configuration.positions[: len(slab)], slab.positions)


def test_search_finds_the_most_stable_configuration(slab: Atoms) -> None:
    configurations = Search(slab, "O", 4, 2, seed=0).run(EMT())
    best = most_stable(configurations)
    valid = [c.energy for c in configurations if c.state == "valid"]
    assert len(configurations) == 6
    assert best.energy == min(valid)
    energies = []
    for atoms in (best.atoms, slab):
        atoms.calc = EMT()
        energies.append(atoms.get_potential_energy())
    # The energy of oxygen comes from calculations of H2 and H2O.
    assert best.energy == pytest.approx(energies[0] - energies[1] + 7.21679)
    assert np.array_equal(best.atoms.positions[: len(slab)], slab.positions)


@pytest.mark.parametrize(
    ("heights", "state"),
    [
        ({"H": 5.0}, "dissociated"),
        ({"O": 5.0, "H": 5.0}, "desorbed"),
        ({"O": -5.0, "H": -5.0}, "intercalated"),
    ],
)
def test_lost_adsorbates_do_not_count(
    slab: Atoms, heights: dict[str, float], state: str
) -> None:
    top = slab.positions[:, 2].max()
    springs = Springs({symbol: top + height for symbol, height in heights.items()})
    configurations = Search(slab, "OH", 4, 8, seed=0).run(springs)
    # The search gives up after ten configurations.
    assert [configuration.state for configuration in configurations] == [state] * 10
    assert most_stable(configurations) is None


def test_pool_gives_the_same_results(slab: Atoms) -> None:
    searches = [
        Search(slab, "O", 2, 1, seed=0),
        Search(slab, "H", 1, 0, seed=5),
        Search(slab, "OH", 1, 1, seed=3),
    ]
    pool = SearchPool(EMT, gpus=[], workers=2)
    results = dict(pool.run(searches))
    pool.close()
    assert set(results) == {0, 1, 2}
    for index, search in enumerate(searches):
        expected = search.run(EMT())
        assert [c.energy for c in results[index]] == [c.energy for c in expected]
        assert [c.atoms for c in results[index]] == [c.atoms for c in expected]
