"""Orientations and terminations of surfaces, parent bulks, slabs and Wulff shapes."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Lattice, Structure
from pymatgen.io.ase import AseAtomsAdaptor

from scalar.evaluation.surface.bulk_to_slab_unit import cut_bulk
from scalar.evaluation.surface.coordination import surface_atoms
from scalar.evaluation.surface.miller import MillerIndices
from scalar.evaluation.surface.slab_unit_to_bulk import parent_bulk
from scalar.evaluation.surface.slab_unit_to_slab import build_slab, thickest_gap
from scalar.evaluation.surface.terminations import terminations
from scalar.evaluation.surface.wulff import wulff_reference_energy

BULKS = {
    "fcc": (225, Lattice.cubic(3.92), ["Pt"], [[0, 0, 0]]),
    "rock salt": (225, Lattice.cubic(4.21), ["Mg", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]]),
    "L1_2": (221, Lattice.cubic(3.75), ["Au", "Cu"], [[0, 0, 0], [0, 0.5, 0.5]]),
    "L1_0": (123, Lattice.tetragonal(2.72, 3.70), ["Pt", "Co"], [[0, 0, 0], [0.5] * 3]),
    "hcp": (194, Lattice.hexagonal(3.21, 5.21), ["Mg"], [[1 / 3, 2 / 3, 0.25]]),
    "rhombohedral": (166, Lattice.hexagonal(4.53, 11.80), ["Bi"], [[0, 0, 0.234]]),
}


def bulk(name: str) -> Structure:
    """Build the conventional cell of one of the crystals above."""
    space_group, lattice, species, coords = BULKS[name]
    return Structure.from_spacegroup(space_group, lattice, species, coords)


def test_low_index_orientations_of_a_cubic_crystal() -> None:
    indices = MillerIndices(np.eye(3) * 4.0, 225)
    families = {tuple(sorted(map(abs, index))) for index in indices.distinct()}
    assert len(indices.distinct()) == 6
    assert families == {
        (0, 0, 1),
        (0, 1, 1),
        (1, 1, 1),
        (0, 1, 2),
        (1, 1, 2),
        (1, 2, 2),
    }
    assert indices.equivalent((0, -1, 0), [(1, 1, 0), (1, 0, 0)]) == (1, 0, 0)
    assert indices.equivalent((3, 1, 0), indices.distinct()) is None


@pytest.mark.parametrize("name", BULKS)
def test_slab_units_lead_back_to_their_bulk(name: str) -> None:
    crystal = bulk(name)
    indices = MillerIndices(crystal.lattice.matrix, BULKS[name][0])
    for miller in indices.distinct():
        for cut in cut_bulk(crystal, miller):
            parent = parent_bulk(AseAtomsAdaptor.get_structure(cut))
            assert parent.space_group == BULKS[name][0]
            assert StructureMatcher().fit(parent.cell, crystal)
            assert indices.equivalent(parent.miller, [miller]) == miller


@pytest.mark.parametrize(
    ("name", "miller", "number"),
    [
        ("fcc", (1, 1, 1), 1),
        # The two layers of a hexagonal close-packed crystal differ by a rotation.
        ("hcp", (0, 0, 1), 1),
        ("L1_0", (0, 0, 1), 2),
        ("L1_0", (1, 1, 0), 1),
        ("L1_2", (1, 0, 0), 2),
        ("L1_2", (1, 1, 1), 1),
        ("rock salt", (1, 1, 1), 2),
    ],
)
def test_number_of_terminations(
    name: str, miller: tuple[int, int, int], number: int
) -> None:
    cuts = cut_bulk(bulk(name), miller)
    assert len(cuts) == number
    # Each of the slab units knows the other terminations.
    assert all(len(terminations(cut)) == number for cut in cuts)


def test_slab_shows_the_termination_of_the_slab_unit() -> None:
    tops = set()
    for cut in cut_bulk(bulk("L1_0"), (0, 0, 1)):
        slab = build_slab(cut, min_width=8.0)
        heights = slab.positions[:, 2]
        assert slab.cell[2, 2] - np.ptp(heights) == pytest.approx(15.0)
        assert np.ptp(heights) + cut.cell[2, 2] >= 10.0
        assert np.linalg.norm(slab.cell[:2], axis=1).min() >= 8.0
        top = slab.symbols[heights > heights.max() - 0.1]
        assert set(top) == {cut.symbols[cut.positions[:, 2].argmax()]}
        tops |= set(top)
    assert tops == {"Pt", "Co"}


@pytest.mark.parametrize(
    ("miller", "gcn"),
    [
        ((1, 1, 1), 7.5),
        ((1, 0, 0), 20 / 3),
        ((1, 1, 0), 35 / 6),
        # The atoms at the edge of a step.
        ((2, 1, 1), 5.5),
    ],
)
def test_generalized_coordination_on_a_metal(
    miller: tuple[int, int, int], gcn: float
) -> None:
    (cut,) = cut_bulk(bulk("fcc"), miller)
    numbers, coordination = surface_atoms(cut)
    assert set(numbers) == {78}
    assert coordination.min() == pytest.approx(gcn)
    # The orientation of the cell in space has no meaning.
    cut.rotate(100.0, (1.0, 2.0, 3.0), rotate_cell=True)
    assert surface_atoms(cut)[1] == pytest.approx(coordination)


def test_surface_atoms_belong_to_the_termination() -> None:
    cuts = cut_bulk(bulk("L1_0"), (0, 0, 1))
    tops = [surface_atoms(cut)[0].tolist() for cut in cuts]
    assert sorted(tops) == [[27], [78]]


def test_vector_c_points_to_the_upper_side_of_the_slab() -> None:
    slab_unit = cut_bulk(bulk("L1_0"), (0, 0, 1))[0]
    slab = build_slab(slab_unit)
    turned, upside_down = slab_unit.copy(), slab_unit.copy()
    turned.rotate(40, "x", rotate_cell=True)
    upside_down.rotate(180, "x", rotate_cell=True)
    left_handed = turned.copy()
    left_handed.set_cell(turned.cell[[1, 0, 2]])
    for variant in (turned, upside_down, left_handed):
        other = build_slab(variant)
        order, other_order = (
            np.argsort(slab.positions[:, 2]),
            np.argsort(other.positions[:, 2]),
        )
        assert str(other.symbols[other_order]) == str(slab.symbols[order])
        assert other.cell[2, 2] == pytest.approx(slab.cell[2, 2])


def test_vacuum_is_the_thickest_gap() -> None:
    slab_unit = cut_bulk(bulk("fcc"), (1, 1, 1))[0]
    assert thickest_gap(slab_unit) == pytest.approx(3.92 / math.sqrt(3))
    assert thickest_gap(build_slab(slab_unit)) == pytest.approx(15.0)


def test_reference_energy_of_a_cube() -> None:
    indices = MillerIndices(np.eye(3) * 4.0, 225)
    energies = {(1, 0, 0): 1.5}
    # The nearest plane of these orientations touches an edge or a corner of the cube.
    assert wulff_reference_energy((1, 1, 0), energies, indices) == pytest.approx(
        1.5 * math.sqrt(2)
    )
    assert wulff_reference_energy((1, 1, 1), energies, indices) == pytest.approx(
        1.5 * math.sqrt(3)
    )


def test_reference_energy_does_not_depend_on_the_orientation_itself() -> None:
    indices = MillerIndices(np.eye(3) * 4.0, 225)
    # The planes of the other orientation enclose a rhombic dodecahedron, whose corners
    # lie outside the cube.
    energies = {(1, 1, 0): 1.0, (1, 0, 0): 1.0}
    assert wulff_reference_energy((1, 0, 0), energies, indices) == pytest.approx(
        math.sqrt(2)
    )
