"""Energies of structures, convex hull and energies above hull."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pytest
from ase import Atoms
from pymatgen.core import Composition, Lattice, Structure
from sevenn.util import pretrained_name_to_path
from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator

from scalar.evaluation.energy.convex_hull import ConvexHull, mp2020_correction
from scalar.evaluation.energy.dispersion import sevennet_d3
from scalar.evaluation.energy.sevennet import (
    EnergyFunction,
    energy_function,
    use_flash,
)
from scalar.evaluation.energy.surface_energy import surface_energy
from scalar.evaluation.metrics.bulk_stability import bulk_energy_above_hull
from scalar.evaluation.metrics.surface_stability import surface_stability
from scalar.evaluation.surface.bulk_to_slab_unit import cut_bulk
from scalar.evaluation.surface.slab_unit_to_slab import build_slab


def test_hull_energies(hull: ConvexHull) -> None:
    compositions = [Composition(name) for name in ("Pt2", "Co2Pt2", "CoPt3", "PtAu")]
    expected = [-1.0, -2.5, (-5.0 - 2.0) / 4, np.nan]
    np.testing.assert_allclose(hull.energies(compositions), expected)


def test_bulk_energy_above_hull(hull: ConvexHull) -> None:
    slab_units = [Atoms("Pt2Co2"), Atoms("Pt")]
    beah = bulk_energy_above_hull(slab_units, [-9.2, -1.3], hull)
    # A crystal below the hull counts as stable.
    np.testing.assert_allclose(beah, [0.2, 0.0], atol=1e-12)


def test_correction_applies_to_oxides_only() -> None:
    coords = [[0, 0, 0], [0.5, 0.5, 0.5]]
    oxide = Structure(Lattice.cubic(3.0), ["Mg", "O"], coords)
    alloy = Structure(Lattice.cubic(3.0), ["Co", "Pt"], coords)
    assert mp2020_correction(oxide) == pytest.approx(-0.687)
    assert mp2020_correction(alloy) == 0.0


def test_surface_energy_is_shared_by_both_sides() -> None:
    slab = Atoms("Pt4", cell=[2.0, 3.0, 30.0])
    # An excess of 1.2 eV on 12 square angstrom is 0.1 eV per square angstrom.
    assert surface_energy(slab, -18.8, -5.0) == pytest.approx(1.602176634)


def test_close_packed_surface_is_stable(
    platinum: Structure, emt_energies: EnergyFunction
) -> None:
    slab_units = [
        cut for miller in ((1, 1, 1), (1, 1, 0)) for cut in cut_bulk(platinum, miller)
    ]
    close_packed, open_surface = surface_stability(slab_units, emt_energies)
    assert close_packed.seah == pytest.approx(0.0, abs=1e-9)
    assert close_packed.gamma < open_surface.gamma
    # The open surface can form facets of close-packed orientations.
    assert open_surface.gamma > open_surface.gamma_ref
    assert open_surface.seah == pytest.approx(
        open_surface.gamma - open_surface.gamma_ref
    )


def test_unstable_termination_has_an_energy_above_hull(
    emt_energies: EnergyFunction,
) -> None:
    layered = Structure(
        Lattice.tetragonal(2.65, 7.5),
        ["Pt", "Pt", "Cu", "Cu"],
        [[0, 0, 0], [0.5, 0.5, 0.25], [0, 0, 0.5], [0.5, 0.5, 0.75]],
    )
    cuts = cut_bulk(layered, (0, 0, 1))
    surfaces = surface_stability(cuts, emt_energies)
    gamma = np.array([surface.gamma for surface in surfaces])
    seah = np.array([surface.seah for surface in surfaces])
    assert len(cuts) == 4
    assert np.ptp(gamma) > 0.1
    np.testing.assert_allclose(seah, gamma - gamma.min(), atol=1e-9)


def test_negative_surface_energy_gives_no_energy_above_hull(
    platinum: Structure, emt_energies: EnergyFunction
) -> None:
    def energies(structures: Iterable[Atoms]) -> list[float]:
        bulk, slab, *others = emt_energies(structures)
        return [bulk, slab - 100.0, *others]

    (surface,) = surface_stability(cut_bulk(platinum, (1, 1, 1)), energies)
    assert surface.gamma < 0
    assert np.isnan(surface.gamma_ref)
    assert np.isnan(surface.seah)


def test_energies_do_not_depend_on_the_batch(platinum: Structure) -> None:
    # SevenNet contains this small potential.
    energies = energy_function(pretrained_name_to_path("7net-0"), "oc20", gpus=[])
    slab_unit = cut_bulk(platinum, (1, 1, 1))[0]
    structures = [slab_unit, build_slab(slab_unit, 15.0), slab_unit.repeat((2, 1, 1))]
    alone = [energies([structure])[0] for structure in structures]
    assert energies(structures) == pytest.approx(alone, abs=1e-3)
    assert alone[2] == pytest.approx(2 * alone[0], abs=1e-3)


def test_kernels_of_flashtp_need_a_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "scalar.evaluation.energy.sevennet.is_flash_available", lambda: True
    )
    assert use_flash("cuda")
    assert not use_flash("cpu")


def test_dispersion_corrections_are_added_to_the_potential(platinum: Structure) -> None:
    potential = pretrained_name_to_path("7net-0")
    slab_unit = cut_bulk(platinum, (1, 1, 1))[0]
    slab_unit.calc = sevennet_d3(potential, "cpu")
    total = slab_unit.get_potential_energy()
    slab_unit.calc = TorchDFTD3Calculator(damping="bj", xc="rpbe", abc=False)
    correction = slab_unit.get_potential_energy()
    assert correction < -1.0
    without = energy_function(potential, "oc20", gpus=[])([slab_unit])[0]
    assert total == pytest.approx(without + correction, abs=1e-3)
