"""Uniqueness, novelty, overpotentials, target matching and the summary."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
from pymatgen.core import Lattice, Structure

from scalar.evaluation.energy.electrochemistry import CORRECTIONS, overpotential
from scalar.evaluation.metrics.novelty import (
    KnownBulks,
    conventional_bulk,
    is_novel,
    is_unique,
)
from scalar.evaluation.metrics.target_matching import meets_targets
from scalar.evaluation.pipeline import evaluate_activity, summarize
from scalar.evaluation.surface.bulk_to_slab_unit import cut_bulk


def test_repeated_crystals_are_not_unique(
    platinum: Structure, alloy: Structure
) -> None:
    first, second = cut_bulk(platinum, (1, 1, 1)) + cut_bulk(alloy, (1, 1, 1))
    assert is_unique([first, second, first.repeat((2, 1, 1))]).tolist() == [
        True,
        True,
        False,
    ]


def test_known_bulk_is_not_novel(alloy: Structure, known_bulks: Path) -> None:
    layered = Structure(
        Lattice.tetragonal(2.7, 8.4),
        ["Au", "Cu", "Cu", "Cu"],
        [[0, 0, 0], [0.5, 0.5, 0.25], [0, 0, 0.5], [0.5, 0.5, 0.75]],
    )
    slab_units = cut_bulk(alloy, (1, 1, 0))[:1] + cut_bulk(layered, (0, 0, 1))[:1]
    bulks = [conventional_bulk(slab_unit) for slab_unit in slab_units]
    # Without a parent bulk, a slab unit does not count as novel.
    known = KnownBulks(known_bulks, only="in_dataset")
    assert is_novel([*bulks, None], known).tolist() == [False, True, False]


def test_marked_bulks_are_known(
    alloy: Structure, known_bulks: Path, tmp_path: Path
) -> None:
    table = pq.read_table(known_bulks).drop_columns(["in_dataset"])
    # All rows count if none can be marked.
    for marks, expected in ((None, 1), ([[True]], 1), ([[False]], 0)):
        marked = table if marks is None else table.append_column("in_dataset", marks)
        pq.write_table(marked, tmp_path / "marked.parquet")
        known = KnownBulks(tmp_path / "marked.parquet", only="in_dataset")
        assert len(known.of_composition(alloy.composition)) == expected


@pytest.mark.parametrize(
    ("reaction", "free_energies", "expected"),
    [
        ("her", (0.0, 9.0, 9.0, 9.0), 0.0),
        ("her", (-0.3, 9.0, 9.0, 9.0), 0.3),
        ("orr2e", (9.0, 9.0, 9.0, 4.22), 0.0),
        ("orr2e", (9.0, 9.0, 9.0, 4.02), 0.2),
        # All steps of an ideal catalyst need 1.23 eV.
        ("oer", (9.0, 2.46, 1.23, 3.69), 0.0),
        ("orr4e", (9.0, 2.46, 1.23, 3.69), 0.0),
        ("oer", (9.0, 1.6, 0.8, 4.0), 2.4 - 1.23),
        ("orr4e", (9.0, 1.6, 0.8, 4.0), 1.23 - 0.8),
    ],
)
def test_overpotentials(
    reaction: str, free_energies: tuple[float, ...], expected: float
) -> None:
    gmae = torch.tensor(free_energies, dtype=torch.double) - torch.tensor(CORRECTIONS)
    assert float(overpotential(reaction, gmae)) == pytest.approx(expected, abs=1e-6)


def test_missing_energy_gives_no_overpotential() -> None:
    gmae = {
        "O": np.array([1.5, np.nan]),
        "OH": np.array([0.8, 0.8]),
        "OOH": np.array([3.6, 3.6]),
    }
    results = evaluate_activity(gmae)
    assert set(results) == {
        "overpotential_orr2e",
        "overpotential_oer",
        "overpotential_orr4e",
    }
    assert np.isnan(results["overpotential_oer"]).tolist() == [False, True]
    assert np.isfinite(results["overpotential_orr2e"]).all()


def test_all_targets_have_to_be_met() -> None:
    values = np.array([[1.0, 2.0], [1.0, 2.4], [np.nan, 2.0], [1.1, np.nan]])
    targets = np.array([[1.1, 2.1], [1.0, 2.0], [1.0, 2.0], [1.0, np.nan]])
    assert meets_targets(values, targets, 0.2).tolist() == [True, False, False, True]


def test_summary_counts_undefined_values_as_failures() -> None:
    results = {
        "beah": np.array([0.05, 0.05, np.nan, 0.3]),
        "seah": np.array([0.0, np.nan, 0.0, 0.0]),
        "stable": np.array([True, False, False, False]),
        "unique": np.array([True, True, True, False]),
        "novel": np.array([True, False, True, True]),
        "gmae_O": np.array([1.0, 1.4, np.nan, 3.0]),
        "target_O": np.full(4, 1.1),
        "overpotential_her": np.array([0.1, 0.3, np.nan, 0.2]),
    }
    summary = summarize(results)
    assert summary["stable_bulk"] == 0.5
    assert summary["stable_surface"] == 0.75
    assert summary["stable_unique_novel"] == 0.25
    assert summary["targets_met_within_0.2_eV"] == 0.25
    assert summary["targets_met_within_0.5_eV"] == 0.5
    assert summary["median_overpotential_her"] == pytest.approx(0.2)
