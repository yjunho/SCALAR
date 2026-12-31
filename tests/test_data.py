"""Slab units and the table that they are read from."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

from scalar.data.datamodule import SlabUnitDataModule
from scalar.data.dataset import SlabUnitTable
from scalar.data.slab_units import SlabUnits, cell_vectors


def test_batch_holds_the_requested_rows(table: SlabUnitTable) -> None:
    rows = torch.tensor([5, 2, 9])
    batch = table.batch(rows)
    stored = pq.read_table(table.path).take(rows.tolist()).to_pylist()
    expected = [number for row in stored for number in row["atomic_numbers"]]
    assert batch.atomic_numbers.tolist() == expected
    coords = np.concatenate([row["frac_coords"] for row in stored])
    np.testing.assert_allclose(batch.frac_coords, coords, atol=1e-7)
    np.testing.assert_allclose(batch.lengths[1], stored[1]["lengths"], atol=1e-6)


def test_missing_labels_are_nan(table: SlabUnitTable) -> None:
    stored = pq.read_table(table.path)["gmae_O"].to_pylist()
    missing = torch.tensor([value is None for value in stored])
    assert missing.any()
    assert torch.equal(table.labels["gmae"][:, 1].isnan(), missing)


def test_select_keeps_the_atoms_of_the_wanted_units(slab_units: SlabUnits) -> None:
    wanted = torch.arange(len(slab_units)) % 3 == 0
    kept = slab_units.select(wanted).to_atoms()
    expected = [
        atoms for atoms, keep in zip(slab_units.to_atoms(), wanted, strict=True) if keep
    ]
    assert kept == expected


def test_shift_in_the_plane_keeps_heights_and_distances(slab_units: SlabUnits) -> None:
    before = slab_units.to_atoms()
    shifted = slab_units.shifted_in_plane()
    assert torch.equal(shifted.frac_coords[:, 2], slab_units.frac_coords[:, 2])
    for old, new in zip(before, shifted.to_atoms(), strict=True):
        np.testing.assert_allclose(
            new.get_all_distances(mic=True), old.get_all_distances(mic=True), atol=1e-4
        )


def test_cell_vectors_have_the_given_lengths_and_angles() -> None:
    lengths, angles = [3.1, 4.2, 9.7], [95.0, 81.0, 117.0]
    cell = cell_vectors(lengths, angles)
    norms = np.linalg.norm(cell, axis=1)
    cosines = [
        cell[i] @ cell[j] / norms[i] / norms[j] for i, j in ((1, 2), (0, 2), (0, 1))
    ]
    np.testing.assert_allclose(norms, lengths)
    np.testing.assert_allclose(np.degrees(np.arccos(cosines)), angles)


def test_impossible_cells_give_no_structure(slab_units: SlabUnits) -> None:
    assert np.isnan(cell_vectors([3.0, 3.0, 3.0], [170.0, 100.0, 60.0])).all()
    slab_units.cell[4] = torch.nan
    atoms = slab_units.to_atoms()
    assert [index for index, unit in enumerate(atoms) if unit is None] == [4]


def test_label_statistics_skip_missing_values(table_path: Path) -> None:
    data = SlabUnitDataModule(str(table_path), batch_size=4, labels=["gmae"])
    data.setup()
    stored = pq.read_table(table_path, filters=[("split", "==", "train")])
    values = [value for value in stored["gmae_OH"].to_pylist() if value is not None]
    statistics = data.label_statistics("gmae")
    assert statistics["mean"][2] == pytest.approx(np.mean(values), abs=1e-6)
    assert statistics["std"][2] == pytest.approx(np.std(values), abs=1e-6)


def test_finetuning_rows_start_with_the_training_set(table: SlabUnitTable) -> None:
    rows = table.finetuning_rows("oer")
    splits = pq.read_table(table.path)["split"].to_pylist()
    parts = [splits[row] for row in rows]
    assert sorted(rows.tolist()) == list(range(0, 48, 4))
    assert parts == sorted(parts, key=("train", "val", "test").index)


def test_every_finetuning_epoch_draws_other_training_rows(table_path: Path) -> None:
    data = SlabUnitDataModule(str(table_path), batch_size=4, finetuning_set="oer")
    data.setup()
    epochs = []
    for epoch in (0, 1, 1):
        data.trainer = SimpleNamespace(current_epoch=epoch)
        epochs.append(data.train_dataloader().dataset.rows)
    selected = data.table.finetuning_rows("oer")
    training = data.table.rows("split", "train")
    for rows in epochs:
        assert torch.equal(rows[: len(selected)], selected)
        assert torch.isin(rows[len(selected) :], training).all()
        assert len(rows) == 2 * len(selected)
    assert not torch.equal(epochs[0], epochs[1])
    assert torch.equal(epochs[1], epochs[2])
