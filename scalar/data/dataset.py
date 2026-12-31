"""Slab units and labels of the training data, read from one parquet table."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from torch import Tensor
from torch.utils.data import Dataset

from scalar.data.slab_units import ADSORBATES, SlabUnits

LABEL_COLUMNS = {
    "space_group": ["space_group"],
    "beah": ["beah"],
    "seah": ["seah"],
    "gamma_ref": ["gamma_ref"],
    "gmae": [f"gmae_{adsorbate}" for adsorbate in ADSORBATES],
}


class SlabUnitTable:
    """The table of slab units, held in memory as a few large tensors.

    Large tensors stay shared between the worker processes of a data loader, whereas
    millions of Python objects would be copied into each of them.

    A row describes one slab unit. Labels can be missing, and a training only needs the
    columns that it uses:

        atomic_numbers, frac_coords    atoms
        cell, lengths, angles          cell in angstrom and degrees
        space_group                    number of the space group of the parent bulk
        beah                           bulk energy above hull in eV/atom
        seah, gamma_ref                surface energy above hull and Wulff reference
                                       energy in J/m^2
        gmae_H, gmae_O, ...            global-minimum adsorption energies in eV
        split, surrogate_split         "train", "val" or "test"
        finetuning_her, ...            whether the slab unit is in the fine-tuning set
                                       of the reaction
        finetuning_validation          whether it validates the fine-tuning

    Args:
        path: The parquet file.
        labels: Labels to read, keys of `LABEL_COLUMNS`.
        features: NumPy file with the SevenNet features of all atoms in table order.

    Raises:
        ValueError: If the features belong to another table.
    """

    def __init__(
        self,
        path: str | Path,
        labels: Sequence[str] = (),
        features: str | Path | None = None,
    ) -> None:
        self.path = Path(path)
        geometry = ["atomic_numbers", "frac_coords", "cell", "lengths", "angles"]
        columns = [column for label in labels for column in LABEL_COLUMNS[label]]
        table = pq.read_table(self.path, columns=geometry + columns)
        sizes = pc.list_value_length(table["atomic_numbers"])
        self.num_atoms = _to_tensor(sizes).long()
        self.first_atom = self.num_atoms.cumsum(0) - self.num_atoms
        self.atomic_numbers = _to_tensor(table["atomic_numbers"])
        self.frac_coords = _to_tensor(table["frac_coords"]).float().view(-1, 3)
        self.cell = _to_tensor(table["cell"]).float().view(-1, 3, 3)
        self.lengths = _to_tensor(table["lengths"]).float().view(-1, 3)
        self.angles = _to_tensor(table["angles"]).float().view(-1, 3)
        self.labels = {
            label: torch.stack(
                [_to_tensor(table[column]).float() for column in LABEL_COLUMNS[label]],
                dim=1,
            )
            for label in labels
        }
        self.features = None
        if features is not None:
            self.features = torch.from_numpy(np.load(features))
            if len(self.features) != len(self.atomic_numbers):
                raise ValueError(
                    f"{features} holds {len(self.features)} atoms, but {path} holds "
                    f"{len(self.atomic_numbers)}."
                )

    def rows(self, column: str, value: str | bool = True) -> Tensor:
        """Find the rows that a column marks.

        Args:
            column: Name of the column, such as "split" or "finetuning_oer".
            value: Value of the column in the wanted rows.

        Returns:
            Row numbers in ascending order.
        """
        values = pq.read_table(self.path, columns=[column])[column]
        return torch.from_numpy(np.flatnonzero(pc.equal(values, value).to_numpy()))

    def finetuning_rows(self, reaction: str) -> Tensor:
        """Find the slab units that were selected for the fine-tuning for a reaction.

        Args:
            reaction: "her", "orr2e", "oer" or "orr4e".

        Returns:
            Row numbers. Those of the training set come first, then those of the
            validation set and of the test set.
        """
        selected = self.rows(f"finetuning_{reaction}")
        parts = [self.rows("split", name) for name in ("train", "val", "test")]
        return torch.cat([part[torch.isin(part, selected)] for part in parts])

    def batch(self, rows: Tensor) -> SlabUnits:
        """Collect slab units.

        Args:
            rows: Row numbers.

        Returns:
            The slab units in the order of the row numbers.
        """
        num_atoms = self.num_atoms[rows]
        shift = self.first_atom[rows] - (num_atoms.cumsum(0) - num_atoms)
        atoms = torch.arange(int(num_atoms.sum())) + shift.repeat_interleave(num_atoms)
        return SlabUnits(
            atomic_numbers=self.atomic_numbers[atoms].long(),
            frac_coords=self.frac_coords[atoms],
            num_atoms=num_atoms,
            cell=self.cell[rows],
            lengths=self.lengths[rows],
            angles=self.angles[rows],
            targets={name: values[rows] for name, values in self.labels.items()},
            features=None if self.features is None else self.features[atoms].float(),
        )


class SlabUnitDataset(Dataset):
    """Part of the table, from which a data loader takes whole batches.

    Args:
        table: The table.
        rows: Row numbers that belong to the part.
    """

    def __init__(self, table: SlabUnitTable, rows: Tensor) -> None:
        self.table = table
        self.rows = rows

    def __len__(self) -> int:
        """Return the number of slab units."""
        return len(self.rows)

    def __getitem__(self, index: int) -> SlabUnits:
        """Return one slab unit as a batch of its own."""
        return self.table.batch(self.rows[[index]])

    def __getitems__(self, indices: list[int]) -> SlabUnits:
        """Return the slab units of one batch."""
        return self.table.batch(self.rows[indices])


def _to_tensor(column: pa.ChunkedArray) -> Tensor:
    """Join the numbers of a column and drop its nesting. Missing numbers become NaN."""
    array = column.combine_chunks()
    while pa.types.is_nested(array.type):
        array = array.flatten()
    return torch.tensor(array.to_numpy(zero_copy_only=False))
