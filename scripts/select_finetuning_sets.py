"""Select the fine-tuning set of each reaction from the labels of the dataset.

A set holds the slab units whose overpotential is in the lowest 5% of those labeled for
the reaction and which meet both stability criteria. Of identical slab units, only the
first is kept. The SCALAR dataset already marks these sets in its columns
`finetuning_*`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from scalar.data.dataset import SlabUnitTable
from scalar.data.slab_units import ADSORBATES, SlabUnits
from scalar.evaluation.energy.electrochemistry import REACTIONS, overpotential
from scalar.evaluation.pipeline import MAX_BEAH, MAX_SEAH
from scalar.utils.download import download_data

FRACTION = 0.05
# Overpotentials below which this fraction of the labeled slab units lies. The quantiles
# also count 20 slab units of a single atom, which the dataset leaves out.
PAPER_LIMITS = {
    "her": 0.055145739431899536,  # V
    "orr2e": 0.4858117673227441,  # V
    "oer": 0.7611929077525862,  # V
    "orr4e": 0.7532332366704707,  # V
}


def main() -> None:
    """Write a copy of the table that marks the selected slab units."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="table to write")
    parser.add_argument("--table", type=Path, help="instead of the SCALAR dataset")
    parser.add_argument(
        "--fraction",
        type=float,
        default=FRACTION,
        help="fraction of the labeled slab units to select (default: %(default)s)",
    )
    arguments = parser.parse_args()
    path = arguments.table or download_data("slab_units.parquet")
    table = pq.read_table(path)
    as_in_paper = arguments.table is None and arguments.fraction == FRACTION
    active = _low_overpotential(table, None if as_in_paper else arguments.fraction)

    # Of identical slab units only the first is kept. The training set comes first, then
    # the validation set and the test set.
    split = np.array(table["split"])
    any_reaction = np.logical_or.reduce(list(active.values()))
    rows = np.concatenate(
        [
            np.flatnonzero(any_reaction & (split == name))
            for name in ("train", "val", "test")
        ]
    )
    slab_units = SlabUnitTable(path).batch(torch.from_numpy(rows))
    kept = np.zeros(len(table), dtype=bool)
    kept[rows[~_repeats_earlier(slab_units)]] = True
    kept &= table["beah"].to_numpy() < MAX_BEAH
    kept &= table["seah"].to_numpy() < MAX_SEAH

    marks = {reaction: chosen & kept for reaction, chosen in active.items()}
    # The validation loss on slab units that no reaction selects shows whether the model
    # forgets the rest of the dataset.
    marks["validation"] = (split == "val") & ~any_reaction
    for name, chosen in marks.items():
        column = f"finetuning_{name}"
        if column in table.column_names:
            table = table.drop_columns(column)
        table = table.append_column(column, pa.array(chosen))
        print(f"{column}: {chosen.sum():,} slab units")
    pq.write_table(table, arguments.output, compression="zstd", row_group_size=100_000)


def _low_overpotential(
    table: pa.Table, fraction: float | None
) -> dict[str, np.ndarray]:
    """Mark the slab units with the lowest overpotentials for each reaction."""
    labels = [table[f"gmae_{adsorbate}"].to_numpy() for adsorbate in ADSORBATES]
    gmae = torch.from_numpy(np.stack(labels, axis=1))
    marks = {}
    for reaction in REACTIONS:
        values = overpotential(reaction, gmae).numpy()
        limit = PAPER_LIMITS[reaction]
        if fraction is not None:
            limit = np.nanquantile(values, fraction)
        marks[reaction] = values <= limit
    return marks


def _repeats_earlier(slab_units: SlabUnits) -> np.ndarray:
    """Mark the slab units that equal an earlier one after rounding."""
    unit = np.repeat(np.arange(len(slab_units)), slab_units.num_atoms)
    coords = _in_thousandths(slab_units.frac_coords)
    atoms = np.column_stack([slab_units.atomic_numbers, coords])
    # The order of the atoms within a slab unit has no meaning.
    atoms = atoms[np.lexsort([*atoms.T[::-1], unit])]
    atoms = np.split(atoms, np.cumsum(slab_units.num_atoms)[:-1])
    cells = _in_thousandths(torch.cat([slab_units.lengths, slab_units.angles], dim=1))
    seen, repeated = set(), []
    for parts in zip(atoms, cells, strict=True):
        key = tuple(part.tobytes() for part in parts)
        repeated.append(key in seen)
        seen.add(key)
    return np.array(repeated)


def _in_thousandths(values: torch.Tensor) -> np.ndarray:
    return np.rint(values.double().numpy() * 1000).astype(np.int64)


if __name__ == "__main__":
    main()
