"""Compute the SevenNet features on which the surrogates are trained.

The features of all atoms are written to one NumPy file in the order of the table.
SevenNet stays unchanged during the training, so they are computed only once.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from scalar.data.dataset import SlabUnitTable
from scalar.evaluation.energy.sevennet import weights_file
from scalar.models.surrogate.sevennet_features import SevenNetFeaturizer
from scalar.utils.download import download_data

NUM_FEATURES = 128
BATCH_SIZE = 4096  # slab units


def main() -> None:
    """Write the features of all atoms of a table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="NumPy file to write")
    parser.add_argument("--table", type=Path, help="instead of the SCALAR dataset")
    parser.add_argument(
        "--sevennet",
        default="7net-omni",
        help="name or weights file of the SevenNet potential",
    )
    parser.add_argument("--device", default="cuda", help="device of the calculation")
    arguments = parser.parse_args()
    table = SlabUnitTable(arguments.table or download_data("slab_units.parquet"))
    featurizer = SevenNetFeaturizer(weights_file(arguments.sevennet), arguments.device)

    # The file is renamed only when it is complete, so that an interrupted run cannot be
    # mistaken for a finished one.
    unfinished = arguments.output.with_name(f"{arguments.output.name}.part")
    features = np.lib.format.open_memmap(
        unfinished,
        mode="w+",
        dtype=np.float16,
        shape=(len(table.atomic_numbers), NUM_FEATURES),
    )
    rows = torch.arange(len(table.num_atoms))
    for batch in tqdm(rows.split(BATCH_SIZE), desc="Batches of slab units"):
        values = featurizer(table.batch(batch)).half().cpu().numpy()
        first = int(table.first_atom[batch[0]])
        features[first : first + len(values)] = values
    features.flush()
    unfinished.rename(arguments.output)


if __name__ == "__main__":
    main()
