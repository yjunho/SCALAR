"""Atomic features from the SevenNet-Omni interatomic potential."""

from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from sevenn import _keys as KEY
from sevenn.util import model_from_checkpoint
from torch import Tensor
from torch_geometric.data import Batch

from scalar.data.slab_units import SlabUnits
from scalar.evaluation.energy.sevennet import to_graph

READOUT = (
    "reduce_input_to_hidden",
    "reduce_hidden_to_energy",
    "rescale_atomic_energy",
    "reduce_total_enegy",
    "force_output",
)
CHUNK_SIZE = 128  # slab units


class SevenNetFeaturizer:
    """SevenNet-Omni without its energy readout.

    Args:
        checkpoint: File with the weights of SevenNet-Omni.
        device: Device of the calculation.
    """

    def __init__(self, checkpoint: str | Path, device: str | torch.device) -> None:
        # The surrogates of the paper belong to features without FlashTP. SevenNet
        # prints what it does.
        with redirect_stdout(StringIO()):
            model, config = model_from_checkpoint(str(checkpoint), enable_flash=False)
        for name in READOUT:
            model.delete_module_by_key(name)
        model.set_is_batch_data(True)
        self.model = model.to(device).eval()
        self.cutoff = config[KEY.CUTOFF]
        self.device = device

    @torch.no_grad()
    def __call__(self, slab_units: SlabUnits) -> Tensor:
        """Compute the features of the atoms.

        Args:
            slab_units: The slab units.

        Returns:
            Invariant features, shape (atoms, 128).
        """
        first_atoms = np.cumsum(slab_units.num_atoms.tolist())[:-1]
        numbers = np.split(slab_units.atomic_numbers.cpu().numpy(), first_atoms)
        coords = np.split(slab_units.frac_coords.cpu().numpy(), first_atoms)
        cells = slab_units.cell.cpu().numpy()
        graphs = []
        for parts in zip(numbers, coords, cells, strict=True):
            # The surface normal is not periodic. Stacked terminations and orientations
            # of the same bulk would otherwise be the same crystal.
            atoms = Atoms(
                numbers=parts[0],
                scaled_positions=parts[1],
                cell=parts[2],
                pbc=(True, True, False),
            )
            graphs.append(to_graph(atoms, self.cutoff, channel="oc20"))
        features = []
        for start in range(0, len(graphs), CHUNK_SIZE):
            batch = Batch.from_data_list(graphs[start : start + CHUNK_SIZE])
            features.append(self.model(batch.to(self.device))[KEY.NODE_FEATURE])
        return torch.cat(features)
