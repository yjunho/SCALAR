"""Energies from the SevenNet-Omni interatomic potential.

SevenNet-Omni has one output channel per dataset that it was trained on. The channel
"mpa" follows the PBE energies of the Materials Project and Alexandria and is compared
with convex hulls. The channel "oc20" follows the RPBE energies of the Open Catalyst
data and is used for surfaces.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Future
from contextlib import redirect_stdout
from io import StringIO
from itertools import islice
from pathlib import Path

import torch
from ase import Atoms
from sevenn import _keys as KEY
from sevenn.atom_graph_data import AtomGraphData
from sevenn.nn.flash_helper import is_flash_available
from sevenn.train.dataload import unlabeled_atoms_to_graph
from sevenn.util import model_from_checkpoint, pretrained_name_to_path
from torch_geometric.data import Batch

from scalar.utils.parallel import gpu_pool

logging.getLogger("flashTP_e3nn").setLevel(logging.WARNING)

EnergyFunction = Callable[[Iterable[Atoms]], list[float]]

CHUNK_SIZE = 512
# Structures per forward pass, by the largest number of atoms in a structure.
BATCH_SIZES = {30: 64, 80: 16, 150: 8, 250: 4, float("inf"): 2}


def weights_file(source: str) -> str:
    """Find the weights of a SevenNet potential.

    Args:
        source: Path of the file or name of a published potential, such as "7net-omni",
            which is downloaded the first time.

    Returns:
        Path of the file.
    """
    return source if Path(source).is_file() else pretrained_name_to_path(source)


def use_flash(device: str) -> bool:
    """Decide whether SevenNet uses the kernels of FlashTP, which are faster.

    Args:
        device: Device of the calculation.

    Returns:
        True on a GPU if FlashTP is installed.
    """
    return device != "cpu" and is_flash_available()


def to_graph(atoms: Atoms, cutoff: float, channel: str) -> AtomGraphData:
    """Build the input of SevenNet for one structure.

    Args:
        atoms: The structure.
        cutoff: Cutoff radius of the potential in angstrom.
        channel: Output channel of the potential.

    Returns:
        The graph of atoms and their neighbors.
    """
    graph = AtomGraphData.from_numpy_dict(unlabeled_atoms_to_graph(atoms, cutoff))
    graph[KEY.DATA_MODALITY] = channel
    return graph


class SevenNetEnergies:
    """Single-point energies of many structures on one device.

    Args:
        checkpoint: File with the weights of SevenNet-Omni.
        channel: Output channel, "mpa" or "oc20".
        device: Device of the calculation.
    """

    def __init__(
        self, checkpoint: str | Path, channel: str, device: str = "cuda"
    ) -> None:
        # SevenNet prints what it does.
        with redirect_stdout(StringIO()):
            model, config = model_from_checkpoint(
                str(checkpoint), enable_flash=use_flash(device)
            )
        model.delete_module_by_key("force_output")
        model.set_is_batch_data(True)
        self.model = model.to(device).eval()
        self.cutoff = config[KEY.CUTOFF]
        self.channel = channel
        self.device = device

    def __call__(self, structures: Iterable[Atoms]) -> list[float]:
        """Compute the energies.

        Args:
            structures: The structures. They are consumed in chunks, so a generator
                keeps the memory small.

        Returns:
            Total energies in eV.
        """
        structures = iter(structures)
        energies = []
        while chunk := list(islice(structures, CHUNK_SIZE)):
            energies += self._energies_of_chunk(chunk)
        return energies

    def _energies_of_chunk(self, structures: list[Atoms]) -> list[float]:
        energies = [0.0] * len(structures)
        smallest = 0
        for largest, batch_size in BATCH_SIZES.items():
            group = [
                index
                for index, atoms in enumerate(structures)
                if smallest < len(atoms) <= largest
            ]
            smallest = largest
            torch.cuda.empty_cache()
            for start in range(0, len(group), batch_size):
                batch = group[start : start + batch_size]
                graphs = [
                    to_graph(structures[index], self.cutoff, self.channel)
                    for index in batch
                ]
                for index, energy in zip(
                    batch, self._energies_of_batch(graphs), strict=True
                ):
                    energies[index] = energy
        return energies

    @torch.no_grad()
    def _energies_of_batch(self, graphs: list[AtomGraphData]) -> list[float]:
        try:
            output = self.model(Batch.from_data_list(graphs).to(self.device))
            return output[KEY.PRED_TOTAL_ENERGY].tolist()
        except torch.cuda.OutOfMemoryError:
            if len(graphs) == 1:
                raise
        torch.cuda.empty_cache()
        half = len(graphs) // 2
        first, second = graphs[:half], graphs[half:]
        return self._energies_of_batch(first) + self._energies_of_batch(second)


class SevenNetEnergyPool:
    """Single-point energies of many structures on several GPUs.

    Each GPU has a process of its own, because the FlashTP kernels of SevenNet work only
    on the current GPU of a process.

    Args:
        checkpoint: File with the weights of SevenNet-Omni.
        channel: Output channel, "mpa" or "oc20".
        gpus: Indices of the GPUs.
    """

    def __init__(
        self, checkpoint: str | Path, channel: str, gpus: Sequence[int]
    ) -> None:
        self.executor = gpu_pool(gpus, 1, _start_worker, checkpoint, channel)
        self.max_pending = 2 * len(gpus)

    def __call__(self, structures: Iterable[Atoms]) -> list[float]:
        """Compute the energies.

        Args:
            structures: The structures. They are consumed in chunks, so a generator
                keeps the memory small.

        Returns:
            Total energies in eV.
        """
        structures = iter(structures)
        energies: list[float] = []
        pending: deque[Future] = deque()
        while chunk := list(islice(structures, CHUNK_SIZE)):
            pending.append(self.executor.submit(_energies_in_worker, chunk))
            if len(pending) == self.max_pending:
                energies += pending.popleft().result()
        for chunk_energies in pending:
            energies += chunk_energies.result()
        return energies


def energy_function(
    checkpoint: str | Path, channel: str, gpus: Sequence[int]
) -> EnergyFunction:
    """Prepare the calculation of single-point energies.

    Args:
        checkpoint: File with the weights of SevenNet-Omni.
        channel: Output channel, "mpa" or "oc20".
        gpus: Indices of the GPUs to use. The CPU is used when there are none.

    Returns:
        Function from structures to their total energies in eV.
    """
    if list(gpus) in ([], [0]):
        return SevenNetEnergies(checkpoint, channel, "cuda" if gpus else "cpu")
    return SevenNetEnergyPool(checkpoint, channel, gpus)


_energies_of_this_process: SevenNetEnergies


def _start_worker(checkpoint: str | Path, channel: str) -> None:
    global _energies_of_this_process
    _energies_of_this_process = SevenNetEnergies(checkpoint, channel)


def _energies_in_worker(structures: list[Atoms]) -> list[float]:
    return _energies_of_this_process(structures)
