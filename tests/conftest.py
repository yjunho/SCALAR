"""Small inputs that several tests share."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from copy import deepcopy
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from ase import Atoms
from ase.calculators.emt import EMT
from pymatgen.core import Lattice, Structure

from scalar.data.dataset import LABEL_COLUMNS, SlabUnitTable
from scalar.data.slab_units import SlabUnits, cell_vectors
from scalar.evaluation.energy.convex_hull import ConvexHull
from scalar.models.diffusion.module import LatentDiffusion, latent_std
from scalar.models.vae.module import VAE

# The tests run on the CPU, also on a computer with a GPU.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
# With this variable, a command that fails would not exit.
os.environ.pop("HYDRA_FULL_ERROR", None)
NUM_UNITS = 48


@pytest.fixture(autouse=True)
def seed() -> None:
    """Give every test the same random numbers."""
    torch.manual_seed(0)


@pytest.fixture(scope="session")
def table_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Table of random slab units with the columns of the training data."""
    rng = np.random.default_rng(0)
    rows = []
    for index in range(NUM_UNITS):
        num_atoms = int(rng.integers(2, 7))
        lengths = rng.uniform(3.0, 6.0, 3).tolist()
        angles = rng.uniform(70.0, 110.0, 3).tolist()
        labels = {
            column: float(rng.normal()) if rng.random() > 0.1 else None
            for columns in LABEL_COLUMNS.values()
            for column in columns
        }
        row = {
            "surface_id": f"surface_{index}",
            "atomic_numbers": rng.integers(1, 90, num_atoms).tolist(),
            "frac_coords": rng.random((num_atoms, 3)).astype(np.float32).tolist(),
            "cell": cell_vectors(lengths, angles).astype(np.float32).tolist(),
            "lengths": np.float32(lengths).tolist(),
            "angles": np.float32(angles).tolist(),
            **labels,
            "space_group": int(rng.integers(1, 231)),
            "split": ("train", "train", "train", "val", "test")[index % 5],
            "surrogate_split": ("train", "train", "val", "train", "test")[index % 5],
            "finetuning_oer": index % 4 == 0,
            "finetuning_validation": index % 5 == 3,
        }
        rows.append(row)
    path = tmp_path_factory.mktemp("data") / "slab_units.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


@pytest.fixture
def table(table_path: Path) -> SlabUnitTable:
    """The table in memory with all labels."""
    return SlabUnitTable(table_path, list(LABEL_COLUMNS))


@pytest.fixture
def slab_units(table: SlabUnitTable) -> SlabUnits:
    """Batch of ten slab units with different numbers of atoms."""
    return table.batch(torch.arange(10))


@pytest.fixture(scope="session")
def trained(table_path: Path) -> LatentDiffusion:
    """Diffusion model with few weights that has learned the table a little."""
    torch.manual_seed(0)
    batch = SlabUnitTable(table_path, ["space_group", "beah", "seah", "gmae"]).batch(
        torch.arange(NUM_UNITS)
    )
    weights = ("elements", "lengths", "angles", "frac_coords", "kl")
    vae = VAE(
        latent_dim=4,
        width=32,
        num_heads=2,
        num_layers=1,
        loss_weights={**dict.fromkeys(weights, 1.0), "kl": 1e-3},
    )
    _fit(vae, batch)
    model = LatentDiffusion(
        vae=dict(vae.hparams),
        latent_std=latent_std(vae.eval(), [batch]),
        target_statistics={
            "beah": {"mean": [0.0], "std": [1.0]},
            "seah": {"mean": [0.0], "std": [1.0]},
            "gmae": {"mean": [0.0] * 4, "std": [1.0] * 4},
        },
        width=32,
        num_heads=2,
        num_layers=2,
        embedding_dim=8,
    )
    model.vae.load_state_dict(vae.state_dict())
    _fit(model, batch)
    return model.eval()


@pytest.fixture
def diffusion(trained: LatentDiffusion) -> LatentDiffusion:
    """Copy of the diffusion model that a test may change."""
    return deepcopy(trained)


@pytest.fixture
def vae(diffusion: LatentDiffusion) -> VAE:
    """Autoencoder of the diffusion model."""
    return diffusion.vae


def _fit(model: VAE | LatentDiffusion, batch: SlabUnits) -> None:
    parameters = [weight for weight in model.parameters() if weight.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=3e-3)
    for _ in range(300):
        optimizer.zero_grad()
        model.training_step(batch, 0).backward()
        optimizer.step()


@pytest.fixture
def platinum() -> Structure:
    """Conventional cell of platinum."""
    return Structure.from_spacegroup(225, Lattice.cubic(3.92), ["Pt"], [[0, 0, 0]])


@pytest.fixture
def alloy() -> Structure:
    """Cubic crystal of AuCu3."""
    coords = [[0, 0, 0], [0, 0.5, 0.5]]
    return Structure.from_spacegroup(221, Lattice.cubic(3.75), ["Au", "Cu"], coords)


@pytest.fixture
def known_bulks(alloy: Structure, tmp_path: Path) -> Path:
    """Table of known bulks with the cubic crystal of AuCu3 as its only entry."""
    row = {
        "reduced_formula": alloy.composition.reduced_formula,
        "atomic_numbers": list(alloy.atomic_numbers),
        "frac_coords": alloy.frac_coords.tolist(),
        "cell": alloy.lattice.matrix.tolist(),
        "in_dataset": True,
    }
    pq.write_table(pa.Table.from_pylist([row]), tmp_path / "bulks.parquet")
    return tmp_path / "bulks.parquet"


@pytest.fixture
def phases(tmp_path: Path) -> Path:
    """Table with the phases of two elements and two compounds."""
    phases = {
        "chemical_system": ["Pt", "Co", "Co-Pt", "Co-Pt"],
        "formula": ["Pt", "Co", "CoPt", "CoPt3"],
        # The last phase lies above the hull.
        "energy": [-1.0, -2.0, -5.0, -6.0],
    }
    pq.write_table(pa.table(phases), tmp_path / "phases.parquet")
    return tmp_path / "phases.parquet"


@pytest.fixture
def hull(phases: Path) -> ConvexHull:
    """Convex hull of the phases in the table."""
    return ConvexHull(phases)


@pytest.fixture
def emt_energies() -> Callable[[Iterable[Atoms]], list[float]]:
    """Function that computes energies in eV with effective medium theory."""

    def energies(structures: Iterable[Atoms]) -> list[float]:
        results = []
        for atoms in structures:
            atoms = atoms.copy()
            atoms.calc = EMT()
            results.append(atoms.get_potential_energy())
        return results

    return energies
