"""Build the table of known phases that defines the convex hull of the evaluation.

The table holds the entry of lowest energy for each composition in the compatible-PBE
subset of LeMat-Bulk. Entries with large residual forces, OQMD entries with Bi and one
entry with a wrong number of atoms are left out. The evaluation downloads the finished
table, phases_lemat.parquet, by default.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import gcd
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

REPOSITORY = "LeMaterial/LeMat-Bulk"
REVISION = "0dc17eea904b860ad7288141e9870f67f8e6bb2c"
SUBSET = "compatible_pbe"
COLUMNS = ["immutable_id", "nsites", "species_at_sites", "energy", "forces"]
MAX_FORCE = 0.05  # eV/angstrom


class Phase(NamedTuple):
    """The most stable known phase of one composition."""

    chemical_system: str
    formula: str
    energy: float  # eV for the formula as written
    id: str
    energy_per_atom: float  # eV


def main() -> None:
    """Write the table of known phases."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="table to write")
    parser.add_argument(
        "--source",
        type=Path,
        help=f"folder with the {SUBSET} files of LeMat-Bulk instead of a download",
    )
    parser.add_argument("--workers", type=int, default=8, help="number of processes")
    arguments = parser.parse_args()
    folder = arguments.source
    if folder is None:
        folder = snapshot_download(
            REPOSITORY,
            repo_type="dataset",
            revision=REVISION,
            allow_patterns=f"{SUBSET}/*.parquet",
        )
        folder = Path(folder) / SUBSET

    phases: dict[str, Phase] = {}
    with ProcessPoolExecutor(arguments.workers) as pool:
        for part in pool.map(_phases_in_file, sorted(folder.glob("*.parquet"))):
            for composition, phase in part.items():
                _keep_lower(phases, composition, phase)
    rows = sorted(phases.values(), key=lambda phase: phase.chemical_system)
    names = ("chemical_system", "formula", "energy", "id")
    table = pa.table({name: [getattr(row, name) for row in rows] for name in names})
    pq.write_table(table, arguments.output, compression="zstd", compression_level=19)
    print(f"{len(table):,} compositions")


def _phases_in_file(path: Path) -> dict[str, Phase]:
    """Find the most stable phase of every composition in one file."""
    phases: dict[str, Phase] = {}
    for batch in pq.ParquetFile(path).iter_batches(columns=COLUMNS):
        batch = batch.filter(_is_reliable(batch))
        columns = [batch[name].to_pylist() for name in COLUMNS[:4]]
        for name, num_sites, species, energy in zip(*columns, strict=True):
            counts = sorted(Counter(species).items())
            divisor = gcd(*(count for _, count in counts))
            composition = "".join(f"{e}{count // divisor}" for e, count in counts)
            phase = Phase(
                chemical_system="-".join(element for element, _ in counts),
                formula="".join(f"{element}{count}" for element, count in counts),
                energy=energy,
                id=name,
                energy_per_atom=energy / num_sites,
            )
            _keep_lower(phases, composition, phase)
    return phases


def _is_reliable(batch: pa.RecordBatch) -> pa.Array:
    """Mark the calculations that can be compared with each other."""
    forces = batch["forces"]
    counts = pc.fill_null(pc.list_value_length(forces), 0).to_numpy()
    norms = np.linalg.norm(forces.flatten().flatten().to_numpy().reshape(-1, 3), axis=1)
    largest = np.zeros(len(batch))
    first_atoms = np.cumsum(counts) - counts
    given = counts > 0
    largest[given] = np.maximum.reduceat(norms, first_atoms[given])
    relaxed = pa.array(largest <= MAX_FORCE)
    # One entry declares fewer atoms than it lists.
    complete = pc.equal(
        batch["nsites"], pc.list_value_length(batch["species_at_sites"])
    )
    # OQMD uses another pseudopotential for Bi than the other two databases.
    is_oqmd = pc.fill_null(pc.starts_with(batch["immutable_id"], "oqmd-"), False)
    has_bi = pa.array(
        ["Bi" in species for species in batch["species_at_sites"].to_pylist()]
    )
    return pc.and_(pc.and_(relaxed, complete), pc.invert(pc.and_(is_oqmd, has_bi)))


def _keep_lower(phases: dict[str, Phase], composition: str, phase: Phase) -> None:
    """Remember a phase unless a known one is as stable."""
    known = phases.get(composition)
    if known is None or phase.energy_per_atom < known.energy_per_atom:
        phases[composition] = phase


if __name__ == "__main__":
    main()
