"""Command that evaluates slab units."""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import Any

import ase.io
import hydra
import numpy as np
import pyarrow as pa
import yaml
from ase import Atoms
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from pyarrow.csv import ConvertOptions, read_csv, write_csv
from tqdm import tqdm

from scalar.data.slab_units import ADSORBATES
from scalar.evaluation.adsorption.pool import SearchPool
from scalar.evaluation.adsorption.relaxation import Search, most_stable
from scalar.evaluation.energy.convex_hull import ConvexHull
from scalar.evaluation.energy.dispersion import sevennet_d3
from scalar.evaluation.energy.sevennet import weights_file
from scalar.evaluation.metrics.novelty import KnownBulks
from scalar.evaluation.pipeline import (
    adsorption_searches,
    evaluate_activity,
    evaluate_novelty,
    evaluate_stability,
    evaluate_surface_atoms,
    summarize,
)
from scalar.evaluation.surface.slab_unit_to_slab import thickest_gap
from scalar.utils.download import download_data
from scalar.utils.parallel import gpu_indices, process_pool

# The gaps between the layers of crystals are thinner.
MAX_GAP = 8.0  # angstrom


@hydra.main(version_base=None, config_path="../config", config_name="evaluate")
def main(cfg: DictConfig) -> None:
    """Evaluate slab units and write the results to `results.csv`.

    Results that are already in the output folder are kept, so the same command
    continues an evaluation that was interrupted.
    """
    settings = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    adsorbates = settings["adsorbates"]
    if isinstance(adsorbates, str):
        adsorbates = [adsorbates]
    if not set(adsorbates) <= set(ADSORBATES):
        raise ValueError(f"The adsorbates have to be among {', '.join(ADSORBATES)}.")
    if Path(cfg.input).suffix.lower() == ".cif":
        raise ValueError(
            "ASE moves the atoms of a CIF file into the cell, which can split the top "
            "layer of a slab unit. Use another format, such as extxyz."
        )
    gpus = gpu_indices(settings["gpus"])
    sevennet = weights_file(cfg.sevennet)
    output = Path(HydraConfig.get().runtime.output_dir)
    _check_settings(output, settings)
    slab_units = ase.io.read(cfg.input, ":")
    with_gap = sum(thickest_gap(slab_unit) > MAX_GAP for slab_unit in slab_units)
    if with_gap:
        print(
            f"Warning: slab units must not contain vacuum, but {with_gap} of "
            f"{len(slab_units)} have a gap of more than {MAX_GAP} angstrom between "
            "their layers."
        )
    results = _load(output / "results.csv", slab_units)
    if "stable" not in results:
        phases = cfg.phases or download_data("phases_lemat.parquet")
        known_bulks = KnownBulks(
            cfg.known_bulks or download_data("bulks.parquet"), only="in_dataset"
        )
        with process_pool(cfg.workers) as pool:
            hull = ConvexHull(phases, pool.map)
            results |= evaluate_stability(slab_units, sevennet, hull, gpus, pool.map)
            results |= evaluate_novelty(slab_units, known_bulks, pool.map)
            results |= evaluate_surface_atoms(slab_units, pool.map)
        _save(results, output / "results.csv")
    if adsorbates:
        configurations = {x: settings["configurations"][x] for x in adsorbates}
        searches = adsorption_searches(slab_units, configurations, cfg.seed)
        calculator = partial(sevennet_d3, sevennet, "cuda" if gpus else "cpu")
        pool = SearchPool(calculator, gpus, cfg.workers_per_gpu)
        energies = _run_searches(searches, pool, output)
        pool.close()
        gmae = {
            adsorbate: np.array(
                [energies[index, adsorbate] for index in range(len(slab_units))]
            )
            for adsorbate in adsorbates
        }
        results |= {f"gmae_{adsorbate}": column for adsorbate, column in gmae.items()}
        results |= evaluate_activity(gmae)
        _save(results, output / "results.csv")
    summary = summarize(results)
    (output / "summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    print(f"Evaluated {len(slab_units)} slab units.")
    for name, value in summary.items():
        print(f"{name}: {value:.3f}")


def _check_settings(output: Path, settings: Mapping[str, Any]) -> None:
    """Make sure that an evaluation continues as it began."""
    names = ("configurations", "seed", "sevennet", "phases", "known_bulks")
    current = {name: settings[name] for name in names}
    current["input"] = sha256(Path(settings["input"]).read_bytes()).hexdigest()
    path = output / "settings.yaml"
    if (output / "results.csv").exists() and yaml.safe_load(
        path.read_text()
    ) != current:
        raise ValueError(
            f"{output} holds results for another input or other settings. Choose "
            "another output folder."
        )
    path.write_text(yaml.safe_dump(current))


def _load(path: Path, slab_units: Sequence[Atoms]) -> dict[str, np.ndarray]:
    """Read earlier results, or start with what is known about the slab units."""
    if path.exists():
        table = read_csv(path, convert_options=ConvertOptions(null_values=[]))
        return {name: table[name].to_numpy() for name in table.column_names}
    formulas = [slab_unit.get_chemical_formula() for slab_unit in slab_units]
    results = {"formula": np.array(formulas)}
    for adsorbate in ADSORBATES:
        name = f"target_{adsorbate}"
        if any(name in slab_unit.info for slab_unit in slab_units):
            targets = [slab_unit.info.get(name, np.nan) for slab_unit in slab_units]
            results[name] = np.array(targets, dtype=float)
    return results


def _save(results: Mapping[str, np.ndarray], path: Path) -> None:
    """Write all results at once, so that an interruption leaves the old file."""
    unfinished = path.with_suffix(".tmp")
    write_csv(pa.table(results), unfinished)
    unfinished.replace(path)


def _run_searches(
    searches: Mapping[tuple[int, str], Search], pool: SearchPool, output: Path
) -> dict[tuple[int, str], float]:
    """Run the searches that are not yet in `adsorption.csv` and add them to it.

    The most stable configurations are added to `adsorbed.extxyz`.
    """
    path, structures = output / "adsorption.csv", output / "adsorbed.extxyz"
    names = ("slab_unit", "adsorbate", "gmae", "num_configurations", "num_valid")
    energies = {}
    if path.exists():
        with path.open(newline="") as file:
            for row in csv.DictReader(file):
                energies[int(row["slab_unit"]), row["adsorbate"]] = float(row["gmae"])
    else:
        path.write_text(",".join(names) + "\n")
    if structures.exists() and structures.stat().st_size > 0:
        relaxed = ase.io.read(structures, ":")
        known = [
            atoms
            for atoms in relaxed
            if (atoms.info["slab_unit"], atoms.info["adsorbate"]) in energies
        ]
        # An interruption can leave a structure without its row.
        if len(known) < len(relaxed):
            ase.io.write(structures, known)
    waiting = [key for key in searches if key not in energies]
    ended = pool.run([searches[key] for key in waiting])
    for position, configurations in tqdm(ended, total=len(waiting)):
        key = waiting[position]
        best = most_stable(configurations)
        energies[key] = np.nan if best is None else best.energy
        if best is not None:
            best.atoms.info = dict(zip(names, (*key, best.energy), strict=False))
            ase.io.write(structures, best.atoms, append=True)
        num_valid = sum(c.state == "valid" for c in configurations)
        row = (*key, energies[key], len(configurations), num_valid)
        with path.open("a", newline="") as file:
            csv.writer(file, lineterminator="\n").writerow(row)
    return energies


if __name__ == "__main__":
    main()
