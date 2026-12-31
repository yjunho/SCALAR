"""Evaluation of slab units.

The results are columns with one value per slab unit. Values that are not defined are
NaN.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from ase.symbols import Symbols

from scalar.data.slab_units import ADSORBATES
from scalar.evaluation.adsorption.placement import adsorption_slab
from scalar.evaluation.adsorption.relaxation import Search
from scalar.evaluation.energy.convex_hull import ConvexHull
from scalar.evaluation.energy.electrochemistry import REACTIONS, overpotential
from scalar.evaluation.energy.sevennet import energy_function
from scalar.evaluation.metrics.bulk_stability import bulk_energy_above_hull
from scalar.evaluation.metrics.novelty import (
    KnownBulks,
    conventional_bulk,
    is_novel,
    is_unique,
)
from scalar.evaluation.metrics.surface_stability import surface_stability
from scalar.evaluation.metrics.target_matching import meets_targets
from scalar.evaluation.surface.coordination import surface_atoms

MAX_BEAH = 0.1  # eV/atom
MAX_SEAH = 0.1  # J/m^2
TOLERANCES = (0.2, 0.5)  # eV


def evaluate_stability(
    slab_units: Sequence[Atoms],
    sevennet: str | Path,
    hull: ConvexHull,
    gpus: Sequence[int] = (),
    map_function: Callable[..., Iterable] = map,
) -> dict[str, np.ndarray]:
    """Evaluate the stability of slab units.

    Args:
        slab_units: The slab units.
        sevennet: File with the weights of SevenNet-Omni.
        hull: Convex hull of PBE energies without corrections.
        gpus: Indices of the GPUs to use. The CPU is used when there are none.
        map_function: Function that applies another one to many items, such as the `map`
            method of a process pool.

    Returns:
        The energies above hull "beah" in eV/atom and "seah" in J/m^2, the surface
        energies "gamma", "gamma_min" and "gamma_ref" in J/m^2, and "stable".
    """
    energies = energy_function(sevennet, "mpa", gpus)(slab_units)
    beah = bulk_energy_above_hull(slab_units, energies, hull)
    surfaces = surface_stability(
        slab_units, energy_function(sevennet, "oc20", gpus), map_function
    )
    results = {"beah": beah}
    for name in ("gamma", "gamma_min", "gamma_ref", "seah"):
        results[name] = np.array([getattr(surface, name) for surface in surfaces])
    results["stable"] = (beah < MAX_BEAH) & (results["seah"] < MAX_SEAH)
    return results


def evaluate_novelty(
    slab_units: Sequence[Atoms],
    known_bulks: KnownBulks,
    map_function: Callable[..., Iterable] = map,
) -> dict[str, np.ndarray]:
    """Evaluate the uniqueness and the novelty of slab units.

    Args:
        slab_units: The slab units.
        known_bulks: Bulk crystals that count as known.
        map_function: Function that applies another one to many items, such as the `map`
            method of a process pool.

    Returns:
        The columns "unique" and "novel".
    """
    bulks = list(map_function(conventional_bulk, slab_units))
    return {
        "unique": is_unique(slab_units),
        "novel": is_novel(bulks, known_bulks, map_function),
    }


def evaluate_surface_atoms(
    slab_units: Sequence[Atoms], map_function: Callable[..., Iterable] = map
) -> dict[str, np.ndarray]:
    """Evaluate the composition and the coordination of surfaces.

    Args:
        slab_units: The slab units.
        map_function: Function that applies another one to many items, such as the `map`
            method of a process pool.

    Returns:
        The chemical formulas of the surface atoms, "surface_composition", and their
        smallest generalized coordination numbers, "min_gcn".
    """
    compositions, minima = [], []
    for numbers, coordination in map_function(surface_atoms, slab_units):
        compositions.append(Symbols(numbers).get_chemical_formula())
        minima.append(coordination.min())
    return {"surface_composition": np.array(compositions), "min_gcn": np.array(minima)}


def adsorption_searches(
    slab_units: Sequence[Atoms],
    configurations: Mapping[str, tuple[int, int]],
    seed: int = 0,
) -> dict[tuple[int, str], Search]:
    """Prepare the searches for the most stable adsorption configurations.

    Args:
        slab_units: The slab units.
        configurations: Numbers of initial configurations at high-symmetry sites and at
            random positions for each adsorbate.
        seed: Random seed for the first slab unit. It increases by one from each slab
            unit to the next. Seeds in the `info` of a slab unit, with names such as
            "seed_OH", take precedence.

    Returns:
        The searches by the index of the slab unit and the adsorbate.
    """
    searches = {}
    for index, slab_unit in enumerate(slab_units):
        slab = adsorption_slab(slab_unit)
        for adsorbate, numbers in configurations.items():
            seed_of_search = slab_unit.info.get(f"seed_{adsorbate}", seed + index)
            searches[index, adsorbate] = Search(
                slab, adsorbate, *numbers, int(seed_of_search)
            )
    return searches


def evaluate_activity(gmae: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Compute the overpotentials that follow from adsorption energies.

    Args:
        gmae: Global-minimum adsorption energies in eV by adsorbate.

    Returns:
        The overpotentials in V of all reactions whose adsorbates are given, with names
        such as "overpotential_oer".
    """
    missing = np.full(len(next(iter(gmae.values()))), np.nan)
    columns = [gmae.get(adsorbate, missing) for adsorbate in ADSORBATES]
    energies = torch.from_numpy(np.stack(columns, axis=1))
    return {
        f"overpotential_{reaction}": overpotential(reaction, energies).numpy()
        for reaction, adsorbates in REACTIONS.items()
        if set(adsorbates) <= set(gmae)
    }


def summarize(results: Mapping[str, np.ndarray]) -> dict[str, float]:
    """Summarize the results of all slab units.

    Args:
        results: Columns from the other functions. Calculated and requested adsorption
            energies have names such as "gmae_O" and "target_O".

    Returns:
        Fractions of the slab units and median overpotentials in V.
    """
    stable, unique, novel = (results[name] for name in ("stable", "unique", "novel"))
    fractions = {
        "stable_bulk": results["beah"] < MAX_BEAH,
        "stable_surface": results["seah"] < MAX_SEAH,
        "stable": stable,
        "unique": unique,
        "novel": novel,
        "stable_unique_novel": stable & unique & novel,
    }
    requested = [
        adsorbate
        for adsorbate in ADSORBATES
        if f"target_{adsorbate}" in results and f"gmae_{adsorbate}" in results
    ]
    if requested:
        values = np.stack([results[f"gmae_{x}"] for x in requested], axis=1)
        targets = np.stack([results[f"target_{x}"] for x in requested], axis=1)
        for tolerance in TOLERANCES:
            met = meets_targets(values, targets, tolerance)
            fractions[f"targets_met_within_{tolerance}_eV"] = met
    summary = {name: float(np.mean(column)) for name, column in fractions.items()}
    for reaction in REACTIONS:
        column = results.get(f"overpotential_{reaction}")
        if column is not None:
            summary[f"median_overpotential_{reaction}"] = float(np.nanmedian(column))
    return summary
