"""Thermodynamic overpotentials from adsorption energies.

The computational hydrogen electrode is used at 0 V versus the reversible hydrogen
electrode. Adsorption energies refer to H2 and H2O.
"""

from __future__ import annotations

import torch
from torch import Tensor

# Corrections for zero-point energy and entropy at 298 K, for H, O, OH and OOH.
CORRECTIONS = (0.24, 0.07, 0.35, 0.44)  # eV
# Free energies of forming O2 and H2O2 from two water molecules.
O2_FREE_ENERGY = 4.92  # eV
H2O2_FREE_ENERGY = 3.52  # eV
# Adsorbates whose energies determine the overpotential of each reaction.
REACTIONS = {
    "her": ("H",),
    "orr2e": ("OOH",),
    "oer": ("O", "OH", "OOH"),
    "orr4e": ("O", "OH", "OOH"),
}


def free_energies(gmae: Tensor) -> Tensor:
    """Convert adsorption energies to adsorption free energies.

    Args:
        gmae: Global-minimum adsorption energies of H, O, OH and OOH in eV, shape
            (..., 4).

    Returns:
        Free energies in eV, shape (..., 4).
    """
    return gmae + gmae.new_tensor(CORRECTIONS)


def overpotential(reaction: str, gmae: Tensor) -> Tensor:
    """Compute the thermodynamic overpotential of a reaction.

    It is the free energy by which the most uphill proton-electron transfer exceeds the
    mean of all transfers of the reaction.

    Args:
        reaction: "her", "orr2e", "oer" or "orr4e".
        gmae: Global-minimum adsorption energies of H, O, OH and OOH in eV, shape
            (..., 4).

    Returns:
        Overpotentials in V, shape (...). NaN where a needed energy is NaN.

    Raises:
        ValueError: The reaction is unknown.
    """
    h, o, oh, ooh = free_energies(gmae).unbind(dim=-1)
    if reaction == "her":
        return h.abs()
    if reaction == "orr2e":
        return (ooh - (O2_FREE_ENERGY + H2O2_FREE_ENERGY) / 2).abs()
    # The four steps of the OER. Those of the 4e-ORR are their negatives.
    steps = torch.stack([oh, o - oh, ooh - o, O2_FREE_ENERGY - ooh], dim=-1)
    if reaction == "oer":
        return steps.max(dim=-1).values - O2_FREE_ENERGY / 4
    if reaction == "orr4e":
        return O2_FREE_ENERGY / 4 - steps.min(dim=-1).values
    raise ValueError(f"Unknown reaction {reaction!r}. Choose from {tuple(REACTIONS)}.")
