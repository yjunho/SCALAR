"""Adsorbates of the hydrogen and oxygen reactions.

The geometries come from the adsorbate database of the Open Catalyst project,
https://github.com/facebookresearch/fairchem.
"""

from __future__ import annotations

from ase import Atoms

# The first atom binds to the surface, and each atom is bonded to the next one.
MOLECULES = {
    "H": Atoms("H", [(0.5, 0.5, 0.5)]),
    "O": Atoms("O", [(0.5, 0.5, 0.5)]),
    "OH": Atoms("OH", [(0.0, 0.0, 0.1), (0.92, 0.0, 0.42)]),
    "OOH": Atoms(
        "OOH",
        [
            (2.8278246248000007, 3.307612217242756, 26.146978956),
            (2.8268328928000015, 3.278312647635309, 27.624996868),
            (2.8299497648000007, 2.2863479895017584, 27.770185268),
        ],
    ),
}
# Reference energies in eV from RPBE-D3(BJ) calculations of H2 and H2O.
ELEMENT_ENERGIES = {"H": -3.50103, "O": -7.21679}


def reference_energy(adsorbate: str) -> float:
    """Sum the reference energies of the atoms of an adsorbate.

    Args:
        adsorbate: "H", "O", "OH" or "OOH".

    Returns:
        The energy in eV.
    """
    return sum(ELEMENT_ENERGIES[symbol] for symbol in MOLECULES[adsorbate].symbols)
