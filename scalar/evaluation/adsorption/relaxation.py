"""Search for the most stable configuration of an adsorbate on a slab.

The adsorption energy of the most stable configuration is the global-minimum adsorption
energy (GMAE). Configurations count only if their relaxation converges and leaves the
adsorbate intact and on the surface.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.constraints import FixAtoms
from ase.data import covalent_radii
from ase.geometry import get_distances
from ase.optimize import BFGS

from scalar.evaluation.adsorption.adsorbates import MOLECULES, reference_energy
from scalar.evaluation.adsorption.placement import (
    ADSORBATE,
    SURFACE,
    initial_configurations,
)

MAX_FORCE = 0.03  # eV/angstrom
MAX_STEPS = 100
# Distance in units of the sum of covalent radii at which two atoms separate.
MAX_BOND_RATIO = 1.5
MAX_DEPTH = 0.8  # angstrom
# Number of first relaxations after which a search stops if all of them lost the
# adsorbate.
MAX_FAILURES = 10


@dataclass
class Configuration:
    """Relaxed configuration of an adsorbate on a slab.

    Attributes:
        atoms: The relaxed structure. The atoms of the adsorbate have the tag 2.
        energy: Adsorption energy in eV.
        state: "valid", or why the configuration does not count: "dissociated",
            "desorbed", "intercalated" or "not converged".
    """

    atoms: Atoms
    energy: float
    state: str


@dataclass(frozen=True)
class Search:
    """Search for the most stable configuration of an adsorbate on a slab.

    Attributes:
        slab: Slab whose atoms have the tag 1 at the surface and 0 below it.
        adsorbate: "H", "O", "OH" or "OOH".
        num_high_symmetry: Number of relaxations from top, bridge and hollow sites.
        num_random: Number of relaxations from random positions.
        seed: Random seed of the initial configurations.
    """

    slab: Atoms
    adsorbate: str
    num_high_symmetry: int
    num_random: int
    seed: int

    def run(self, calculator: Calculator) -> list[Configuration]:
        """Relax all initial configurations.

        Args:
            calculator: Calculator of energies and forces.

        Returns:
            The relaxed configurations. There are none if the symmetry of the slab
            cannot be determined.
        """
        slab = self.slab.copy()
        slab.calc = calculator
        # Only the slab without the adsorbate is periodic along z. The dispersion
        # interaction with its images raises all adsorption energies in the paper by
        # about 0.04 eV.
        slab_energy = slab.get_potential_energy()
        try:
            starts = initial_configurations(
                self.slab,
                MOLECULES[self.adsorbate],
                self.num_high_symmetry,
                self.num_random,
                np.random.RandomState(self.seed),
            )
        except ValueError:
            return []
        configurations: list[Configuration] = []
        for start in starts:
            atoms, energy, converged = _relax(start, calculator)
            energy = energy - slab_energy - reference_energy(self.adsorbate)
            state = _state(atoms) or ("valid" if converged else "not converged")
            configurations.append(Configuration(atoms, energy, state))
            if len(configurations) == MAX_FAILURES and not any(
                configuration.state in ("valid", "not converged")
                for configuration in configurations
            ):
                break
        return configurations


def most_stable(configurations: list[Configuration]) -> Configuration | None:
    """Select the valid configuration of lowest energy.

    Args:
        configurations: Relaxed configurations of the same adsorbate and slab.

    Returns:
        The configuration, or None if there is no valid one. Its energy is the GMAE.
    """
    valid = [
        configuration
        for configuration in configurations
        if configuration.state == "valid"
    ]
    return min(valid, key=lambda configuration: configuration.energy, default=None)


def _relax(start: Atoms, calculator: Calculator) -> tuple[Atoms, float, bool]:
    """Relax the adsorbate on the fixed slab."""
    atoms = start.copy()
    atoms.calc = calculator
    atoms.set_constraint(FixAtoms(mask=atoms.get_tags() != ADSORBATE))
    optimizer = BFGS(atoms, logfile=None)
    optimizer.run(fmax=MAX_FORCE, steps=MAX_STEPS)
    energy = atoms.get_potential_energy()
    atoms.calc = None
    atoms.set_constraint()
    # A relaxation that takes all steps counts as not converged.
    return atoms, energy, optimizer.nsteps < MAX_STEPS


def _state(atoms: Atoms) -> str | None:
    """Name the way in which an adsorbate is lost, None if it is intact."""
    tags = atoms.get_tags()
    molecule, slab = atoms[tags == ADSORBATE], atoms[tags != ADSORBATE]
    radii, slab_radii = covalent_radii[molecule.numbers], covalent_radii[slab.numbers]
    bonds = np.linalg.norm(np.diff(molecule.positions, axis=0), axis=1)
    if (bonds > MAX_BOND_RATIO * (radii[:-1] + radii[1:])).any():
        return "dissociated"
    _, distances = get_distances(
        molecule.positions, slab.positions, cell=atoms.cell, pbc=(True, True, False)
    )
    if (distances / (radii[:, None] + slab_radii) >= MAX_BOND_RATIO).all():
        return "desorbed"
    lowest = atoms.positions[tags == SURFACE, 2].min() - MAX_DEPTH
    return "intercalated" if molecule.positions[:, 2].min() < lowest else None
