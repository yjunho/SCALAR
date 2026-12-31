"""Initial configurations of an adsorbate on a slab.

Some configurations start at top, bridge and hollow sites and the others at random
positions of the surface. In both cases, the adsorbate is moved along the surface normal
until it touches the slab. Adapted from https://github.com/facebookresearch/fairchem.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from itertools import chain, product

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from ase.geometry import wrap_positions
from dscribe.descriptors import SOAP
from pymatgen.analysis.adsorption import AdsorbateSiteFinder
from pymatgen.io.ase import AseAtomsAdaptor
from scipy.optimize import fsolve
from scipy.spatial import Delaunay

from scalar.evaluation.surface.slab_unit_to_slab import build_slab

# Tags of the atoms, as in the data of the Open Catalyst project.
SURFACE, ADSORBATE = 1, 2
SURFACE_NORMAL = np.array([0.0, 0.0, 1.0])

MIN_WIDTH = 8.0  # angstrom
SURFACE_DEPTH = 2.5  # angstrom
GAP = 0.1  # angstrom
MAX_TILT = np.pi / 9  # radian
MIN_DIFFERENCE = 1e-3
MAX_ROUNDS = 4


def adsorption_slab(slab_unit: Atoms) -> Atoms:
    """Build a slab on which an adsorbate does not interact with its periodic images.

    Args:
        slab_unit: Slab unit whose vectors a and b span the surface.

    Returns:
        Slab whose atoms have the tag 1 at the surface and 0 below it.
    """
    slab = build_slab(slab_unit, MIN_WIDTH)
    heights = slab.positions[:, 2]
    slab.set_tags(heights >= heights.max() - SURFACE_DEPTH)
    return slab


def initial_configurations(
    slab: Atoms,
    molecule: Atoms,
    num_high_symmetry: int,
    num_random: int,
    rng: np.random.RandomState,
) -> list[Atoms]:
    """Place an adsorbate at several sites of a slab.

    Random positions replace high-symmetry sites that are missing or repeat the
    surroundings of the adsorbate. Repetitions are accepted if there are still too few
    configurations after several rounds.

    Args:
        slab: Slab with tags.
        molecule: Geometry of the adsorbate. Its first atom binds to the surface.
        num_high_symmetry: Number of configurations at top, bridge and hollow sites.
        num_random: Number of configurations at random positions.
        rng: Random number generator.

    Returns:
        The configurations, in rare cases fewer than requested. Those at high-symmetry
        sites come first. The atoms of the adsorbate come last and have the tag 2.

    Raises:
        ValueError: The symmetry of the slab cannot be determined.
    """
    descriptor = SOAP(
        species=sorted({*slab.symbols, *molecule.symbols}),
        r_cut=4.0,
        n_max=6,
        l_max=3,
        periodic=True,
    )
    sites = high_symmetry_sites(slab)
    rng.shuffle(sites)
    candidates = [place(slab, molecule, site, rng) for site in sites]
    chosen = _distinct(candidates, descriptor, [])
    if len(chosen) > num_high_symmetry:
        order = rng.permutation(len(chosen))
        chosen = [chosen[index] for index in order[:num_high_symmetry]]
    for _ in range(MAX_ROUNDS):
        missing = num_high_symmetry + num_random - len(chosen)
        if missing == 0:
            break
        sites = random_sites(slab, 3 * missing, rng)
        candidates = [place(slab, molecule, site, rng) for site in sites]
        distinct = _distinct(candidates, descriptor, [other for _, other in chosen])
        order = rng.permutation(len(distinct))
        chosen += [distinct[index] for index in order[:missing]]
    configurations = [configuration for configuration, _ in chosen]
    missing = num_high_symmetry + num_random - len(chosen)
    if missing > 0:
        sites = random_sites(slab, missing, rng)
        configurations += [place(slab, molecule, site, rng) for site in sites]
    return configurations


def high_symmetry_sites(slab: Atoms) -> list[np.ndarray]:
    """Find the top, bridge and hollow sites of a slab that differ by symmetry.

    Args:
        slab: Slab with tags.

    Returns:
        Positions in angstrom.

    Raises:
        ValueError: The symmetry of the slab cannot be determined.
    """
    structure = AseAtomsAdaptor.get_structure(slab)
    layers = np.where(slab.get_tags() == SURFACE, "surface", "subsurface")
    structure.add_site_property("surface_properties", layers.tolist())
    return AdsorbateSiteFinder(structure).find_adsorption_sites(distance=0)["all"]


def random_sites(slab: Atoms, num_sites: int, rng: np.random.RandomState) -> np.ndarray:
    """Draw random positions on a surface.

    The surface atoms are connected to triangles, on which the positions are drawn.

    Args:
        slab: Slab with tags.
        num_sites: Largest number of positions.
        rng: Random number generator.

    Returns:
        Positions in angstrom, shape (sites, 3).
    """
    surface = slab.positions[slab.get_tags() == SURFACE]
    # The copies in the neighboring cells close the surface at the border of the cell.
    shifts = sorted(product((-1, 0, 1), repeat=2), key=lambda shift: shift != (0, 0))
    a, b = slab.cell[0], slab.cell[1]
    points = np.concatenate([surface + a * i + b * j for i, j in shifts])
    triangles = Delaunay(points[:, :2]).simplices
    triangles = triangles[(triangles < len(surface)).any(axis=1)]
    # Half of the positions lie outside of the cell and are removed below.
    sites_per_triangle = math.ceil(2 * num_sites / len(triangles))
    draws = rng.uniform(size=(len(triangles), 2, sites_per_triangle, 1))
    u, v = np.sqrt(draws[:, 0]), draws[:, 1]
    first, second, third = points[triangles][:, :, None].swapaxes(0, 1)
    sites = (1 - u) * first + u * (1 - v) * second + u * v * third
    sites = sites.reshape(-1, 3)
    wrapped = wrap_positions(sites, slab.cell, pbc=(True, True, False))
    sites = sites[np.isclose(sites, wrapped).all(axis=1)]
    rng.shuffle(sites)
    return sites[:num_sites]


def place(
    slab: Atoms, molecule: Atoms, site: np.ndarray, rng: np.random.RandomState
) -> Atoms:
    """Place an adsorbate at a site in a random orientation.

    Args:
        slab: Slab with tags.
        molecule: Geometry of the adsorbate. Its first atom binds to the surface.
        site: Position in angstrom, shape (3,).
        rng: Random number generator.

    Returns:
        Slab with the adsorbate, whose atoms have the tag 2.
    """
    molecule = molecule.copy()
    molecule.set_tags(ADSORBATE)
    if len(molecule) > 1:
        _rotate(molecule, rng)
    molecule.translate(site - molecule.positions[0])
    molecule.translate((0.0, 0.0, _height(slab, molecule, site)))
    configuration = slab + molecule
    configuration.pbc = (True, True, False)
    return configuration


def _rotate(molecule: Atoms, rng: np.random.RandomState) -> None:
    """Turn a molecule about the surface normal and tilt it slightly."""
    molecule.rotate(rng.uniform(0, 360), "z", center=molecule.positions[0])
    cosine = rng.uniform(np.cos(MAX_TILT), 1.0)
    azimuth = rng.uniform(0, 2 * np.pi)
    sine = np.sqrt(1 - cosine * cosine)
    direction = (sine * np.cos(azimuth), sine * np.sin(azimuth), cosine)
    molecule.rotate((0, 0, 1), direction, center=molecule.positions[0])


def _height(slab: Atoms, molecule: Atoms, site: np.ndarray) -> float:
    """Find how far to move a molecule from a site so that it touches the slab."""
    # The slab is shifted so that no contact crosses the border of the cell. If it is
    # thicker than the vacuum, its lowest atoms then appear above the site, and the
    # molecule can start far from the surface. The energies in the paper include this.
    center = np.full(3, 0.5) @ slab.cell.array
    slab_positions = wrap_positions(
        slab.positions + (center - site), slab.cell, pbc=slab.pbc
    )
    offsets = molecule.positions - site
    contacts = covalent_radii[molecule.numbers][:, None] + covalent_radii[slab.numbers]
    lateral = (center + offsets)[:, None, :2] - slab_positions[:, :2]
    in_reach = np.linalg.norm(lateral, axis=-1) <= contacts + GAP

    def excess(height: np.ndarray) -> float:
        """Compute the squared distance of two atoms minus that of their contact."""
        distance = neighbor - (center + height * SURFACE_NORMAL + offset)
        return (distance**2).sum() - (contact + GAP) ** 2

    heights = []
    for atom, slab_atom in np.argwhere(in_reach):
        offset, neighbor = offsets[atom], slab_positions[slab_atom]
        contact = contacts[atom, slab_atom]
        # The energies in the paper start from the heights that this solver finds.
        solution, *_ = fsolve(excess, contact * 3, full_output=True)
        heights.append(solution[0])
    return max(heights, default=0.0)


def _distinct(
    candidates: Sequence[Atoms], descriptor: SOAP, known: Sequence[np.ndarray]
) -> list[tuple[Atoms, np.ndarray]]:
    """Keep the candidates whose adsorbate has surroundings that are not yet known."""
    distinct = []
    for candidate in candidates:
        surroundings = _surroundings(candidate, descriptor)
        others = chain(known, (other for _, other in distinct))
        if _is_new(surroundings, others):
            distinct.append((candidate, surroundings))
    return distinct


def _is_new(surroundings: np.ndarray, others: Iterable[np.ndarray]) -> bool:
    return all(1 - surroundings @ other > MIN_DIFFERENCE for other in others)


def _surroundings(configuration: Atoms, descriptor: SOAP) -> np.ndarray:
    """Describe the surroundings of the adsorbate atom that is closest to the slab."""
    tags = configuration.get_tags()
    adsorbate = np.flatnonzero(tags == ADSORBATE)
    surface = configuration.positions[tags == SURFACE]
    vectors = configuration.positions[adsorbate][:, None] - surface
    closest = adsorbate[(vectors**2).sum(axis=-1).min(axis=1).argmin()]
    vector = descriptor.create(configuration, centers=[int(closest)])[0]
    return vector / np.linalg.norm(vector)
