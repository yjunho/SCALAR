"""Slab units of a bulk crystal.

The crystal is first described by a cell whose vectors a and b span a lattice plane. The
smallest cell with this orientation is then cut at every gap between its atomic layers.
"""

from __future__ import annotations

import math
from itertools import combinations, product

import numpy as np
from ase import Atoms
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

from scalar.evaluation.surface.miller import Miller
from scalar.evaluation.surface.terminations import distinct_surfaces, gap_centers

TOLERANCE = 1e-4  # of fractional coordinates


def cut_bulk(bulk: Structure, miller: Miller) -> list[Atoms]:
    """Cut a bulk crystal along a lattice plane.

    Args:
        bulk: Conventional cell of the crystal.
        miller: Miller index of the plane with respect to this cell.

    Returns:
        One slab unit for each different termination.
    """
    reciprocal = bulk.lattice.reciprocal_lattice_crystallographic
    normal = reciprocal.get_cartesian_coords(miller)
    normal = normal / np.linalg.norm(normal)
    plane = _smallest_cell(_oriented_cell(bulk, miller, normal), normal)
    plane = _in_standard_frame(plane)
    plane = _with_origin(plane, _first_layer(plane))
    heights = gap_centers(plane.frac_coords[:, 2], plane.lattice.matrix[2, 2])
    cuts = [_with_origin(plane, height) for height in heights]
    return distinct_surfaces(
        [AseAtomsAdaptor.get_atoms(cut, msonable=False) for cut in cuts]
    )


def _oriented_cell(bulk: Structure, miller: Miller, normal: np.ndarray) -> Structure:
    """Build a cell with a and b in the lattice plane and c close to its normal."""
    vectors = [np.eye(3, dtype=int)[axis] for axis in range(3) if miller[axis] == 0]
    # The plane at this distance from the origin meets the axes at lattice points.
    distance = math.prod(index for index in miller if index != 0)
    for first, second in combinations(np.flatnonzero(miller), 2):
        vector = np.zeros(3, dtype=int)
        vector[first] = -distance // miller[first]
        vector[second] = distance // miller[second]
        vectors.append(vector)
    vectors = vectors[:2]

    choices = []
    for vector in product((-1, 1, 0), repeat=3):
        if abs(np.linalg.det([*vectors, vector])) > 1e-8:
            c = bulk.lattice.get_cartesian_coords(vector)
            length = np.linalg.norm(c)
            choices.append((abs(np.dot(c, normal) / length), -length, vector))
    vectors.append(max(choices, key=lambda choice: choice[:2])[2])

    matrix = np.array(vectors)
    matrix //= np.gcd.reduce(matrix, axis=1)[:, None]
    if np.linalg.det(matrix) < 0:
        matrix = -matrix
    return bulk.make_supercell(matrix, in_place=False)


def _smallest_cell(oriented: Structure, normal: np.ndarray) -> Structure:
    """Find the smallest cell of a crystal whose vectors a and b stay in the plane."""
    numbers, coords = np.array(oriented.atomic_numbers), oriented.frac_coords
    differences = []
    for number in dict.fromkeys(oriented.atomic_numbers):
        same = coords[numbers == number]
        first, second = np.triu_indices(len(same), 1)
        differences.append(same[second] - same[first])
    differences = np.concatenate(differences)
    differences -= np.round(differences)

    in_plane = differences[np.abs(differences[:, 2]) <= TOLERANCE] * [1, 1, 0]
    candidates, known = list(np.eye(3)[:2]), set()
    for vector, key in zip(in_plane, np.round(in_plane, 8).tolist(), strict=True):
        if tuple(key) not in known:
            known |= {tuple(key), tuple(-x for x in key)}
            candidates += [vector, -vector]
    a, b = _shortest_vectors(
        [
            vector @ oriented.lattice.matrix
            for vector in candidates
            if _coincide(coords + vector, coords, numbers).any(axis=1).all()
        ]
    )
    if np.dot(np.cross(a, b), normal) < 0:
        a = -a

    c = oriented.lattice.matrix[2]
    along_c = differences[(np.abs(differences[:, :2]) <= 1e-3).all(axis=1), 2]
    for height in np.unique(np.round(np.abs(along_c), 6)):
        if _coincide(coords + [0, 0, height], coords, numbers).any(axis=1).all():
            c = height * c
            break

    reduced = _wrapped([a, b, c], oriented.species, oriented.cart_coords)
    coords = reduced.frac_coords % 1.0
    first = _coincide(coords, coords, numbers, 10 * TOLERANCE).argmax(axis=1)
    kept = np.unique(first)
    if len(kept) == len(numbers):
        return oriented
    return Structure(reduced.lattice, numbers[kept].tolist(), coords[kept])


def _coincide(
    coords: np.ndarray,
    others: np.ndarray,
    numbers: np.ndarray,
    tolerance: float = TOLERANCE,
) -> np.ndarray:
    """Mark the pairs of atoms with the same element at the same place."""
    distances = coords[:, None] - others
    distances = np.abs(distances - np.round(distances)).max(axis=2)
    return (distances < tolerance) & (numbers[:, None] == numbers)


def _shortest_vectors(vectors: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Find the two shortest vectors that span a plane lattice."""
    vectors = sorted(vectors, key=np.linalg.norm)
    a = vectors[0]
    b = next(
        vector
        for vector in vectors
        if np.linalg.norm(np.cross(a, vector))
        > 1e-4 * np.linalg.norm(a) * np.linalg.norm(vector)
    )
    while True:
        if np.linalg.norm(a) > np.linalg.norm(b):
            a, b = b, a
        shorter = b - round(np.dot(a, b) / np.dot(a, a)) * a
        if np.linalg.norm(shorter) >= np.linalg.norm(b) - 1e-10:
            return a, b
        b = shorter


def _in_standard_frame(plane: Structure) -> Structure:
    """Rotate a crystal so that a points along x and b lies in the xy plane."""
    cell = plane.lattice.matrix
    rotation = _rotation_onto_x(cell[0])
    b = rotation @ cell[1]
    angle = -np.arctan2(b[2], b[1])
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.array([[1, 0, 0], [0, cosine, -sine], [0, sine, cosine]]) @ rotation
    cell = (rotation @ cell.T).T
    cell[np.abs(cell) < 1e-10] = 0.0
    plane = _wrapped(cell, plane.species, (rotation @ plane.cart_coords.T).T)
    if cell[2, 2] < 0:
        # The reversed vector describes the same crystal and points upward.
        cell[2] = -cell[2]
        plane = _wrapped(cell, plane.species, plane.cart_coords)
    return plane


def _rotation_onto_x(vector: np.ndarray) -> np.ndarray:
    """Build the rotation matrix that turns a vector onto the x axis."""
    direction = vector / np.linalg.norm(vector)
    axis = np.cross(direction, [1.0, 0.0, 0.0])
    sine, cosine = np.linalg.norm(axis), direction[0]
    if sine < 1e-10:
        return np.eye(3) if cosine > 0 else np.diag([-1.0, 1.0, -1.0])
    x, y, z = axis / sine
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + sine * cross + (1.0 - cosine) * (cross @ cross)


def _wrapped(
    cell: list | np.ndarray, species: list, positions: np.ndarray
) -> Structure:
    """Build a crystal from Cartesian positions and move all atoms into its cell."""
    return Structure(
        cell, species, positions, coords_are_cartesian=True, to_unit_cell=True
    )


def _first_layer(plane: Structure) -> float:
    """Choose the atomic layer that becomes the origin of c.

    The layer with the smallest sorted list of coordinates is the same for all
    descriptions of a crystal, so that its terminations keep their order.
    """
    a, b, heights = (np.round(plane.frac_coords.T % 1.0, 9) % 1.0).tolist()
    layers = {}
    for height in sorted(set(heights)):
        above = np.round((np.array(heights) - height) % 1.0, 9) % 1.0
        layers[height] = sorted(
            zip(plane.atomic_numbers, a, b, above.tolist(), strict=True)
        )
    return min(layers, key=layers.get)


def _with_origin(plane: Structure, height: float) -> Structure:
    """Move the origin of c to a height given as a fraction of c."""
    coords = plane.frac_coords - [0.0, 0.0, height]
    return Structure(plane.lattice, plane.species, coords - np.floor(coords))
