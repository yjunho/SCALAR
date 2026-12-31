"""Generation of slab units with a trained diffusion model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import chain
from numbers import Number
from typing import Any

import torch
from ase import Atoms
from ase.data import atomic_numbers
from torch import Tensor

from scalar.data.slab_units import ADSORBATES, MAX_ATOMIC_NUMBER
from scalar.models.diffusion.module import LatentDiffusion
from scalar.models.diffusion.noise import RandomNoise, SharedNoise

# Numbers of slab units with 0, 1, ..., 20 atoms in the training set.
# fmt: off
SIZES = [
    0, 0, 1321, 6171, 64455, 24097, 97399, 28871, 233322, 79536, 168316, 54729, 462664,
    13536, 100982, 50712, 367503, 1410, 288473, 3894, 314569,
]
# fmt: on

TARGETS = ("elements", "space_group", "beah", "seah", *ADSORBATES)
SPACE_GROUPS = set(range(1, 231))


def generate(
    model: LatentDiffusion,
    n_samples: int,
    targets: Mapping[str, Any] | None = None,
    guidance_scale: float = 2.0,
    seed: int = 0,
    num_atoms: int | Sequence[int] | None = None,
    noise_seeds: Sequence[int] | None = None,
    num_steps: int = 250,
    stochasticity: float = 1.0,
    batch_size: int = 1024,
) -> list[Atoms]:
    """Generate slab units.

    Args:
        model: The diffusion model.
        n_samples: Number of slab units.
        targets: Requested properties, with names from `TARGETS`. "elements" is a list
            of chemical symbols, "beah" is in eV/atom, "seah" in J/m^2 and the
            adsorption energies "H", "O", "OH" and "OOH" are in eV. Instead of one value
            for all slab units, a list can give one value for each.
        guidance_scale: Strength of the guidance toward the targets.
        seed: Seed of the random numbers. The results also depend on `batch_size`.
        num_atoms: Number of atoms, for all slab units or for each. By default it is
            drawn from its distribution in the training set.
        noise_seeds: Seed of the noise of each slab unit. Slab units with the same seed
            and number of atoms differ only through their targets.
        num_steps: Number of denoising steps.
        stochasticity: Amount of new noise per step, from 0 to 1.
        batch_size: Number of slab units that are generated at once.

    Returns:
        The slab units. `info` holds the position in the order of generation under
        "sample" and each target under "target_" and its name. Slab units whose cell
        cannot exist are left out.

    Raises:
        ValueError: A target does not exist.
    """
    requested = _per_sample(targets or {}, n_samples)
    tensors = _target_tensors(requested, n_samples)
    if isinstance(num_atoms, int):
        num_atoms = [num_atoms] * n_samples
    size_stream, noise_stream = _random_streams(seed, model.device)
    generated = []
    for start in range(0, n_samples, batch_size):
        rows = slice(start, min(start + batch_size, n_samples))
        if num_atoms is None:
            sizes = draw_num_atoms(rows.stop - start, size_stream)
        else:
            sizes = torch.tensor(num_atoms[rows])
        if noise_seeds is None:
            noise = RandomNoise(noise_stream)
        else:
            noise = SharedNoise(noise_seeds[rows])
        slab_units = model.sample(
            sizes,
            {name: values[rows] for name, values in tensors.items()},
            guidance_scale if tensors else None,
            num_steps,
            stochasticity,
            noise,
        )
        generated += slab_units.to_atoms()
    for sample, atoms in enumerate(generated):
        if atoms is not None:
            atoms.info["sample"] = sample
            for name, values in requested.items():
                if values[sample] is not None:
                    atoms.info[f"target_{name}"] = values[sample]
    return [atoms for atoms in generated if atoms is not None]


def draw_num_atoms(count: int, generator: torch.Generator) -> Tensor:
    """Draw numbers of atoms from their distribution in the training set.

    Args:
        count: How many numbers to draw.
        generator: Source of random numbers on the CPU.

    Returns:
        Numbers of atoms, shape (count,).
    """
    weights = torch.tensor(SIZES, dtype=torch.float)
    return weights.multinomial(count, replacement=True, generator=generator)


def _per_sample(targets: Mapping[str, Any], n_samples: int) -> dict[str, list]:
    """Repeat each target that is given once for all slab units."""
    requested = {}
    for name, value in targets.items():
        if name not in TARGETS:
            raise ValueError(f"{name!r} is not a target. Choose from {TARGETS}.")
        if name == "elements" and isinstance(value, str):
            value = [value]
        sample = value[0] if name == "elements" else value
        single = isinstance(sample, str | Number)
        requested[name] = [value] * n_samples if single else list(value)
        if len(requested[name]) != n_samples:
            raise ValueError(
                f"The target {name!r} has {len(requested[name])} values for "
                f"{n_samples} slab units."
            )
        given = [value for value in requested[name] if value is not None]
        if name == "elements" and not set(chain(*given)) <= set(atomic_numbers):
            raise ValueError("The elements have to be symbols such as Pt.")
        if name == "space_group" and not set(given) <= SPACE_GROUPS:
            raise ValueError("The numbers of the space groups go from 1 to 230.")
    return requested


def _target_tensors(targets: dict[str, list], n_samples: int) -> dict[str, Tensor]:
    """Arrange the targets as the diffusion model expects them, with NaN for gaps."""
    tensors = {}
    for name, values in targets.items():
        if name == "elements":
            sets = torch.zeros(n_samples, MAX_ATOMIC_NUMBER)
            for row, symbols in zip(sets, values, strict=True):
                if symbols is None:
                    row.fill_(torch.nan)
                else:
                    row[[atomic_numbers[symbol] - 1 for symbol in symbols]] = 1.0
            tensors[name] = sets
            continue
        column = torch.tensor([torch.nan if v is None else float(v) for v in values])
        if name in ADSORBATES:
            missing = torch.full((n_samples, len(ADSORBATES)), torch.nan)
            tensors.setdefault("gmae", missing)[:, ADSORBATES.index(name)] = column
        else:
            tensors[name] = column[:, None]
    return tensors


def _random_streams(
    seed: int, device: torch.device
) -> tuple[torch.Generator, torch.Generator]:
    """Seed the random numbers for the sizes and for the noise."""
    sizes = torch.Generator().manual_seed(seed)
    # The paper drew the initial weights of the networks from this stream before the
    # sizes. Skipping as many numbers keeps its seeds valid.
    numbers = torch.empty(2**20)
    remaining = 246_819_180
    while remaining > 0:
        numbers[:remaining].uniform_(generator=sizes)
        remaining -= len(numbers)
    if device.type == "cpu":
        return sizes, sizes
    return sizes, torch.Generator(device).manual_seed(seed)
