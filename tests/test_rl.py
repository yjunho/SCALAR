"""Policy optimization and the terms of its reward."""

from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pymatgen.core import Lattice, Structure
from torch import Tensor

from scalar.data.slab_units import SlabUnits
from scalar.evaluation.adsorption.relaxation import Configuration, Search
from scalar.evaluation.energy.convex_hull import ConvexHull
from scalar.evaluation.energy.electrochemistry import CORRECTIONS
from scalar.evaluation.energy.sevennet import EnergyFunction
from scalar.evaluation.metrics.novelty import KnownBulks
from scalar.evaluation.surface.bulk_to_slab_unit import cut_bulk
from scalar.models.diffusion.module import LatentDiffusion
from scalar.models.diffusion.noise import RandomNoise
from scalar.models.rl.grpo import GRPO
from scalar.models.rl.rewards.creativity import Creativity, average_minimum_distances
from scalar.models.rl.rewards.diversity import Diversity
from scalar.models.rl.rewards.overpotential import Overpotential, RelaxedOverpotential
from scalar.models.rl.rewards.stability import BulkStability, SurfaceStability
from scalar.models.rl.rewards.total import Samples, TotalReward


def noise(seed: int) -> RandomNoise:
    """Start a new stream of noise."""
    return RandomNoise(torch.Generator().manual_seed(seed))


def surrogate(values: list[list[float]]) -> SimpleNamespace:
    """Stand in for a surrogate that predicts the given values."""
    return SimpleNamespace(predict=lambda slab_units: torch.tensor(values))


def samples(atoms: list, loop: int = 0) -> Samples:
    """Collect samples for terms that do not read the tensors."""
    return Samples(slab_units=None, atoms=atoms, loop=loop)


def test_update_starts_from_the_probabilities_of_the_rollout(
    diffusion: LatentDiffusion,
) -> None:
    grpo = GRPO(
        diffusion, deepcopy(diffusion), group_size=4, num_steps=5, num_minibatches=1
    )
    rollout = grpo.rollout(torch.tensor([3] * 4 + [5] * 4), noise(0))
    assert rollout.latents.shape == (6, 8, 5, 4)
    assert rollout.log_probs.shape == (4, 8)
    statistics = grpo.update(rollout, torch.randn(8))
    assert statistics["clip_fraction"] == 0.0
    assert statistics["kl_divergence"] == pytest.approx(0.0, abs=1e-9)
    # The next update sees that the policy has moved away from the anchor.
    assert grpo.update(rollout, torch.randn(8))["kl_divergence"] > 0.0


def test_equal_rewards_teach_nothing(diffusion: LatentDiffusion) -> None:
    grpo = GRPO(
        diffusion, deepcopy(diffusion), group_size=4, num_steps=5, num_minibatches=1
    )
    rollout = grpo.rollout(torch.tensor([3] * 4 + [5] * 4), noise(0))
    grpo.update(rollout, torch.tensor([0.5] * 4 + [0.7] * 4))
    gradients = [weight.grad.abs().max() for weight in diffusion.denoiser.parameters()]
    assert max(gradients) < 1e-3


def test_policy_learns_to_make_small_cells(diffusion: LatentDiffusion) -> None:
    anchor = deepcopy(diffusion)
    grpo = GRPO(
        diffusion,
        anchor,
        group_size=32,
        num_steps=10,
        learning_rate=1e-3,
        clip_range=0.1,
    )
    num_atoms = torch.tensor([3, 5]).repeat_interleave(32)

    def mean_length() -> float:
        return float(grpo.rollout(num_atoms, noise(99)).slab_units.lengths.mean())

    before = mean_length()
    for loop in range(10):
        rollout = grpo.rollout(num_atoms, noise(loop))
        grpo.update(rollout, -rollout.slab_units.lengths.mean(dim=1))
    assert mean_length() < before - 0.2


def test_impossible_slab_units_get_the_lowest_reward(slab_units: SlabUnits) -> None:
    slab_units.cell[3] = torch.nan

    def number_of_atoms(samples: Samples) -> tuple[Tensor, dict[str, float]]:
        return samples.slab_units.num_atoms.float(), {"seen": len(samples.atoms)}

    reward = TotalReward({"size": number_of_atoms}, {"size": 2.0})
    rewards, statistics = reward(slab_units, loop=0)
    expected = 2.0 * slab_units.num_atoms.float()
    expected[3] = expected[torch.arange(10) != 3].min()
    torch.testing.assert_close(rewards, expected)
    assert statistics["valid"] == pytest.approx(0.9)
    assert statistics["seen"] == 9


def test_stable_bulks_get_the_highest_value(hull: ConvexHull) -> None:
    crystals = [
        Structure(np.eye(3) * 3.0, symbols, [[0, 0, 0], [0.5, 0.5, 0.5]])
        for symbols in (["Co", "Pt"], ["Co", "Pt"], ["Co", "Pt"], ["Co", "Au"])
    ]
    atoms = [crystal.to_ase_atoms() for crystal in crystals]
    term = BulkStability(lambda structures: [-5.0, -4.0, -1.0, -5.0], hull)
    values, statistics = term(samples(atoms))
    # A bEAH of more than 1 eV/atom counts as much as a phase that is not in the hull.
    torch.testing.assert_close(
        values, torch.tensor([1.0, 0.5, 0.0, 0.0]), atol=1e-3, rtol=0
    )
    assert statistics["stable_bulk"] == 0.25


def test_surface_term_adds_termination_and_orientation(
    platinum: Structure, emt_energies: EnergyFunction
) -> None:
    layered = Structure(
        np.diag([2.65, 2.65, 7.5]),
        ["Pt", "Pt", "Cu", "Cu"],
        [[0, 0, 0], [0.5, 0.5, 0.25], [0, 0, 0.5], [0.5, 0.5, 0.75]],
    )
    cuts = cut_bulk(platinum, (1, 1, 1)) + cut_bulk(layered, (0, 0, 1))
    term = SurfaceStability(emt_energies, surrogate([[0.0]] * 5))
    gamma, gamma_min = term._surface_energies(cuts)
    np.testing.assert_allclose(gamma_min[1:], gamma[1:].min())
    low = float(gamma_min[1]) - 0.1
    predicted = [[float(gamma[0]) + 1.0], [low], [low], [low], [float("nan")]]
    term.surrogate = surrogate(predicted)
    values, statistics = term(samples(cuts))
    excess = (gamma - gamma_min).float() + torch.tensor([0.0, 0.1, 0.1, 0.1, 0.0])
    # An undefined sEAH counts like 1 J/m^2.
    excess[4] = 1.0
    torch.testing.assert_close(values, 1 - excess, atol=1e-3, rtol=0)
    assert statistics["stable_surface"] == pytest.approx(0.2)


def test_creativity_asks_for_unique_and_novel_bulks(
    platinum: Structure, alloy: Structure, known_bulks: Path
) -> None:
    known, new = cut_bulk(alloy, (1, 0, 0))[0], cut_bulk(platinum, (1, 1, 1))[0]
    stretched = new.copy()
    stretched.set_cell(1.01 * new.cell, scale_atoms=True)
    term = Creativity(KnownBulks(known_bulks))
    values, statistics = term(samples([known, new, known.repeat((2, 1, 1)), stretched]))
    assert values[0] == pytest.approx(0.0, abs=1e-5)
    assert values[1] == 1.0
    assert values[2] == 0.0
    # The crystal is novel but almost the same as the second one.
    assert 0.0 < values[3] < 0.2
    assert statistics == {"unique": 0.5, "novel": 0.5}


def test_average_minimum_distances_do_not_depend_on_the_cell() -> None:
    cubic = Structure(Lattice.cubic(3.0), ["Po"], [[0.0, 0.0, 0.0]])
    distances = average_minimum_distances(cubic)
    shells = 3.0 * np.sqrt([1] * 6 + [2] * 12 + [3] * 8 + [4] * 6)
    np.testing.assert_allclose(distances[:32], shells)
    other_cell = cubic.make_supercell([[1, 1, 0], [0, 1, 0], [0, 0, 2]], in_place=False)
    np.testing.assert_allclose(average_minimum_distances(other_cell), distances)


def test_diversity_punishes_similar_slab_units() -> None:
    vectors = torch.tensor([[2.0, 0.0], [2.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
    values, _ = Diversity(lambda slab_units: vectors)(samples([]))
    torch.testing.assert_close(
        values, torch.tensor([0.0, 0.0, 0.0, 1.0]), atol=1e-3, rtol=0
    )


def test_diversity_term_is_the_change_of_the_discrepancy() -> None:
    vectors, reference = torch.randn(6, 4), torch.randn(9, 4)

    def mean_similarity(first: Tensor, second: Tensor, same: bool) -> Tensor:
        similarity = (first @ second.T / 4 + 1) ** 3
        if same:
            return (similarity.sum() - similarity.trace()) / (
                len(first) ** 2 - len(first)
            )
        return similarity.mean()

    def discrepancy(loop: Tensor) -> Tensor:
        return (
            mean_similarity(loop, loop, same=True)
            + mean_similarity(reference, reference, same=True)
            - 2 * mean_similarity(loop, reference, same=False)
        )

    changes = torch.stack(
        [
            discrepancy(vectors[torch.arange(6) != unit]) - discrepancy(vectors)
            for unit in range(6)
        ]
    )
    expected = (changes - changes.min()) / (changes.max() - changes.min())
    values, _ = Diversity(lambda slab_units: vectors, reference)(samples([]))
    torch.testing.assert_close(values, expected, atol=1e-3, rtol=0)


def test_low_overpotentials_get_the_highest_value() -> None:
    free_energies = [
        [0.0, 2.46, 1.23, 3.69],
        [0.0, 1.60, 0.80, 4.00],
        [0.0, float("nan"), 1.23, 3.69],
    ]
    gmae = torch.tensor(free_energies) - torch.tensor(CORRECTIONS)
    values, statistics = Overpotential("oer", surrogate(gmae.tolist()))(samples([]))
    assert values.tolist() == pytest.approx([1.0, 1.0 - 1.17 / 3.0, 0.0], abs=1e-3)
    assert statistics["median_overpotential"] == pytest.approx(0.0, abs=1e-6)


def test_surfaces_that_form_water_are_not_selective() -> None:
    # All have the ideal energy of OOH, but the second one binds O more strongly.
    free_energies = [
        [0.0, 2.0, 1.0, 4.22],
        [0.0, 0.91, 1.0, 4.22],
        [0.0, -1.0, 1.0, 4.22],
    ]
    gmae = torch.tensor(free_energies) - torch.tensor(CORRECTIONS)
    values, _ = Overpotential("orr2e", surrogate(gmae.tolist()))(samples([]))
    assert values.tolist() == pytest.approx([1.0, 0.5, 0.0], abs=1e-3)


def test_relaxed_overpotentials_use_the_most_stable_configurations(
    platinum: Structure,
) -> None:
    cuts = cut_bulk(platinum, (1, 1, 1)) * 3
    # States and free energies of H for each configuration.
    results = [
        [("valid", -0.14), ("valid", 0.0), ("desorbed", -9.0)],
        [("valid", 0.0), ("valid", -1.0), ("dissociated", -9.0)],
        [("desorbed", 0.0), ("intercalated", 0.0), ("desorbed", 0.0)],
    ]
    restarts = []

    def run(searches: list[Search]) -> Iterator[tuple[int, list[Configuration]]]:
        for index, search in enumerate(searches):
            assert (search.adsorbate, search.num_high_symmetry) == ("H", 2)
            yield (
                index,
                [
                    Configuration(search.slab, energy - CORRECTIONS[0], state)
                    for state, energy in results[index]
                ],
            )

    pool = SimpleNamespace(run=run, restart=lambda: restarts.append(True))
    # The reaction does not need the energy of O.
    term = RelaxedOverpotential("her", pool, {"H": (2, 1), "O": (3, 0)})
    values, statistics = term(samples(cuts, loop=5))
    # Nothing is known about the last surface, which counts like 3 V.
    expected = [1.0, 1.0 - 0.86 / 2.86, 0.0]
    assert values.tolist() == pytest.approx(expected, abs=1e-3)
    assert statistics["median_overpotential"] == pytest.approx(0.14)
    term(samples(cuts, loop=6))
    assert restarts == [True]
