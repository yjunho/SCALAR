"""Diffusion model and generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import Tensor

from scalar.checkpoints import load_model, save_model
from scalar.data.slab_units import SlabUnits
from scalar.generation import SIZES, generate
from scalar.models.diffusion.gaussian_diffusion import DDIM, alpha_bars
from scalar.models.diffusion.module import LatentDiffusion
from scalar.models.diffusion.noise import RandomNoise, SharedNoise


@pytest.mark.parametrize("stochasticity", [0.0, 1.0])
def test_sampler_finds_the_clean_vectors(stochasticity: float) -> None:
    clean = torch.randn(3, 5, 4)
    alpha_bar = alpha_bars().float()

    def predict_noise(latents: Tensor, timesteps: Tensor) -> Tensor:
        signal = alpha_bar[timesteps][:, None, None]
        return (latents - signal.sqrt() * clean) / (1 - signal).sqrt()

    sampler = DDIM(50, stochasticity, "cpu")
    latents = torch.randn_like(clean)
    for step in reversed(range(50)):
        latents = sampler.mean(predict_noise, latents, step)
        latents = latents + sampler.std[step] * torch.randn_like(latents)
    torch.testing.assert_close(latents, clean, atol=1e-3, rtol=0)


def test_number_of_steps_needs_an_integer_stride() -> None:
    with pytest.raises(ValueError, match="closest choice is 77"):
        DDIM(75, 1.0, "cpu")


def test_padding_does_not_influence_a_slab_unit(diffusion: LatentDiffusion) -> None:
    small = diffusion.sample(torch.tensor([3]), num_steps=10, noise=SharedNoise([7]))
    padded = diffusion.sample(
        torch.tensor([3, 6]), num_steps=10, noise=SharedNoise([7, 8])
    )
    torch.testing.assert_close(padded.lengths[:1], small.lengths, atol=1e-3, rtol=0)
    assert torch.equal(padded.atomic_numbers[:3], small.atomic_numbers)


def test_guidance_scale_of_one_samples_with_the_plain_condition(
    diffusion: LatentDiffusion,
) -> None:
    sizes = torch.tensor([4, 2])
    targets = {"beah": torch.tensor([[0.5], [1.5]])}
    results = [
        diffusion.sample(sizes, targets, scale, 10, noise=SharedNoise([1, 2]))
        for scale in (None, 1.0, 3.0)
    ]
    torch.testing.assert_close(
        results[1].lengths, results[0].lengths, atol=1e-3, rtol=0
    )
    assert not torch.allclose(results[2].lengths, results[0].lengths, atol=1e-3, rtol=0)


def test_without_stochasticity_only_the_start_is_random(
    diffusion: LatentDiffusion,
) -> None:
    class OtherSteps(SharedNoise):
        """Shared noise with the same start but other noise in the steps."""

        def step(
            self, latents: Tensor, is_atom: Tensor, step: int, guided: bool
        ) -> Tensor:
            """Draw the noise of another step."""
            return super().step(latents, is_atom, step + 1000, guided)

    def lengths(noise: SharedNoise, stochasticity: float) -> Tensor:
        sizes = torch.tensor([4, 2])
        settings = {"num_steps": 10, "stochasticity": stochasticity, "noise": noise}
        return diffusion.sample(sizes, **settings).lengths

    for stochasticity, same in ((0.0, True), (1.0, False)):
        first = lengths(SharedNoise([1, 2]), stochasticity)
        second = lengths(OtherSteps([1, 2]), stochasticity)
        assert torch.equal(first, second) == same


def test_missing_targets_equal_no_targets(diffusion: LatentDiffusion) -> None:
    missing = {"gmae": torch.full((2, 4), torch.nan)}
    torch.testing.assert_close(
        diffusion.conditioner(missing, 2),
        diffusion.conditioner.without_targets().expand(2, -1),
    )


def test_generation_is_reproducible(diffusion: LatentDiffusion) -> None:
    first, again, other = (
        generate(diffusion, 6, {"O": 1.2}, seed=seed, num_steps=10)
        for seed in (3, 3, 4)
    )
    assert first == again
    assert first != other
    assert all(atoms.info["target_O"] == 1.2 for atoms in first)
    assert all(SIZES[len(atoms)] > 0 for atoms in first)


def test_shared_noise_leaves_only_the_effect_of_the_target(
    diffusion: LatentDiffusion,
) -> None:
    settings = {"num_atoms": 4, "noise_seeds": [5, 5, 5], "num_steps": 10}
    same = generate(diffusion, 3, {"O": [1.0, 1.0, 3.0]}, **settings)
    np.testing.assert_allclose(same[0].cell, same[1].cell, atol=1e-4)
    assert not np.allclose(same[0].cell, same[2].cell, atol=1e-4)


def test_one_element_can_be_requested_without_a_list(
    diffusion: LatentDiffusion,
) -> None:
    single, listed = (
        generate(diffusion, 4, {"elements": elements}, num_steps=5)
        for elements in ("Pt", ["Pt"])
    )
    assert single == listed
    assert all(atoms.info["target_elements"] == ["Pt"] for atoms in single)


@pytest.mark.parametrize(
    "target", [{"elements": ["Pt", "Xx"]}, {"space_group": 0}, {"space_group": 231}]
)
def test_impossible_target_is_refused(
    diffusion: LatentDiffusion, target: dict[str, object]
) -> None:
    with pytest.raises(ValueError, match="have to be|go from"):
        generate(diffusion, 2, target, num_steps=5)


def test_folder_without_a_model_is_refused(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no trained model"):
        load_model(tmp_path / "unfinished")


def test_unknown_target_is_refused(diffusion: LatentDiffusion) -> None:
    with pytest.raises(ValueError, match="is not a target"):
        generate(diffusion, 2, {"N": 0.0})


def test_saved_model_generates_the_same(
    diffusion: LatentDiffusion, tmp_path: Path
) -> None:
    save_model(diffusion, tmp_path)
    loaded = load_model(tmp_path, "cpu")
    results = [
        model.sample(
            torch.tensor([3, 5]),
            num_steps=10,
            noise=RandomNoise(torch.Generator().manual_seed(1)),
        )
        for model in (diffusion, loaded)
    ]
    assert torch.equal(results[0].frac_coords, results[1].frac_coords)
    assert torch.equal(results[0].lengths, results[1].lengths)


def test_autoencoder_can_be_saved_without_the_diffusion_model(
    diffusion: LatentDiffusion, slab_units: SlabUnits, tmp_path: Path
) -> None:
    save_model(diffusion.vae, tmp_path / "vae")
    vae = load_model(tmp_path / "vae", "cpu")
    with torch.no_grad():
        means = [model.encode(slab_units).mean for model in (vae, diffusion.vae)]
    assert torch.equal(*means)
