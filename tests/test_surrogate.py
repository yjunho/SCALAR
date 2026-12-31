"""Surrogate models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import sevenn
import torch
from sevenn.util import model_from_checkpoint, pretrained_name_to_path

from scalar.data.slab_units import SlabUnits
from scalar.models.surrogate.module import Surrogate
from scalar.models.surrogate.sevennet_features import SevenNetFeaturizer


@pytest.fixture
def surrogate() -> Surrogate:
    """Surrogate for the adsorption energies with few weights."""
    return Surrogate(
        "gmae",
        mean=[0.1, 1.2, 0.3, 3.4],
        std=[1.0] * 4,
        reactions=["oer", "orr2e"],
        num_features=6,
        width=16,
        num_heads=2,
        num_layers=1,
    ).eval()


@pytest.fixture
def batch(slab_units: SlabUnits) -> SlabUnits:
    """Slab units with random features."""
    slab_units.features = torch.randn(len(slab_units.atomic_numbers), 6)
    return slab_units


def test_predictions_do_not_depend_on_the_batch(
    surrogate: Surrogate, batch: SlabUnits
) -> None:
    wanted = torch.arange(len(batch)) == 4
    alone = surrogate.predict(batch.select(wanted))
    assert alone.shape == (1, 4)
    torch.testing.assert_close(
        surrogate.predict(batch)[wanted], alone, atol=1e-5, rtol=0
    )


def test_outputs_are_converted_to_energies(
    surrogate: Surrogate, batch: SlabUnits
) -> None:
    torch.nn.init.zeros_(surrogate.head.output_weight)
    predicted = surrogate.predict(batch)
    np.testing.assert_allclose(predicted[0], [0.1, 1.2, 0.3, 3.4], rtol=1e-6)


def test_missing_labels_are_skipped(surrogate: Surrogate, batch: SlabUnits) -> None:
    labels = torch.randn(len(batch), 4)
    batch.targets["gmae"] = labels.clone()
    with torch.no_grad():
        complete = surrogate.losses(batch)
    batch.targets["gmae"][3] = torch.nan
    with torch.no_grad():
        incomplete = surrogate.losses(batch)
    assert all(value.isfinite() for value in incomplete.values())
    errors = (surrogate.predict(batch) - labels).abs()
    known = torch.arange(len(batch)) != 3
    assert complete["mae_gmae_O"] == pytest.approx(errors[:, 1].mean().item())
    assert incomplete["mae_gmae_O"] == pytest.approx(errors[known, 1].mean().item())


def test_features_do_not_depend_on_the_kernels_of_the_file(
    tmp_path: Path, slab_units: SlabUnits
) -> None:
    # SevenNet contains this small potential.
    path = pretrained_name_to_path("7net-0")
    model, config = model_from_checkpoint(path)
    # SevenNet-Omni was saved with FlashTP. Such a file lacks the constants of the
    # standard kernels.
    weights = {
        name: value
        for name, value in model.state_dict().items()
        if "convolution.convolution" not in name
    }
    config |= {"use_flash_tp": True, "version": sevenn.__version__}
    torch.save({"config": config, "model_state_dict": weights}, tmp_path / "flash.pth")
    slab_units.atomic_numbers.fill_(78)
    features = SevenNetFeaturizer(path, "cpu")(slab_units)
    assert features.shape == (len(slab_units.atomic_numbers), 128)
    from_flash = SevenNetFeaturizer(tmp_path / "flash.pth", "cpu")(slab_units)
    torch.testing.assert_close(from_flash, features)
