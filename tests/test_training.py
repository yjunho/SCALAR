"""Learning rates, the moving average of the weights and the trained model."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from lightning.pytorch.loggers import CSVLogger

from scalar.checkpoints import load_model
from scalar.data.datamodule import SlabUnitDataModule
from scalar.data.slab_units import SlabUnits
from scalar.models.vae.module import VAE
from scalar.training import train
from scalar.utils.ema import EMA
from scalar.utils.optimization import WarmupHoldDecay


def test_learning_rate_rises_holds_and_falls() -> None:
    optimizer = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1.0)
    schedule = WarmupHoldDecay(
        optimizer, warmup_steps=4, decay_start=6, total_steps=10, min_lr=0.2
    )
    rates = []
    for _ in range(11):
        rates.append(schedule.get_last_lr()[0])
        optimizer.step()
        schedule.step()
    assert rates[:6] == pytest.approx([0.25, 0.5, 0.75, 1.0, 1.0, 1.0])
    assert rates[7] == pytest.approx(0.6)
    assert rates[9:] == pytest.approx([0.2, 0.2])


def test_learning_rate_can_stay_constant() -> None:
    optimizer = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1.0)
    schedule = WarmupHoldDecay(
        optimizer, warmup_steps=0, decay_start=5, total_steps=5, min_lr=0.0
    )
    for _ in range(5):
        assert schedule.get_last_lr() == [1.0]
        optimizer.step()
        schedule.step()


@pytest.fixture
def vae() -> VAE:
    """Autoencoder with few weights."""
    names = ("elements", "lengths", "angles", "frac_coords", "kl")
    return VAE(
        latent_dim=4,
        width=16,
        num_heads=2,
        num_layers=1,
        loss_weights=dict.fromkeys(names, 1.0),
        optimizer={
            "lr": 1e-2,
            "betas": [0.9, 0.95],
            "weight_decay": 0.0,
            "warmup_steps": 0,
            "decay_fraction": 1.0,
            "min_lr": 0.0,
        },
    )


def interrupt(vae: VAE, epoch: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Let a training end with an error when an epoch starts."""

    def stop() -> None:
        if vae.current_epoch == epoch:
            raise RuntimeError("interrupted")

    monkeypatch.setattr(vae, "on_train_epoch_start", stop)


def test_average_follows_the_weights_slowly() -> None:
    model = torch.nn.Linear(1, 1, bias=False)
    trainer = SimpleNamespace(global_step=0)
    ema = EMA(decay=0.75)
    torch.nn.init.zeros_(model.weight)
    ema.on_fit_start(trainer, model)
    ema.on_train_start(trainer, model)
    for step, weight in ((1, 1.0), (1, 9.0), (2, 2.0)):
        # Nothing happens while gradients are accumulated and the step stays the same.
        trainer.global_step = step
        torch.nn.init.constant_(model.weight, weight)
        ema.on_train_batch_end(trainer, model)
    assert ema.average["weight"].item() == pytest.approx(0.75 * 0.25 + 0.25 * 2.0)
    ema.on_validation_start(trainer, model)
    assert model.weight.item() == pytest.approx(0.6875)
    ema.on_validation_end(trainer, model)
    assert model.weight.item() == 2.0


def test_trained_model_holds_the_average_of_the_last_epoch(
    vae: VAE, table_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = SlabUnitDataModule(str(table_path), batch_size=8)
    settings = {"accelerator": "cpu", "max_epochs": 3}
    arguments = (data, tmp_path, settings, CSVLogger(tmp_path), "last", 0.5)
    interrupt(vae, 1, monkeypatch)
    with pytest.raises(RuntimeError, match="interrupted"):
        train(vae, *arguments)
    assert torch.load(tmp_path / "checkpoints" / "last.ckpt")["epoch"] == 0
    monkeypatch.undo()
    train(vae, *arguments)
    checkpoint = torch.load(tmp_path / "checkpoints" / "last.ckpt")
    assert checkpoint["epoch"] == 2
    average = checkpoint["callbacks"]["EMA"]["average"]
    saved = load_model(tmp_path, "cpu").state_dict()
    assert all(torch.equal(saved[name], average[name]) for name in average)
    assert any(
        not torch.equal(saved[name], checkpoint["state_dict"][name]) for name in average
    )


def test_interruption_does_not_change_the_best_epoch(
    vae: VAE, table_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = SlabUnitDataModule(str(table_path), batch_size=8)
    settings = {"accelerator": "cpu", "max_epochs": 4}
    arguments = (data, tmp_path, settings, CSVLogger(tmp_path))

    def validation_step(batch: SlabUnits) -> None:
        losses = torch.tensor([5.0, 1.0, 3.0, 4.0])
        vae.log("val/loss", losses[vae.current_epoch], batch_size=len(batch))

    monkeypatch.setattr(vae, "validation_step", validation_step)
    with pytest.MonkeyPatch.context() as patch:
        interrupt(vae, 2, patch)
        with pytest.raises(RuntimeError, match="interrupted"):
            train(vae, *arguments)
    train(vae, *arguments)
    assert torch.load(tmp_path / "checkpoints" / "best.ckpt")["epoch"] == 1
    # The learning rates of more epochs would not follow the same schedule.
    settings["max_epochs"] = 5
    with pytest.raises(ValueError, match="total_steps was 12 and is now 15"):
        train(vae, *arguments)
