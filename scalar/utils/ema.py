"""Exponential moving average of the weights."""

from __future__ import annotations

from typing import Any

import torch
from lightning import Callback, LightningModule, Trainer
from torch import Tensor


class EMA(Callback):
    """Keep an exponential moving average of the trained weights.

    The average replaces the weights during validation and is stored in the checkpoints.

    Args:
        decay: Fraction of the previous average that each update keeps.
    """

    def __init__(self, decay: float) -> None:
        self.decay = decay
        self.average: dict[str, Tensor] = {}
        self._last_step = 0

    def state_dict(self) -> dict[str, Any]:
        """Return the average for a checkpoint."""
        return {"average": self.average}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Take the average from a checkpoint."""
        self.average = state_dict["average"]

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Start from the current weights, or from the average of a checkpoint."""
        self.average = {
            name: self.average.get(name, weight.detach()).to(weight.device, copy=True)
            for name, weight in pl_module.named_parameters()
            if weight.requires_grad
        }

    def on_train_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Remember how many steps have been taken."""
        self._last_step = trainer.global_step

    @torch.no_grad()
    def on_train_batch_end(
        self, trainer: Trainer, pl_module: LightningModule, *args: Any
    ) -> None:
        """Update the average after a step of the optimizer."""
        if trainer.global_step == self._last_step:
            return
        self._last_step = trainer.global_step
        for name, weight in pl_module.named_parameters():
            if name in self.average:
                self.average[name].mul_(self.decay).add_(weight, alpha=1 - self.decay)

    def on_validation_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Put the average in place of the weights."""
        self._swap(pl_module)

    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Restore the weights."""
        self._swap(pl_module)

    def _swap(self, module: LightningModule) -> None:
        for name, weight in module.named_parameters():
            if name in self.average:
                weight.data, self.average[name] = self.average[name], weight.data
