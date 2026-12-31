"""Optimizer and learning rate schedule of all models."""

from __future__ import annotations

import math
from typing import Any

from lightning import LightningModule
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LRScheduler


class WarmupHoldDecay(LRScheduler):
    """Raise the learning rate linearly, hold it, then lower it along a cosine.

    Args:
        optimizer: Optimizer whose learning rate is the held value.
        warmup_steps: Steps until the full learning rate is reached.
        decay_start: Step after which the learning rate falls.
        total_steps: Step at which the learning rate reaches `min_lr`.
        min_lr: Final learning rate.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_steps: int,
        decay_start: int,
        total_steps: int,
        min_lr: float,
    ) -> None:
        if not 0 <= warmup_steps <= decay_start <= total_steps:
            raise ValueError(
                f"A run of {total_steps} steps is too short for {warmup_steps} warm-up "
                f"steps and a decay from step {decay_start}."
            )
        self.warmup_steps = warmup_steps
        self.decay_start = decay_start
        self.total_steps = total_steps
        self.min_lr = min_lr
        super().__init__(optimizer)

    def get_lr(self) -> list[float]:
        """Compute the learning rates of the current step.

        Returns:
            One learning rate per parameter group.
        """
        step = self.last_epoch + 1
        if step <= self.warmup_steps:
            return [lr * (step / self.warmup_steps) for lr in self.base_lrs]
        if step <= self.decay_start:
            return list(self.base_lrs)
        if step >= self.total_steps:
            return [self.min_lr for _ in self.base_lrs]
        progress = (step - self.decay_start) / (self.total_steps - self.decay_start)
        remaining = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [self.min_lr + (lr - self.min_lr) * remaining for lr in self.base_lrs]

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Continue the schedule of an interrupted training.

        Args:
            state_dict: State from the checkpoint.

        Raises:
            ValueError: The training was started with another schedule.
        """
        for name in (
            "base_lrs",
            "warmup_steps",
            "decay_start",
            "total_steps",
            "min_lr",
        ):
            old, new = state_dict[name], getattr(self, name)
            if old != new:
                raise ValueError(
                    "A training continues only with the epochs, the batches and the "
                    f"learning rates of its start: {name} was {old} and is now {new}."
                )
        super().load_state_dict(state_dict)


def adamw(
    module: LightningModule,
    lr: float,
    betas: tuple[float, float],
    weight_decay: float,
    warmup_steps: int,
    decay_fraction: float,
    min_lr: float,
) -> dict[str, Any]:
    """Build the optimizer of a model that is being trained.

    Args:
        module: Model attached to a trainer. Its trainable parameters are optimized.
        lr: Learning rate after the warm-up.
        betas: Decay rates of the two moment estimates of Adam.
        weight_decay: Decoupled weight decay.
        warmup_steps: Steps of linear warm-up.
        decay_fraction: Fraction of the training steps in which the learning rate falls.
            With 1.0 it falls from the end of the warm-up.
        min_lr: Learning rate at the end of the training.

    Returns:
        The optimizer and its schedule in the form that Lightning expects.
    """
    parameters = [p for p in module.parameters() if p.requires_grad]
    optimizer = AdamW(parameters, lr=lr, betas=tuple(betas), weight_decay=weight_decay)
    total_steps = int(module.trainer.estimated_stepping_batches)
    decay_start = max(warmup_steps, round(total_steps * (1.0 - decay_fraction)))
    schedule = WarmupHoldDecay(
        optimizer, warmup_steps, decay_start, total_steps, min_lr
    )
    return {
        "optimizer": optimizer,
        "lr_scheduler": {"scheduler": schedule, "interval": "step"},
    }
