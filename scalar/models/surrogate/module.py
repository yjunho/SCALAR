"""Surrogate models for the energies that are too slow to compute in every RL loop."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from lightning import LightningModule
from torch import Tensor

from scalar.data.dataset import LABEL_COLUMNS
from scalar.data.slab_units import SlabUnits
from scalar.evaluation.energy.electrochemistry import overpotential
from scalar.models.surrogate.head import Head
from scalar.utils.optimization import adamw


class Surrogate(LightningModule):
    """Predict one kind of energy from the SevenNet features of a slab unit.

    Args:
        target: "gamma_ref" for the Wulff reference energy or "gmae" for the
            global-minimum adsorption energies.
        mean: Mean of each channel of the target in the training set.
        std: Divisor of each channel of the target. It is the standard deviation in the
            training set, or 1.0 to weight the channels by their absolute errors.
        reactions: Reactions whose overpotentials enter the loss. They are calculated
            from the predicted adsorption energies and also predicted directly.
        num_features: Number of SevenNet features per atom.
        width: Width of the transformer.
        num_heads: Number of attention heads.
        num_layers: Number of transformer layers.
        dropout: Dropout probability.
        optimizer: Arguments of `scalar.utils.optimization.adamw`.
    """

    def __init__(
        self,
        target: str,
        mean: Sequence[float],
        std: Sequence[float],
        reactions: Sequence[str] = (),
        num_features: int = 128,
        width: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        optimizer: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore="optimizer")
        self.optimizer_settings = optimizer
        self.target = target
        self.reactions = list(reactions)
        num_outputs = len(mean) + len(self.reactions)
        self.head = Head(
            num_outputs, num_features, width, num_heads, num_layers, dropout
        )
        self.register_buffer("mean", torch.tensor(mean), persistent=False)
        self.register_buffer("scale", torch.tensor(std) + 1e-5, persistent=False)

    @torch.no_grad()
    def predict(self, slab_units: SlabUnits) -> Tensor:
        """Predict the energies.

        Args:
            slab_units: Slab units with SevenNet features.

        Returns:
            Wulff reference energies in J/m^2, shape (units, 1), or adsorption energies
            of H, O, OH and OOH in eV, shape (units, 4).
        """
        self.eval()
        return self._energies(self.head(slab_units)[:, : len(self.mean)])

    def losses(self, slab_units: SlabUnits) -> dict[str, Tensor]:
        """Compare the predictions with the labels, skipping missing labels.

        Args:
            slab_units: Slab units with SevenNet features and labels.

        Returns:
            The training loss under "loss", and the mean absolute errors in J/m^2, eV
            or V.
        """
        labels = slab_units.targets[self.target]
        outputs = self.head(slab_units)
        scaled, direct = outputs.split([len(self.mean), len(self.reactions)], dim=1)
        results = {"loss": _huber_loss(scaled, (labels - self.mean) / self.scale)}
        errors = (self._energies(scaled) - labels).abs().nanmean(dim=0)
        for name, error in zip(LABEL_COLUMNS[self.target], errors, strict=True):
            results[f"mae_{name}"] = error
        terms = []
        for index, reaction in enumerate(self.reactions):
            true = overpotential(reaction, labels)
            if true.isnan().all():
                continue
            calculated = overpotential(reaction, self._energies(scaled))
            both = _huber_loss(calculated, true) + _huber_loss(direct[:, index], true)
            terms.append(both / 2)
            error = (calculated - true).abs().nanmean()
            results[f"mae_overpotential_{reaction}"] = error
        if terms:
            results["loss"] = results["loss"] + torch.stack(terms).mean()
        return results

    def training_step(self, slab_units: SlabUnits, batch_idx: int) -> Tensor:
        """Compute the loss of a training batch."""
        return self._logged_loss("train", slab_units)

    def validation_step(self, slab_units: SlabUnits, batch_idx: int) -> None:
        """Log the loss and the errors of a validation batch."""
        self._logged_loss("val", slab_units)

    def _energies(self, scaled: Tensor) -> Tensor:
        return scaled * self.scale + self.mean

    def _logged_loss(self, split: str, slab_units: SlabUnits) -> Tensor:
        results = self.losses(slab_units)
        named = {f"{split}/{name}": value for name, value in results.items()}
        self.log_dict(named, batch_size=len(slab_units), sync_dist=split == "val")
        return results["loss"]

    def configure_optimizers(self) -> dict[str, Any]:
        """Build the optimizer and its learning rate schedule."""
        return adamw(self, **self.optimizer_settings)


def _huber_loss(predicted: Tensor, true: Tensor) -> Tensor:
    """Average the Huber loss with a threshold of 1 over the known true values."""
    known = ~true.isnan()
    return F.huber_loss(predicted[known], true[known])
