"""Conditioning of the diffusion model on the properties of a surface."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor, nn

from scalar.data.slab_units import MAX_ATOMIC_NUMBER
from scalar.models.layers import FourierFeatures

NUM_SPACE_GROUPS = 230


class Conditioner(nn.Module):
    """Embed the targets of a slab unit.

    The targets are "elements", "space_group", "beah", "seah" and "gmae", which has one
    channel each for H, O, OH and OOH. Every channel has a learned embedding that stands
    for a missing target.

    Args:
        width: Width of the output.
        embedding_dim: Width of the embedding of one channel.
        statistics: Mean and standard deviation of each channel of the numeric targets
            over the training set.
        drop_channel: Probability that one channel is dropped in training.
        drop_all: Probability that all channels of a slab unit are dropped in training.
    """

    def __init__(
        self,
        width: int,
        embedding_dim: int,
        statistics: Mapping[str, Mapping[str, list[float]]],
        drop_channel: float,
        drop_all: float,
    ) -> None:
        super().__init__()
        self.drop_channel = drop_channel
        self.drop_all = drop_all
        self.embeddings = nn.ModuleDict(
            {
                "elements": ElementEmbedding(embedding_dim),
                "space_group": SpaceGroupEmbedding(embedding_dim),
            }
        )
        for name in ("beah", "seah", "gmae"):
            self.embeddings[name] = NumberEmbedding(embedding_dim, **statistics[name])
        num_channels = sum(len(layer.null) for layer in self.embeddings.values())
        self.projection = nn.Sequential(
            nn.Linear(num_channels * embedding_dim, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )

    def forward(
        self, targets: Mapping[str, Tensor], num_units: int, training: bool = False
    ) -> Tensor:
        """Embed the targets of a batch.

        Args:
            targets: Values of the targets, one tensor of shape (units, values) per
                name. Values that are NaN and names that are left out count as missing.
            num_units: Number of slab units.
            training: Drop channels at random.

        Returns:
            Embedded targets, shape (units, width).
        """
        device = self.projection[0].weight.device
        if training:
            keep = torch.rand(num_units, 1, device=device) >= self.drop_all
        channels = []
        for name, layer in self.embeddings.items():
            values = targets.get(name)
            if values is None:
                values = torch.full((num_units, layer.num_values), torch.nan)
            values = values.to(device)
            known = ~values[:, : len(layer.null)].isnan()
            if training:
                known &= torch.rand(known.shape, device=device) >= self.drop_channel
                known &= keep
            embedded = layer(values.nan_to_num())
            channels.append(torch.where(known[..., None], embedded, layer.null))
        return self.projection(torch.cat(channels, dim=1).flatten(1))

    def without_targets(self) -> Tensor:
        """Embed a slab unit for which every target is missing.

        Returns:
            Embedding of shape (width,).
        """
        nulls = [layer.null for layer in self.embeddings.values()]
        return self.projection(torch.cat(nulls).flatten())


class ElementEmbedding(nn.Module):
    """Embed the set of elements in a slab unit.

    Args:
        embedding_dim: Width of the embedding.
    """

    num_values = MAX_ATOMIC_NUMBER

    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.null = nn.Parameter(torch.zeros(1, embedding_dim))
        self.mlp = nn.Sequential(
            nn.Linear(MAX_ATOMIC_NUMBER, embedding_dim),
            nn.SiLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def forward(self, values: Tensor) -> Tensor:
        """Embed sets of elements.

        Args:
            values: Ones for the elements in the set, shape (units, MAX_ATOMIC_NUMBER).

        Returns:
            Embeddings, shape (units, 1, embedding_dim).
        """
        return self.mlp(values)[:, None]


class SpaceGroupEmbedding(nn.Module):
    """Embed the space group of the parent bulk.

    Args:
        embedding_dim: Width of the embedding.
    """

    num_values = 1

    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.null = nn.Parameter(torch.zeros(1, embedding_dim))
        self.table = nn.Embedding(NUM_SPACE_GROUPS + 1, embedding_dim, padding_idx=0)

    def forward(self, values: Tensor) -> Tensor:
        """Embed space groups.

        Args:
            values: Space group numbers, shape (units, 1).

        Returns:
            Embeddings, shape (units, 1, embedding_dim).
        """
        return self.table(values.long())


class NumberEmbedding(nn.Module):
    """Embed numbers after scaling them to zero mean and unit variance.

    Args:
        embedding_dim: Width of the embedding.
        mean: Mean of each channel.
        std: Standard deviation of each channel.
    """

    def __init__(self, embedding_dim: int, mean: list[float], std: list[float]) -> None:
        super().__init__()
        self.num_values = len(mean)
        self.null = nn.Parameter(torch.zeros(len(mean), embedding_dim))
        self.features = FourierFeatures(embedding_dim)
        self.register_buffer("mean", torch.tensor(mean), persistent=False)
        self.register_buffer("std", torch.tensor(std), persistent=False)

    def forward(self, values: Tensor) -> Tensor:
        """Embed numbers.

        Args:
            values: Numbers in the unit of the statistics, shape (units, channels).

        Returns:
            Embeddings, shape (units, channels, embedding_dim).
        """
        return self.features((values - self.mean) / self.std)
