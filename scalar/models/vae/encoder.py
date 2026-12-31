"""Encoder of the variational autoencoder.

The atoms of a slab unit attend to each other in a transformer, which gives one normal
distribution of latent vectors per atom.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from scalar.data.slab_units import MAX_ATOMIC_NUMBER, SlabUnits
from scalar.models.layers import atom_mask, order_embedding, pad, transformer


class Posterior:
    """Normal distributions of the latent vectors, one per atom.

    Args:
        parameters: Means followed by log variances, shape (atoms, 2 * latent_dim).
    """

    def __init__(self, parameters: Tensor) -> None:
        self.mean, log_variance = parameters.chunk(2, dim=-1)
        self.log_variance = log_variance.clamp(-30.0, 20.0)

    def sample(self) -> Tensor:
        """Draw one latent vector per atom.

        Returns:
            Latent vectors, shape (atoms, latent_dim).
        """
        std = torch.exp(0.5 * self.log_variance)
        return self.mean + std * torch.randn_like(std)

    def kl_divergence(self) -> Tensor:
        """Compare the distributions with the standard normal distribution.

        Returns:
            Kullback-Leibler divergence of each atom, shape (atoms,).
        """
        terms = self.mean.pow(2) + self.log_variance.exp() - 1.0 - self.log_variance
        return 0.5 * terms.sum(dim=1)


class Encoder(nn.Module):
    """Turn every atom of a slab unit into a token that knows its surroundings.

    Args:
        width: Width of the tokens.
        num_heads: Number of attention heads.
        num_layers: Number of transformer layers.
    """

    def __init__(self, width: int, num_heads: int, num_layers: int) -> None:
        super().__init__()
        self.width = width
        self.element_embedding = nn.Embedding(MAX_ATOMIC_NUMBER + 1, width)
        self.cell_embedding = _two_layers(9, width)
        self.position_embedding = _two_layers(3, width)
        self.transformer = transformer(width, num_heads, num_layers)

    def forward(self, slab_units: SlabUnits) -> Tensor:
        """Compute the tokens.

        Args:
            slab_units: Elements, positions and cells to encode.

        Returns:
            One token per atom, shape (atoms, width).
        """
        is_atom = atom_mask(slab_units.num_atoms)
        unit, order = is_atom.nonzero(as_tuple=True)
        tokens = (
            self.element_embedding(slab_units.atomic_numbers)
            + self.cell_embedding(slab_units.cell.flatten(1))[unit]
            + self.position_embedding(slab_units.frac_coords)
            + order_embedding(order, self.width)
        )
        return self.transformer(pad(tokens, is_atom), src_key_padding_mask=~is_atom)[
            is_atom
        ]


def _two_layers(inputs: int, width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inputs, width, bias=False), nn.SiLU(), nn.Linear(width, width)
    )
