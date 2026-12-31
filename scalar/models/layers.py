"""Layers shared by the autoencoder and the diffusion model."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def atom_mask(num_atoms: Tensor) -> Tensor:
    """Mark the atoms in tensors that are padded to the largest slab unit.

    Args:
        num_atoms: Number of atoms in each slab unit, shape (units,).

    Returns:
        True for atoms and False for padding, shape (units, most atoms).
    """
    most = int(num_atoms.max())
    return torch.arange(most, device=num_atoms.device) < num_atoms[:, None]


def pad(values: Tensor, is_atom: Tensor) -> Tensor:
    """Arrange values of atoms by slab unit, with zeros as padding.

    Args:
        values: Values of all atoms, shape (atoms, width).
        is_atom: Mask from `atom_mask`, shape (units, most atoms).

    Returns:
        Padded values, shape (units, most atoms, width).
    """
    padded = values.new_zeros(*is_atom.shape, values.shape[-1])
    padded[is_atom] = values
    return padded


def order_embedding(order: Tensor, width: int, period: int = 2048) -> Tensor:
    """Embed the place of an atom in the atom order of its slab unit.

    Args:
        order: Places counted from zero, any shape.
        width: Width of the embedding.
        period: The sines and cosines have periods from 2 to about twice this number of
            places.

    Returns:
        Sines followed by cosines, shape (*order.shape, width).
    """
    exponent = 2 * torch.arange(width // 2, device=order.device) / width
    angle = order[..., None] * math.pi / period**exponent
    return torch.cat([angle.sin(), angle.cos()], dim=-1)


class FourierFeatures(nn.Module):
    """Cosines and sines of a number at geometrically spaced frequencies.

    Args:
        width: Number of features. Half of them are cosines.
    """

    def __init__(self, width: int) -> None:
        super().__init__()
        exponent = torch.arange(width // 2, dtype=torch.float32) / (width // 2)
        frequencies = torch.exp(-math.log(10000.0) * exponent)
        self.register_buffer("frequencies", frequencies, persistent=False)

    def forward(self, values: Tensor) -> Tensor:
        """Compute the features.

        Args:
            values: Numbers of any shape.

        Returns:
            Features, shape (*values.shape, width).
        """
        angles = values[..., None].float() * self.frequencies
        return torch.cat([angles.cos(), angles.sin()], dim=-1)


def transformer(width: int, num_heads: int, num_layers: int) -> nn.TransformerEncoder:
    """Build a pre-norm transformer.

    Args:
        width: Width of the tokens. The feed-forward layers are four times as wide.
        num_heads: Number of attention heads.
        num_layers: Number of layers.

    Returns:
        The transformer, followed by a layer normalization.
    """
    layer = nn.TransformerEncoderLayer(
        d_model=width,
        nhead=num_heads,
        dim_feedforward=4 * width,
        dropout=0.0,
        activation=nn.GELU(approximate="tanh"),
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(
        layer, num_layers, norm=nn.LayerNorm(width), enable_nested_tensor=False
    )
