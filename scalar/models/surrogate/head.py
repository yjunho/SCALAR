"""Trainable part of the surrogate models."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from scalar.data.slab_units import SlabUnits
from scalar.models.layers import atom_mask, pad


class Head(nn.Module):
    """Transformer over the atoms, followed by attention pooling with learned queries.

    Args:
        num_outputs: Number of predicted values per slab unit.
        num_features: Number of SevenNet features per atom.
        width: Width of the tokens.
        num_heads: Number of attention heads.
        num_layers: Number of transformer layers.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        num_outputs: int,
        num_features: int,
        width: int,
        num_heads: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input = nn.Linear(num_features + 1, width)
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=num_heads,
            dim_feedforward=4 * width,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers, enable_nested_tensor=False
        )
        self.queries = nn.Parameter(torch.randn(num_outputs, width) * 0.02)
        self.pooling = nn.MultiheadAttention(
            width, num_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(width + 1)
        self.hidden = nn.Sequential(
            nn.Linear(width + 1, width), nn.SiLU(), nn.Dropout(dropout)
        )
        self.output_weight = nn.Parameter(torch.randn(num_outputs, width) * width**-0.5)
        self.output_bias = nn.Parameter(torch.zeros(num_outputs))

    def forward(self, slab_units: SlabUnits) -> Tensor:
        """Predict the outputs from the features and heights of the atoms.

        Args:
            slab_units: Slab units with SevenNet features.

        Returns:
            Outputs, shape (units, num_outputs).
        """
        is_atom = atom_mask(slab_units.num_atoms)
        heights = slab_units.frac_coords[:, 2:]
        atoms = pad(torch.cat([slab_units.features, heights], dim=1), is_atom)
        atoms = self.transformer(self.input(atoms), src_key_padding_mask=~is_atom)
        queries = self.queries.expand(len(slab_units), -1, -1)
        pooled, _ = self.pooling(
            queries, atoms, atoms, key_padding_mask=~is_atom, need_weights=False
        )
        log_num_atoms = slab_units.num_atoms.to(pooled.dtype).log()
        log_num_atoms = log_num_atoms[:, None, None].expand(-1, len(self.queries), 1)
        hidden = self.hidden(self.norm(torch.cat([pooled, log_num_atoms], dim=2)))
        return torch.einsum("bcd,cd->bc", hidden, self.output_weight) + self.output_bias
