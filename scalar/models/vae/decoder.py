"""Decoder of the variational autoencoder."""

from __future__ import annotations

from typing import NamedTuple

from torch import Tensor, nn

from scalar.data.slab_units import MAX_ATOMIC_NUMBER
from scalar.models.layers import atom_mask, order_embedding, pad, transformer


class Reconstruction(NamedTuple):
    """Slab units as the decoder predicts them.

    Attributes:
        element_scores: Unnormalized log probabilities of the atomic numbers, shape
            (atoms, MAX_ATOMIC_NUMBER + 1).
        frac_coords: Fractional coordinates, shape (atoms, 3).
        scaled_lengths: Cell lengths in angstrom divided by the cube root of the number
            of atoms, shape (units, 3).
        angles: Cell angles in radians, shape (units, 3).
    """

    element_scores: Tensor
    frac_coords: Tensor
    scaled_lengths: Tensor
    angles: Tensor


class Decoder(nn.Module):
    """Predict elements, positions and cells from the tokens of the atoms.

    Args:
        width: Width of the tokens.
        num_heads: Number of attention heads.
        num_layers: Number of transformer layers.
    """

    def __init__(self, width: int, num_heads: int, num_layers: int) -> None:
        super().__init__()
        self.width = width
        self.transformer = transformer(width, num_heads, num_layers)
        self.element_head = nn.Linear(width, MAX_ATOMIC_NUMBER + 1)
        self.position_head = nn.Linear(width, 3, bias=False)
        self.cell_head = nn.Linear(width, 6, bias=False)

    def forward(self, tokens: Tensor, num_atoms: Tensor) -> Reconstruction:
        """Predict the slab units.

        Args:
            tokens: One token per atom, shape (atoms, width).
            num_atoms: Number of atoms in each slab unit, shape (units,).

        Returns:
            The predicted slab units.
        """
        is_atom = atom_mask(num_atoms)
        unit, order = is_atom.nonzero(as_tuple=True)
        tokens = tokens + order_embedding(order, self.width)
        tokens = self.transformer(pad(tokens, is_atom), src_key_padding_mask=~is_atom)[
            is_atom
        ]
        total = tokens.new_zeros(len(num_atoms), self.width).index_add_(0, unit, tokens)
        scaled_lengths, angles = self.cell_head(total / num_atoms[:, None]).split(
            3, dim=-1
        )
        return Reconstruction(
            self.element_head(tokens),
            self.position_head(tokens),
            scaled_lengths,
            angles,
        )
