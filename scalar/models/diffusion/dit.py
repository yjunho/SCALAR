"""Diffusion transformer that predicts the noise in latent vectors.

Adapted from https://github.com/willisma/SiT.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from scalar.models.layers import FourierFeatures, order_embedding

TIME_FEATURES = 256


class DiT(nn.Module):
    """Transformer over the atoms of a slab unit, steered by time step and condition.

    Args:
        latent_dim: Length of a latent vector.
        width: Width of the tokens.
        num_heads: Number of attention heads.
        num_layers: Number of transformer blocks.
    """

    def __init__(
        self, latent_dim: int, width: int, num_heads: int, num_layers: int
    ) -> None:
        super().__init__()
        self.width = width
        self.latent_embedding = nn.Linear(latent_dim, width)
        self.time_features = FourierFeatures(TIME_FEATURES)
        self.time_embedding = nn.Sequential(
            nn.Linear(TIME_FEATURES, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.blocks = nn.ModuleList(Block(width, num_heads) for _ in range(num_layers))
        self.output = Output(width, latent_dim)
        self._initialize()

    def _initialize(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        for layer in (
            self.latent_embedding,
            self.time_embedding[0],
            self.time_embedding[2],
        ):
            nn.init.normal_(layer.weight, std=0.02)
        # Every block starts as the identity, and the first prediction is zero.
        for layer in (
            *(block.modulation[1] for block in self.blocks),
            self.output.modulation[1],
            self.output.linear,
        ):
            nn.init.zeros_(layer.weight)

    def forward(
        self, latents: Tensor, timesteps: Tensor, condition: Tensor, is_atom: Tensor
    ) -> Tensor:
        """Predict the noise in noisy latent vectors.

        Args:
            latents: Noisy latent vectors, shape (units, most atoms, latent_dim).
            timesteps: Time step of each slab unit, shape (units,).
            condition: Embedded targets, shape (units, width).
            is_atom: Mask from `scalar.models.layers.atom_mask`.

        Returns:
            Predicted noise in the shape of `latents`, with zeros as padding.
        """
        order = torch.arange(latents.shape[1], device=latents.device)
        tokens = self.latent_embedding(latents) + order_embedding(order, self.width)
        condition = self.time_embedding(self.time_features(timesteps)) + condition
        for block in self.blocks:
            tokens = block(tokens, condition, is_atom)
        return self.output(tokens, condition) * is_atom[..., None]


class Block(nn.Module):
    """Attention and feed-forward layers whose scales and shifts follow the condition.

    Args:
        width: Width of the tokens.
        num_heads: Number of attention heads.
    """

    def __init__(self, width: int, num_heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(width, eps=1e-6, elementwise_affine=False)
        self.attention = nn.MultiheadAttention(width, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(width, eps=1e-6, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * width, width),
        )
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))

    def forward(self, tokens: Tensor, condition: Tensor, is_atom: Tensor) -> Tensor:
        """Update the tokens.

        Args:
            tokens: Tokens, shape (units, most atoms, width).
            condition: Embedded time step and targets, shape (units, width).
            is_atom: Mask from `scalar.models.layers.atom_mask`.

        Returns:
            Updated tokens in the same shape.
        """
        modulation = self.modulation(condition)[:, None].chunk(6, dim=-1)
        shift1, scale1, gate1, shift2, scale2, gate2 = modulation
        update = self.norm1(tokens) * (1 + scale1) + shift1
        update, _ = self.attention(
            update, update, update, key_padding_mask=~is_atom, need_weights=False
        )
        tokens = tokens + gate1 * update
        update = self.mlp(self.norm2(tokens) * (1 + scale2) + shift2)
        return tokens + gate2 * update


class Output(nn.Module):
    """Last layer, which turns tokens into latent vectors.

    Args:
        width: Width of the tokens.
        latent_dim: Length of a latent vector.
    """

    def __init__(self, width: int, latent_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width, eps=1e-6, elementwise_affine=False)
        self.linear = nn.Linear(width, latent_dim)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))

    def forward(self, tokens: Tensor, condition: Tensor) -> Tensor:
        """Convert the tokens.

        Args:
            tokens: Tokens, shape (units, most atoms, width).
            condition: Embedded time step and targets, shape (units, width).

        Returns:
            Vectors of shape (units, most atoms, latent_dim).
        """
        shift, scale = self.modulation(condition)[:, None].chunk(2, dim=-1)
        return self.linear(self.norm(tokens) * (1 + scale) + shift)
