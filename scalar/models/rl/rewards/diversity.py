"""Reward terms for diverse slab units.

The squared maximum mean discrepancy (MMD^2) between two sets of vectors is the mean
similarity within each of the sets minus twice the mean similarity between them. A slab
unit is rewarded by how much it lowers the MMD^2 between the loop and a reference set.
Adapted from https://github.com/hspark1212/chemeleon2.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor

from scalar.data.slab_units import SlabUnits
from scalar.models.rl.rewards.total import Samples, scale
from scalar.models.vae.module import VAE

CHUNK_SIZE = 4096


class Diversity:
    """Reward for slab units that lower the MMD^2 to a reference set.

    Args:
        embed: Function from slab units to one vector per slab unit.
        reference: Vectors of the reference set, shape (references, features). Without
            it, only the similarity among the slab units of the loop counts.
    """

    def __init__(
        self, embed: Callable[[SlabUnits], Tensor], reference: Tensor | None = None
    ) -> None:
        self.embed = embed
        self.reference = reference
        if reference is not None:
            self.reference_similarity = _mean_similarity(reference)

    def __call__(self, samples: Samples) -> tuple[Tensor, dict[str, float]]:
        """Compute the term.

        Args:
            samples: The generated slab units.

        Returns:
            Values from 0 to 1, shape (units,), and no numbers for the training curves.
        """
        vectors = self.embed(samples.slab_units)
        count = len(vectors)
        similarity = _similarity(vectors, vectors)
        to_loop = similarity.sum(dim=1) - similarity.diagonal()
        if self.reference is None:
            return scale(-2 * to_loop / ((count - 1) * (count - 2))), {}
        within_loop = similarity.sum() - similarity.trace()
        to_reference = _similarity(vectors, self.reference)
        between = to_reference.sum()
        to_reference = to_reference.sum(dim=1)
        size = len(self.reference)
        mmd = (
            within_loop / (count * (count - 1))
            + self.reference_similarity
            - 2 * between / (count * size)
        )
        mmd_without = (
            (within_loop - 2 * to_loop) / ((count - 1) * (count - 2))
            + self.reference_similarity
            - 2 * (between - to_reference) / ((count - 1) * size)
        )
        return scale(mmd_without - mmd), {}


@torch.no_grad()
def composition_vectors(vae: VAE, slab_units: SlabUnits) -> Tensor:
    """Describe the compositions of slab units.

    Args:
        vae: The trained autoencoder.
        slab_units: The slab units.

    Returns:
        Embeddings of the elements in the encoder, averaged over the atoms, shape
        (units, width).
    """
    embedded = vae.encoder.element_embedding(slab_units.atomic_numbers)
    return _average(embedded, slab_units.num_atoms)


@torch.no_grad()
def structure_vectors(vae: VAE, slab_units: SlabUnits) -> Tensor:
    """Describe the structures of slab units.

    Args:
        vae: The trained autoencoder.
        slab_units: The slab units.

    Returns:
        Latent vectors averaged over the atoms, shape (units, latent_dim).
    """
    return _average(vae.encode(slab_units).mean, slab_units.num_atoms)


def _average(values: Tensor, num_atoms: Tensor) -> Tensor:
    unit = torch.repeat_interleave(num_atoms, output_size=len(values))
    sums = values.new_zeros(len(num_atoms), values.shape[1]).index_add_(0, unit, values)
    return sums / num_atoms[:, None]


def _similarity(first: Tensor, second: Tensor) -> Tensor:
    return (first @ second.T / first.shape[1] + 1) ** 3


def _mean_similarity(vectors: Tensor) -> Tensor:
    """Average the similarity of all pairs of different vectors."""
    total = sum(_similarity(part, vectors).sum() for part in vectors.split(CHUNK_SIZE))
    same = ((vectors * vectors).sum(dim=1) / vectors.shape[1] + 1) ** 3
    return (total - same.sum()) / (len(vectors) * (len(vectors) - 1))
