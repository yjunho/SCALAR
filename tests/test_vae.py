"""Autoencoder."""

from __future__ import annotations

import torch

from scalar.data.dataset import SlabUnitTable
from scalar.data.slab_units import SlabUnits
from scalar.models.vae.decoder import Reconstruction
from scalar.models.vae.module import VAE, coordinate_difference, reconstruction_rmsd


def test_slab_units_do_not_influence_each_other(vae: VAE, table: SlabUnitTable) -> None:
    alone = table.batch(torch.tensor([3]))
    together = table.batch(torch.tensor([3, 0, 1]))
    latents = vae.encode(alone).mean
    count = len(latents)
    torch.testing.assert_close(
        vae.encode(together).mean[:count], latents, atol=1e-5, rtol=0
    )
    decoded = vae.decode(latents, alone.num_atoms)
    padded = vae.decode(vae.encode(together).mean, together.num_atoms)
    torch.testing.assert_close(
        padded.frac_coords[:count], decoded.frac_coords, atol=1e-5, rtol=0
    )
    torch.testing.assert_close(
        padded.scaled_lengths[:1], decoded.scaled_lengths, atol=1e-5, rtol=0
    )


def test_perfect_reconstruction_has_no_loss(vae: VAE, slab_units: SlabUnits) -> None:
    scores = torch.full((len(slab_units.atomic_numbers), 100), -50.0)
    scores[torch.arange(len(scores)), slab_units.atomic_numbers] = 50.0
    # A shift by a lattice vector in the plane does not change a surface.
    perfect = Reconstruction(
        element_scores=scores,
        scaled_lengths=slab_units.scaled_lengths,
        angles=torch.deg2rad(slab_units.angles),
        frac_coords=slab_units.frac_coords + torch.tensor([1.0, -1.0, 0.0]),
    )
    losses = vae.losses(slab_units, perfect, vae.encode(slab_units))
    for name in ("elements", "lengths", "angles", "frac_coords"):
        assert losses[name] < 1e-6
    assert reconstruction_rmsd(slab_units, perfect) < 1e-3


def test_only_the_plane_of_the_surface_is_periodic() -> None:
    difference = coordinate_difference(
        torch.tensor([[0.9, 0.1, 0.9]]), torch.tensor([[0.1, 0.9, 0.1]])
    )
    torch.testing.assert_close(difference, torch.tensor([[-0.2, 0.2, 0.8]]))
