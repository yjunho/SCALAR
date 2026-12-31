"""Agreement of calculated adsorption energies with the requested ones."""

from __future__ import annotations

import numpy as np


def meets_targets(
    values: np.ndarray, targets: np.ndarray, tolerance: float
) -> np.ndarray:
    """Find the surfaces that meet all of their targets.

    Args:
        values: Calculated adsorption energies in eV, shape (surfaces, adsorbates). NaN
            marks a missing value, which does not meet a target.
        targets: Requested adsorption energies in eV with the same shape. NaN marks an
            adsorbate without a target.
        tolerance: Largest accepted deviation in eV.

    Returns:
        One boolean per surface.
    """
    return (np.isnan(targets) | (np.abs(values - targets) <= tolerance)).all(axis=1)
