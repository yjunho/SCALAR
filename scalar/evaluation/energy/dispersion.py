"""Energies and forces from SevenNet-Omni with dispersion corrections.

The corrections follow the D3 method with Becke-Johnson damping and the parameters of
the RPBE functional, without three-body terms.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.mixing import SumCalculator
from sevenn.calculator import D3Calculator, SevenNetCalculator
from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator

from scalar.evaluation.energy.sevennet import use_flash


def sevennet_d3(
    checkpoint: str | Path, device: str = "cuda", compiled: bool = False
) -> Calculator:
    """Build the calculator for adsorbates on surfaces.

    Args:
        checkpoint: File with the weights of SevenNet-Omni.
        device: Device of the calculation.
        compiled: Whether to take the corrections from the CUDA library that comes with
            SevenNet, which is faster than torch-dftd but does not free all its memory.

    Returns:
        Calculator of energies and forces.
    """
    # SevenNet prints what it does.
    with redirect_stdout(StringIO()):
        sevennet = SevenNetCalculator(
            checkpoint, modal="oc20", device=device, enable_flash=use_flash(device)
        )
    if compiled:
        return SumCalculator([sevennet, CompiledD3()])
    d3 = TorchDFTD3Calculator(damping="bj", xc="rpbe", abc=False, device=device)
    return SumCalculator([sevennet, d3])


class CompiledD3(Calculator):
    """Dispersion corrections from the CUDA library that comes with SevenNet."""

    implemented_properties = ("energy", "forces")

    def __init__(self) -> None:
        super().__init__()
        self.d3: D3Calculator | None = None

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] = ("energy",),
        system_changes: Sequence[str] = all_changes,
    ) -> None:
        """Compute the energy and the forces of a structure.

        Args:
            atoms: The structure.
            properties: Names of the properties to compute.
            system_changes: Changes since the last calculation.
        """
        super().calculate(atoms, properties, system_changes)
        # The library serves a single structure whose atoms move.
        if self.d3 is None or set(system_changes) != {"positions"}:
            self.d3 = None
            self.d3 = D3Calculator(damping_type="damp_bj", functional_name="rpbe")
        self.d3.calculate(atoms, properties, system_changes)
        self.results = self.d3.results
