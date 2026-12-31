"""Generation of stable catalyst surfaces from target reaction energetics."""

import warnings

# Every process would repeat these messages of other packages, and none of them concerns
# the results. SevenNet still uses TorchScript.
warnings.filterwarnings("ignore", "`torch.jit")
# Pymatgen still tests whether an uncertain number is zero.
warnings.filterwarnings("ignore", "AffineScalarFunc")
# Torch-dftd reads the vectors of the cell one by one.
warnings.filterwarnings("ignore", "Creating a tensor from a list of numpy")
# The README recommends an accelerator for SevenNet.
warnings.filterwarnings("ignore", "No tensor product accelerator")
# The autoencoder stays in evaluation mode while the diffusion model is trained.
warnings.filterwarnings("ignore", "Found .* in eval mode")
