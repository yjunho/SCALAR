<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.png">
    <img src="assets/logo-light.png" alt="SCALAR" width="480">
  </picture>
</p>

<p align="center"><b>Direct generation of stable catalyst surfaces from target reaction energetics</b></p>

<p align="center">
  <a href="https://huggingface.co/yjunho/SCALAR"><img src="https://img.shields.io/badge/Models-FFD21E?logo=huggingface&logoColor=000" alt="Models"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue" alt="License: MIT"></a>
</p>

This is the official code repository for SCALAR, a generative model for catalyst surfaces. SCALAR (Stable Catalyst generation via Adsorption energy-conditioned LAtent diffusion and Reinforcement learning) combines a conditional latent diffusion model with reinforcement learning (RL) to generate stable surfaces with target adsorption energies or low overpotentials.

<p align="center">
  <img src="assets/overview.png" alt="Overview of SCALAR" width="640">
</p>

SCALAR consists of three modules:

1. **VAE** encodes slab units, the smallest periodic units of catalyst surfaces, into a latent space.
2. **Latent diffusion model (DiT)** generates slab units from target adsorption energies of H\*, O\*, OH\* and OOH\*.
3. **Reinforcement learning (GRPO)** fine-tunes the diffusion model for bulk stability, surface stability and reaction energetics.

## Installation

```bash
conda create -n scalar python=3.11
conda activate scalar

git clone https://github.com/yjunho/SCALAR.git
cd SCALAR
pip install -r requirements.txt
pip install -e .
```

The code was tested on Rocky Linux 9.5 with an NVIDIA RTX 6000 Ada GPU. The installation takes about 6 minutes. We recommend installing [FlashTP](https://github.com/SNU-ARC/flashTP) for faster evaluation.

## Pre-trained models

We provide the following pre-trained models on [Hugging Face](https://huggingface.co/yjunho/SCALAR). They are downloaded automatically when first used, or all at once with `scalar-download all`.

| Model | Description |
|---|---|
| `base` | Base model trained on 2.36 million surfaces |
| `stability_tuned` | Fine-tuned with RL for bulk and surface stability |
| `reaction_tuned_her` | Fine-tuned with RL for stability and the hydrogen evolution reaction (HER) |
| `reaction_tuned_orr2e` | Fine-tuned with RL for stability and the two-electron oxygen reduction reaction (2e-ORR) |
| `reaction_tuned_oer` | Fine-tuned with RL for stability and the oxygen evolution reaction (OER) |
| `reaction_tuned_orr4e` | Fine-tuned with RL for stability and the four-electron oxygen reduction reaction (4e-ORR) |

## Generation

### Unconditional generation

To generate 1,000 surfaces with the stability-tuned model, run the following command:

```bash
scalar-generate model=stability_tuned n_samples=1000 output=results/stable
```

This takes about one minute on a GPU. The generated slab units are saved to `results/stable/structures.extxyz`.

### Conditional generation

To generate surfaces with target adsorption energies (in eV), set one or more of `target.H`, `target.O`, `target.OH` and `target.OOH`:

```bash
scalar-generate model=stability_tuned target.O=0.45 target.OH=-0.4 output=results/conditional
```

The strength of the conditioning can be changed with `guidance_scale` (2.0 by default). All options are listed in [`generate.yaml`](scalar/config/generate.yaml).

<p align="center">
  <img src="assets/conditional-generation.webp" alt="Conditional generation of catalyst surfaces" width="100%">
  <br>
  <em>Surfaces generated for two (left) and three (right) target adsorption energies.</em>
</p>

### Reaction-specific generation

To generate stable surfaces with low overpotentials for a reaction, use the corresponding reaction-tuned model:

```bash
scalar-generate model=reaction_tuned_oer output=results/oer
```

<p align="center">
  <img src="assets/reaction-energetics.webp" alt="Reaction-specific generation of catalyst surfaces" width="100%">
  <br>
  <em>Surfaces generated for the OER (left) and the 4e-ORR (right), with their free energy diagrams.</em>
</p>

### Python API

```python
from scalar.checkpoints import load_model
from scalar.evaluation.surface.slab_unit_to_slab import build_slab
from scalar.generation import generate

model = load_model("stability_tuned")
targets = {"O": 0.45, "OH": -0.4}
slab_units = generate(model, n_samples=10, targets=targets)  # list of ase.Atoms
slab = build_slab(slab_units[0])  # slab with vacuum
```

## Evaluation

To evaluate the stability, uniqueness and novelty of the generated surfaces, run the following command:

```bash
scalar-evaluate input=results/stable/structures.extxyz output=results/stable/evaluation
```

To also calculate adsorption energies and overpotentials, specify the adsorbates. This takes about 14 hours for 1,000 surfaces on one GPU with FlashTP.

```bash
scalar-evaluate input=results/oer/structures.extxyz output=results/oer/evaluation 'adsorbates=[O,OH,OOH]'
```

All energies are calculated with [SevenNet-Omni](https://github.com/MDIL-SNU/SevenNet). The results of each surface are saved to `results.csv` and summarized in `summary.yaml`:

| Column | Description |
|---|---|
| `beah` | Bulk energy above hull (eV/atom) |
| `seah` | Surface energy above hull (J/m²) |
| `stable` | `beah` < 0.1 eV/atom and `seah` < 0.1 J/m² |
| `unique` | Not a duplicate of another generated surface |
| `novel` | Parent bulk not in the SCALAR dataset |
| `gmae_O`, ... | Global-minimum adsorption energy (eV) |
| `overpotential_oer`, ... | Thermodynamic overpotential (V) |

## Dataset

The SCALAR dataset contains 2.63 million surfaces labeled with bulk stability, surface stability and adsorption energies. It is available from the corresponding authors upon reasonable request.

## Training

Training requires the SCALAR dataset. The configurations used in the paper are provided in [`scalar/config/experiment`](scalar/config/experiment). Each run is saved to `runs/<name>/<time>`, and its path is passed to the next step:

```bash
# 1. VAE
scalar-train-vae

# 2. Latent diffusion model
scalar-train-diffusion experiment=base vae=<vae_path> model.latent_std=null

# 3. Surrogate models for the rewards
python scripts/extract_surrogate_features.py features.npy
scalar-train-surrogate experiment=surrogate_gamma_ref data.features=features.npy
scalar-train-surrogate experiment=surrogate_gmae data.features=features.npy

# 4. RL for stability
scalar-train-rl experiment=stability_tuned init_from=<base_path> surrogate_gamma_ref=<gamma_ref_path>

# 5. Fine-tuning and RL for a reaction (her, orr2e, oer or orr4e)
scalar-train-diffusion experiment=finetune reaction=oer init_from=<base_path>
scalar-train-rl experiment=stability_stage reaction=oer init_from=<finetuned_path> surrogate_gamma_ref=<gamma_ref_path>
scalar-train-rl experiment=overpotential_stage reaction=oer init_from=<stability_stage_path> surrogate_gamma_ref=<gamma_ref_path> surrogate_gmae=<gmae_path>
scalar-train-rl experiment=overpotential_stage_relaxed reaction=oer init_from=<overpotential_stage_path> anchor=<stability_stage_path> surrogate_gamma_ref=<gamma_ref_path>  # OER and 4e-ORR only
```

## Acknowledgments

This codebase is built upon [Chemeleon2](https://github.com/hspark1212/chemeleon2). The transformers are based on [DiT](https://github.com/facebookresearch/DiT) and [ADiT](https://github.com/facebookresearch/all-atom-diffusion-transformer), and parts of the code are adapted from [SiT](https://github.com/willisma/SiT), [guided-diffusion](https://github.com/openai/guided-diffusion) and [fairchem](https://github.com/facebookresearch/fairchem). The bulk structures of the dataset are taken from [LeMat-Bulk](https://huggingface.co/datasets/LeMaterial/LeMat-Bulk).

## Citation

If you find our work useful, please consider citing:

```bibtex
@article{scalar,
  title   = {Direct generation of stable catalyst surfaces from target reaction energetics},
  author  = {Yang, Junho and Joo, Sihyun and Park, Jaejung and Park, Bumsoo and Lee, Seungchul and
             Jung, Yeon Sik and Kwon, Ohmin and Kim, Donghun and Hong, Seungbum},
  year    = {2027},
  note    = {Submitted}
}
```

## License

The code is released under the [MIT License](LICENSE), and the model weights are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Contact

If you have any questions, please open an [issue](https://github.com/yjunho/SCALAR/issues).
