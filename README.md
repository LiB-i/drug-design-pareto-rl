# CLOVER-Mol

**CLOVER-Mol** is a framework for *de novo* dual-target molecular design. It generates molecules that span a range of trade-offs in predicted activity against two proteins. This repository provides the code and data for **EGFR–VEGFR2** and **PARP1–BRD4**.

[Installation](#installation) · [Reproduce results](#reproduce-the-reported-results) · [Generate molecules](#generate-molecules) · [Rerun docking](#rerun-docking)

## Overview

CLOVER-Mol uses proximal policy optimization (PPO) to search the latent space of a variational autoencoder (VAE). A preference vector controls how much emphasis the search places on each target. The VAE decodes each proposed latent vector into a molecule, which two fixed activity predictors score independently, one per target.

**CLOVER-Mol periodically fine-tunes the VAE on molecules from the current Pareto front.** The front contains candidates for which no other molecule found so far improves predicted activity on one target without reducing it on the other. The updated VAE then generates candidates for the next round of search.

## Installation

Install Git LFS before cloning the repository to retrieve the model weights and training data.

```bash
git lfs install
git clone https://github.com/LiB-i/drug-design-pareto-rl.git
cd drug-design-pareto-rl
git lfs pull
```

If you have the release archive, extract it. Run all commands from the directory containing this README.

```bash
conda create -n clover-mol python=3.10.20 pip -y
conda activate clover-mol
python -m pip install -r requirements.txt
```

## Reproduce the reported results

Run the following command on CPU to rebuild Tables 1–4, Supplementary Tables S3–S5 and Figure 3 from the archived data in `data/`.

```bash
python scripts/reproduce.py
```

Results are written to `outputs/`. The archive includes per-seed results for POLYGON, REINVENT4, DrugEx v2, MO-LSO and GraphPareto–NSGA-II.

## Generate molecules

The archive includes the training set, the pretrained VAE and four frozen activity predictors. For generation with CUDA 12.8, install the additional dependencies below.

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install rdkit==2026.3.3
```

### Single run

Choose a target pair. Each run uses 10,240 generation attempts. To run on CPU, append `--device cpu`.

```bash
python scripts/run_clover.py main --task EGFR-VEGFR2 --seed 42
python scripts/run_clover.py main --task PARP1-BRD4 --seed 42
```

Each run writes its results under `outputs/runs/`. Open `pareto_front.csv` to inspect the final candidates or `all_generated_molecules.csv` for the full generation history.

For PARP1–BRD4 runs, the columns `egfr` and `vegfr2` contain the predicted activities for PARP1 and BRD4, respectively.

### All CLOVER-Mol runs

The commands below use the study seeds and skip completed runs.

```bash
python scripts/run_clover.py main       # Table 1
python scripts/run_clover.py ablation   # Table 2
python scripts/run_clover.py replay     # Tables 3 and S4, alongside main
python scripts/run_clover.py decoder    # Figure 3 and Table S5
```

## Rerun docking

Add AutoDock Vina 1.1.2 to `PATH` and run the prepared receptor–ligand pairs.

```bash
python scripts/table4.py --vina vina
```

Docking scores and the recalculated Table 4 are saved in `outputs/docking/`.

## Data and attribution

The initial VAE was trained on the [MOSES](https://github.com/molecularsets/moses) training split. The VAE implementation and synthetic accessibility scorer are adapted from [POLYGON](https://github.com/bpmunson/polygon). The original MIT license is included in `vendor/polygon-main/LICENSE`.
