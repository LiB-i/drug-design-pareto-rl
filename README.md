# CLOVER-Mol

**CLOVER-Mol** is a *de novo* molecular design method for optimizing predicted activity against two protein targets. This repository contains the implementation and study data for **EGFR–VEGFR2** and **PARP1–BRD4**.

[Installation](#installation) · [Launch generation](#launch-generation) · [Reproduce results](#reproduce-the-reported-results) · [Train and run CLOVER-Mol](#train-and-run-clover-mol) · [Run the baselines](#run-the-baselines) · [Rerun docking](#rerun-docking)

## Overview

Optimizing a molecule for two protein targets requires exploring trade-offs between their predicted activities. CLOVER-Mol searches for these trade-offs in the latent space of a variational autoencoder (VAE). A preference-conditioned proximal policy optimization (PPO) agent proposes new latent points, which the VAE decodes into molecular structures. Two frozen random forest models score each valid molecule, one for each target. The preference vector controls how the policy update balances the two objectives.

As the search progresses, CLOVER-Mol maintains a Pareto front of unique, valid molecules. A molecule stays on the front if no candidate found so far scores at least as well on both targets and better on one. At scheduled intervals, the method selects molecules from this front to fine-tune the VAE. The next round of search uses the updated VAE to decode new candidates.

The study compares CLOVER-Mol with five baselines on EGFR–VEGFR2 and PARP1–BRD4 under a shared evaluation budget. CLOVER-Mol achieved the highest quality-constrained hypervolume on both target pairs among the methods evaluated.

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

## Launch generation

After installing the [training dependencies](#train-and-run-clover-mol) and any required [baseline environments](#run-the-baselines), use one of the two launchers.

```bash
python scripts/generate_pretrained.py --method clover_mol --task EGFR-VEGFR2
python scripts/retrain_and_generate.py --method clover_mol --task EGFR-VEGFR2
```

The first uses the published weights. The second pretrains on MOSES and automatically uses the new weights for generation. CLOVER-Mol and POLYGON share one VAE pretraining run when selected together. Both launchers use the frozen predictors for each target pair.

Omit `--method` to run all applicable methods. GraphPareto–NSGA-II is available in the first launcher and starts directly from the training molecules. Repeat `--method`, `--task`, or `--seed` to select multiple methods, target pairs, or generation seeds. The default is EGFR–VEGFR2, seed 42, with 10,240 attempts per method. Outputs go under `outputs/launchers/`, or to a new directory specified with `--output`.

For separate environments, pass `--reinvent-python` for REINVENT4 and `--mo-python` for the MO-LSO training and inference environment. Use `--gp-python` for MO-LSO's GPflow environment. These paths can also be set as `REINVENT4_PYTHON`, `MO_LSO_PYTHON`, and `MO_LSO_GP_PYTHON`, respectively.

## Reproduce the reported results

Run the following command on CPU to rebuild Tables 1–4, Supplementary Tables S3–S5 and Figure 3 from the archived data in `data/`.

```bash
python scripts/reproduce.py
```

Results are written to `outputs/`. The comparison uses archived per-seed results for POLYGON, REINVENT4, DrugEx v2, MO-LSO and GraphPareto–NSGA-II in `data/table1.csv`.

## Train and run CLOVER-Mol

For each experiment, [`scripts/run_clover.py`](scripts/run_clover.py) loads the shared VAE checkpoint pretrained on MOSES and the two frozen activity predictors for the chosen target pair. In the full method, the PPO policy learns from the predicted activities of new candidates. Every 16 policy batches, the runner fine-tunes the VAE on molecules from the current Pareto front if enough candidates are available. The checkpoints for the VAE and all four predictors are provided in [`models/`](models/).

Training and generation require RDKit and PyTorch.

```bash
python -m pip install rdkit==2026.3.3
```

For CUDA 12.8, install the CUDA build of PyTorch.

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

For CPU training, install the CPU build and pass `--device cpu` to the training command.

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
```

### Pretrain the shared VAE

Train the VAE from randomly initialized weights on the bundled MOSES training split.

```bash
python scripts/train_vae.py
```

The trainer uses a bidirectional GRU encoder with 512 units per direction, matching the study checkpoint. It applies randomized SMILES augmentation and runs for 70 epochs by default. It saves the final weights to `outputs/pretrain_vae/vae.pt`, alongside per-epoch checkpoints and a training log.

### Train on one target pair

Choose a target pair. Each run uses 10,240 generation attempts. To run on CPU, append `--device cpu`.

```bash
python scripts/run_clover.py main --task EGFR-VEGFR2 --seed 42
python scripts/run_clover.py main --task PARP1-BRD4 --seed 42
```

The commands above start from the released checkpoint. To train CLOVER-Mol with the VAE you pretrained, pass its checkpoint explicitly.

```bash
python scripts/run_clover.py main --task EGFR-VEGFR2 --seed 42 --vae-checkpoint outputs/pretrain_vae/vae.pt
```

Runs write results and `ppo_policy.pt` under `outputs/runs/`. If the VAE was updated, the run also saves `generator_finetuned.pt`. Open `pareto_front.csv` to inspect the final candidates or `all_generated_molecules.csv` for the full generation history. Runs with a custom VAE or a custom `--budget` use their own output directories.

For PARP1–BRD4 runs, the columns `egfr` and `vegfr2` contain the predicted activities for PARP1 and BRD4, respectively.

### All CLOVER-Mol runs

The commands below use the study seeds and skip completed runs.

```bash
python scripts/run_clover.py main       # CLOVER-Mol rows in Table 1
python scripts/run_clover.py ablation   # Table 2
python scripts/run_clover.py replay     # Tables 3 and S4, alongside main
python scripts/run_clover.py decoder    # Figure 3 and Table S5
```

## Run the baselines

All five baselines use the same MOSES split and the frozen predictors for the selected target pair. POLYGON uses the shared VAE. Git LFS supplies the released REINVENT4, DrugEx v2 and MO-LSO weights. The required vocabularies are included. GraphPareto–NSGA-II starts directly from the training molecules.

Install the extra dependencies for the method you want to run.

| Method | Environment |
| --- | --- |
| POLYGON | CLOVER-Mol training environment above |
| DrugEx v2 | CLOVER-Mol training environment plus `pip install tqdm==4.68.3` |
| GraphPareto–NSGA-II | CLOVER-Mol environment with RDKit and `pip install hydra-core==1.3.2` |
| REINVENT4 | Separate Python 3.11 environment with PyTorch from the CPU or CUDA index above. Run `python -m pip install -e baselines/reinvent4_adapter scikit-learn==1.7.2`. |
| MO-LSO | CLOVER-Mol training environment plus `pip install pytorch-lightning==1.9.5 torchmetrics==1.9.0 tqdm==4.68.3`. Create a separate Python 3.10 environment for GPflow and install `baselines/mo_lso_adapter/requirements-gpflow.txt` there. |

For MO-LSO, set `--gp-python` to the path printed by the last command.

```bash
conda create -n clover-gpflow python=3.10.20 pip -y
conda run -n clover-gpflow python -m pip install -r baselines/mo_lso_adapter/requirements-gpflow.txt
conda run -n clover-gpflow python -c "import sys; print(sys.executable)"
```

### Generate with the released weights

Choose a method and target pair. The default budget is 10,240 generation attempts per seed.

```bash
python scripts/run_baseline.py generate --method polygon --task EGFR-VEGFR2 --seed 42
python scripts/run_baseline.py generate --method reinvent4 --task EGFR-VEGFR2 --seed 42
python scripts/run_baseline.py generate --method drugex_v2 --task EGFR-VEGFR2 --seed 42
python scripts/run_baseline.py generate --method mo_lso --task EGFR-VEGFR2 --seed 42 --gp-python PATH_TO_GPFLOW_PYTHON
python scripts/run_baseline.py generate --method graphpareto_nsga2 --task EGFR-VEGFR2 --seed 42
```

Use `--task PARP1-BRD4` for the second target pair and `--device cpu` for CPU runs. Each run writes `generated.csv` and `metadata.json` under `outputs/baselines/`.

### Pretrain and generate with new weights

Run `train` with `polygon`, `reinvent4`, `drugex_v2` or `mo_lso`. Pass the resulting model directory to `generate`.

```bash
python scripts/run_baseline.py train --method drugex_v2 --output outputs/priors/drugex_v2
python scripts/run_baseline.py generate --method drugex_v2 --task EGFR-VEGFR2 --seed 42 --model-dir outputs/priors/drugex_v2 --output outputs/retrained/drugex_v2_seed42
```

## Rerun docking

Add AutoDock Vina 1.1.2 to `PATH` and run the prepared receptor–ligand pairs.

```bash
python scripts/table4.py --vina vina
```

Docking scores and the recalculated Table 4 are saved in `outputs/docking/`.

## Data and attribution

The initial VAE was trained on the [MOSES](https://github.com/molecularsets/moses) training split. The VAE implementation and synthetic accessibility scorer are adapted from [POLYGON](https://github.com/bpmunson/polygon). The original MIT license is included in `vendor/polygon-main/LICENSE`.
