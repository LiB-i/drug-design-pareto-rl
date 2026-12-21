# CLOVER-Mol

**CLOVER-Mol** is a framework for *de novo* dual-target molecular design. This repository provides the code, weights, and study data for **EGFR–VEGFR2** and **PARP1–BRD4**.

[Architecture](#method-architecture) · [Installation](#installation) · [Quick start](#quick-start) · [Generation](#launch-generation) · [Paper experiments](#reproduce-the-reported-results) · [Outputs](#outputs)

## Method architecture

1. **Molecular generator.** A GRU variational autoencoder (VAE) pretrained on MOSES maps SMILES to a 128-dimensional latent space and decodes latent proposals into molecules.
2. **Preference-conditioned search.** A PPO actor proposes latent moves across exploration channels with different step sizes and decoding temperatures. One frozen random forest per target scores each valid molecule. The actor and critics share a backbone with one value head per target. A Pareto-feedback controller adjusts the preference used to weight the separately standardized advantages in the actor update.
3. **Pareto-front feedback.** Valid, unique molecules update the current nondominated front. Every 16 policy batches, if enough front members are available, CLOVER-Mol selects molecules from the front to fine-tune the VAE. The next search batch decodes candidates with the updated generator.

## Installation

Use Git LFS to retrieve the training data and model weights.

```bash
git lfs install
git clone https://github.com/LiB-i/drug-design-pareto-rl.git
cd drug-design-pareto-rl
git lfs pull

conda create -n clover-mol python=3.10.20 pip -y
conda activate clover-mol
python -m pip install -r requirements.txt
```

For training or generation, also install RDKit and the PyTorch build for your device.

```bash
python -m pip install rdkit==2026.3.3
```

| Device | PyTorch |
| --- | --- |
| CUDA 12.8 | `python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128` |
| CPU | `python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu` |

## Quick start

With the CPU dependencies installed, check that CLOVER-Mol can load its weights and complete 64 generation attempts.

```bash
python scripts/generate_pretrained.py --method clover_mol --task EGFR-VEGFR2 --device cpu --budget 64
```

| Goal | Entry point |
| --- | --- |
| Generate with the released weights | [`scripts/generate_pretrained.py`](scripts/generate_pretrained.py) |
| Pretrain a generator and run generation with its new weights | [`scripts/retrain_and_generate.py`](scripts/retrain_and_generate.py) |
| Rebuild the reported tables and Figure 3 from archived data | [`scripts/reproduce.py`](scripts/reproduce.py) |

## Launch generation

```bash
python scripts/generate_pretrained.py --method clover_mol --task EGFR-VEGFR2
python scripts/retrain_and_generate.py --method clover_mol --task EGFR-VEGFR2
```

The default is EGFR–VEGFR2, seed 42, and 10,240 attempts per method. Use `--task PARP1-BRD4` for the second target pair. Repeat `--method`, `--task`, or `--seed` to select multiple values. Omit `--method` to run all methods supported by that launcher after configuring their environments. Both launchers use the same frozen predictors for a given target pair.

The retraining launcher pretrains on MOSES and automatically passes the new weights to generation. CLOVER-Mol and POLYGON share a single VAE pretraining run when selected together. GraphPareto–NSGA-II uses the first launcher and starts from the training molecules.

### Run the baselines

| `--method` | Dependencies |
| --- | --- |
| `polygon` | CLOVER-Mol environment |
| `reinvent4` | Separate Python 3.11 environment with PyTorch. Run `python -m pip install -e baselines/reinvent4_adapter scikit-learn==1.7.2` there. |
| `drugex_v2` | CLOVER-Mol environment plus `python -m pip install tqdm==4.68.3` |
| `mo_lso` | CLOVER-Mol environment plus `python -m pip install pytorch-lightning==1.9.5 torchmetrics==1.9.0 tqdm==4.68.3`. Set up the separate GPflow environment below. |
| `graphpareto_nsga2` | CLOVER-Mol environment with RDKit and `python -m pip install hydra-core==1.3.2` |

Pass `--reinvent-python` and `--mo-python` when using a separate interpreter for REINVENT4 or MO-LSO. Set `--gp-python` to the path printed by the last command below for MO-LSO.

```bash
conda create -n clover-gpflow python=3.10.20 pip -y
conda run -n clover-gpflow python -m pip install -r baselines/mo_lso_adapter/requirements-gpflow.txt
conda run -n clover-gpflow python -c "import sys; print(sys.executable)"
```

## Reproduce the reported results

```bash
python scripts/reproduce.py
```

This CPU command uses `data/` to rebuild Tables 1–4, Supplementary Tables S3–S5, and Figure 3 in `outputs/`. The initial installation with `requirements.txt` is sufficient.

### Run individual CLOVER-Mol experiments

| Experiment | Command |
| --- | --- |
| Shared VAE pretraining | `python scripts/train_vae.py` |
| Main comparison, CLOVER-Mol rows in Table 1 | `python scripts/run_clover.py main` |
| PPO and VAE ablation, Table 2 | `python scripts/run_clover.py ablation` |
| Alternative update pool, paired with `main` for Tables 3 and S4 | `python scripts/run_clover.py replay` |
| Decoder-only updates, Figure 3 and Table S5 | `python scripts/run_clover.py decoder` |

`main`, `replay`, and `decoder` use seeds 42–51 on both target pairs. `ablation` uses seeds 92–101 on PARP1–BRD4. Use `--task` and `--seed` to select a run. To supply newly trained weights, use `--vae-checkpoint outputs/pretrain_vae/vae.pt`.

### Rerun docking

With AutoDock Vina 1.1.2 on `PATH`, run `python scripts/table4.py --vina vina`. The scores and rebuilt Table 4 are written to `outputs/docking/`.

## Outputs

Each launcher prints its run directory under `outputs/launchers/`. Pass `--output` to choose a new directory.

| Result | Location inside the run directory |
| --- | --- |
| CLOVER-Mol generation history and final front | `generation/clover_mol/` → `all_generated_molecules.csv` and the adjacent `pareto_front.csv` |
| Baseline generation history and run settings | `generation/<method>/` → `generated.csv`, `metadata.json` |
| Newly pretrained generator weights | `priors/` |

CLOVER-Mol saves `ppo_policy.pt` and exports `generator_finetuned.pt` when a VAE update occurs.

For PARP1–BRD4 runs, the columns `egfr` and `vegfr2` contain the predicted activities for PARP1 and BRD4.

## Data and attribution

The shared VAE uses the [MOSES](https://github.com/molecularsets/moses) training split. Its implementation and the synthetic accessibility scorer are adapted from [POLYGON](https://github.com/bpmunson/polygon) under the [MIT license](vendor/polygon-main/LICENSE).
