"""Pretrain the shared POLYGON VAE on the MOSES training split."""

import argparse
import logging
import random
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MOSES = ROOT / "data" / "train_smiles_only.txt"
AUGMENTATION_SEED = 20260701
TRAINING_SEED = 20260702


def load_training_smiles(path):
    from rdkit import Chem

    rng = random.Random(AUGMENTATION_SEED)
    training = []
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            smiles = line.strip()
            if not smiles:
                continue
            if line_number == 1 and smiles == "version https://git-lfs.github.com/spec/v1":
                raise ValueError(f"Training data are a Git LFS pointer. Run git lfs pull: {path}")
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None:
                raise ValueError(f"Invalid SMILES at {path}:{line_number}")
            canonical = Chem.MolToSmiles(molecule)
            variants = Chem.MolToRandomSmilesVect(
                molecule, 3, randomSeed=rng.randrange(1, 2**31)
            )
            unique = list(dict.fromkeys([canonical, *variants]))
            rng.shuffle(unique)
            training.extend(unique)
    if not training:
        raise ValueError(f"Training data contain no SMILES: {path}")
    return training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, default=MOSES,
                        help="Text file with one SMILES per line (default: bundled MOSES split)")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "pretrain_vae",
                        help="New directory for the checkpoints and training log")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=TRAINING_SEED)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if not args.train_data.is_file():
        parser.error(f"Training data file not found: {args.train_data}")

    sys.path.insert(0, str(ROOT / "vendor" / "polygon-main"))
    import torch
    from polygon.utils.utils import set_random_seed
    from polygon.vae.vae_model import VAE
    from polygon.vae.vae_trainer import VAETrainer

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu for CPU training.")
    try:
        args.output.mkdir(parents=True)
    except FileExistsError:
        parser.error(f"Choose a new output directory: {args.output}")

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.info("Preparing training SMILES from %s", args.train_data)
    training = load_training_smiles(args.train_data)
    logging.info("Training on %d SMILES after augmentation", len(training))
    set_random_seed(args.seed, args.device)
    model = VAE(
        q_bidir=True, q_d_h=512, q_n_layers=1, q_dropout=0.3,
        d_z=128, d_d_h=512, d_n_layers=3, d_dropout=0.2,
    ).to(args.device)
    checkpoint = args.output / "vae.pt"
    trainer = VAETrainer(
        model,
        model_save=str(checkpoint),
        log_file=str(args.output / "training.log"),
        n_epoch=args.epochs,
        n_batch=args.batch_size,
        lr_start=0.00025,
        lr_end=0.00025,
        kl_start=min(10, args.epochs - 1),
        kl_w_start=0.0,
        kl_w_end=0.15,
    )
    trainer.fit(training)
    print(f"Saved VAE checkpoint to {checkpoint}")


if __name__ == "__main__":
    main()
