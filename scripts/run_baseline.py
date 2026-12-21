"""Train or run a baseline from the CLOVER-Mol benchmark."""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "train_smiles_only.txt"
MODELS = ROOT / "models"
SHARED_VAE = MODELS / "polygon_vae_best_valid_novel_stable_020.pt"
TASKS = ("EGFR-VEGFR2", "PARP1-BRD4")
TRAINABLE = ("polygon", "reinvent4", "drugex_v2", "mo_lso")
METHODS = (*TRAINABLE, "graphpareto_nsga2")
ASSETS = {
    "polygon": ("vae.pt",),
    "reinvent4": ("prior.model",),
    "drugex_v2": ("prior.pkg", "common_voc.txt"),
    "mo_lso": ("jtvae.pt", "vocab.txt"),
    "graphpareto_nsga2": (),
}


def require_file(path):
    if not path.is_file():
        raise SystemExit(f"Required file not found: {path}")
    with path.open("rb") as source:
        if source.read(42).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise SystemExit(f"Run git lfs pull to retrieve {path}")
    return path


def create_output(path):
    try:
        path.mkdir(parents=True)
    except FileExistsError:
        raise SystemExit(f"Choose a new output directory: {path}") from None


def call(directory, env, *args):
    subprocess.run([sys.executable, *(str(a) for a in args)],
                   cwd=directory, env=env, check=True)


def toml_path(path):
    return json.dumps(path.as_posix(), ensure_ascii=False)


def generate(args, directory, env):
    first, second = args.task.split("-")
    for slot, target in enumerate((first, second), 1):
        model = require_file(MODELS / "oracles" / f"target_{target}_model.pkl")
        env[f"DUAL_TARGET_MODEL_{slot}"] = str(model)
        env[f"DUAL_TARGET_NAME_{slot}"] = target

    if args.method == "graphpareto_nsga2" and args.model_dir:
        raise SystemExit("GraphPareto–NSGA-II uses the training set directly")
    model_dir = args.model_dir.resolve() if args.model_dir else MODELS / "baselines" / args.method
    if args.method == "polygon" and args.model_dir is None:
        checkpoints = [require_file(SHARED_VAE)]
    else:
        checkpoints = [require_file(model_dir / name) for name in ASSETS[args.method]]

    flags = []
    if args.method == "polygon":
        batch = 1024 if args.budget % 1024 == 0 else 64
        flags = ["--checkpoint", checkpoints[0], "--batch-size", batch,
                 "--keep-top", 512, "--finetune-batch-size", 256, "--device", args.device]
    elif args.method == "reinvent4":
        flags = ["--prior", checkpoints[0], "--device", args.device]
    elif args.method == "drugex_v2":
        flags = ["--prior", checkpoints[0], "--vocabulary", checkpoints[1]]
    elif args.method == "mo_lso":
        gp_python = args.gp_python or os.environ.get("MO_LSO_GP_PYTHON")
        if not gp_python:
            raise SystemExit("Set --gp-python to the MO-LSO GPflow environment's Python executable")
        flags = ["--model", checkpoints[0], "--data-dir", model_dir, "--device", args.device,
                 "--gp-python", require_file(Path(gp_python).absolute())]
    else:
        flags = ["--dataset", require_file(DATASET), "--oracle-threads", args.workers]

    unit = {"drugex_v2": 640, "graphpareto_nsga2": 1}.get(args.method, 64)
    if args.budget < unit or args.budget % unit:
        raise SystemExit(f"{args.method} requires --budget to be a positive multiple of {unit}")
    output = args.output.resolve() if args.output else (
        ROOT / "outputs" / "baselines" / args.method / args.task / f"budget_{args.budget}_seed_{args.seed}"
    )
    if args.model_dir and not args.output:
        raise SystemExit("Set --output for runs using retrained models")
    create_output(output)
    call(directory, env, "adapter_optimize_dual_oracle.py", "--output-dir", output,
         "--budget", args.budget, "--seed", args.seed, *flags)
    with (output / "generated.csv").open(encoding="utf-8-sig", newline="") as handle:
        if sum(1 for _ in csv.DictReader(handle)) != args.budget:
            raise RuntimeError(f"Unexpected number of generation attempts in {output}")
    print(f"Saved {args.budget} generation attempts to {output / 'generated.csv'}")


def train_reinvent(directory, env, source, output, args):
    initial = output / "random_init.model"
    create_config = output / "initialize.toml"
    train_config = output / "train.toml"
    create_config.write_text(
        f"[io]\nsmiles_file = {toml_path(source)}\nmodel_file = {toml_path(initial)}\n"
        "[network]\nnum_layers = 3\nlayer_size = 512\ndropout = 0.0\n"
        f"seed = {args.seed}\n"
        'max_sequence_length = 128\ncell_type = "lstm"\nembedding_layer_size = 256\n'
        'layer_normalization = false\nstandardize = false\n[metadata]\n',
        encoding="utf-8",
    )
    train_config.write_text(
        f'run_type = "transfer_learning"\ndevice = "{args.device}"\n'
        f"tb_logdir = {toml_path(output / 'tensorboard')}\n"
        f"[parameters]\nnum_epochs = {args.epochs or 10}\n"
        f"batch_size = {args.batch_size or 512}\n"
        "save_every_n_epochs = 1\nnum_refs = 0\nsample_batch_size = 1024\n"
        "tb_isim = false\nstandardize_smiles = false\n"
        f"input_model_file = {toml_path(initial)}\nsmiles_file = {toml_path(source)}\n"
        f"output_model_file = {toml_path(output / 'prior.model')}\n",
        encoding="utf-8",
    )
    call(directory, env, "-m", "reinvent.runmodes.create_model.create_reinvent", create_config)
    call(directory, env, "-m", "reinvent.Reinvent", train_config, "--log-level", "info", "-s", args.seed)


def train(args, directory, env):
    source = require_file(args.train_data.resolve())
    output = args.output.resolve()
    data = output / "data"
    if args.method == "polygon":
        call(ROOT, env, ROOT / "scripts" / "train_vae.py", "--train-data", source,
             "--output", output, "--device", args.device, "--epochs", args.epochs or 70,
             "--batch-size", args.batch_size or 2048, "--seed", args.seed)
    else:
        create_output(output)
        if args.method == "reinvent4":
            train_reinvent(directory, env, source, output, args)
        elif args.method == "drugex_v2":
            call(directory, env, "adapter_prepare_common_data.py", "--input", source, "--output-dir", data)
            call(directory, env, "adapter_train_common_prior.py", "--data-dir", data,
                 "--output-dir", output, "--epochs", args.epochs or 20, "--workers", args.workers,
                 "--batch-size", args.batch_size or 512, "--seed", args.seed)
            (output / "drugex_v2_common_dataset_best.pkg").rename(output / "prior.pkg")
            shutil.copyfile(data / "common_voc.txt", output / "common_voc.txt")
        else:
            call(directory, env, "adapter_prepare_common_data.py", "--input", source,
                 "--output-dir", data / "tensors_train", "--workers", args.workers,
                 "--shard-size", args.shard_size)
            call(directory, env, "adapter_train_common_jtvae.py", "--source", source,
                 "--data-dir", data, "--output-dir", output, "--epochs", args.epochs or 30,
                 "--batch-size", args.batch_size or 32, "--workers", args.workers,
                 "--device", args.device, "--seed", args.seed)
            (output / "best.pt").rename(output / "jtvae.pt")
            shutil.copyfile(data / "vocab.txt", output / "vocab.txt")
    for name in ASSETS[args.method]:
        require_file(output / name)
    print(f"Saved model files to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("generate", help="Generate with pretrained or retrained weights")
    gen.add_argument("--method", choices=METHODS, required=True)
    gen.add_argument("--task", choices=TASKS, required=True)
    gen.add_argument("--budget", type=int, default=10240)
    gen.add_argument("--model-dir", type=Path)
    gen.add_argument("--gp-python")
    gen.add_argument("--output", type=Path)
    pre = commands.add_parser("train", help="Pretrain a generator on the shared MOSES split")
    pre.add_argument("--method", choices=TRAINABLE, required=True)
    pre.add_argument("--train-data", type=Path, default=DATASET)
    pre.add_argument("--output", type=Path, required=True)
    pre.add_argument("--epochs", type=int)
    pre.add_argument("--batch-size", type=int)
    pre.add_argument("--shard-size", type=int, default=5000, help="MO-LSO preprocessing shard size")
    for command in (gen, pre):
        command.add_argument("--seed", type=int)
        command.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        command.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.command == "train":
        sizes = (args.epochs, args.batch_size, args.shard_size)
        if any(value is not None and value < 1 for value in sizes):
            parser.error("Training epochs, batch and shard sizes must be positive")
    if args.seed is None:
        args.seed = 20260702 if args.command == "train" and args.method == "polygon" else 42
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be in the range 0 to 2**32 - 1")
    env = dict(os.environ, PYTHONHASHSEED=str(args.seed),
               OMP_NUM_THREADS=str(args.workers), MKL_NUM_THREADS=str(args.workers),
               OPENBLAS_NUM_THREADS=str(args.workers))
    if args.device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    directory = ROOT / "baselines" / f"{args.method}_adapter"
    if args.command == "generate":
        generate(args, directory, env)
    else:
        train(args, directory, env)


if __name__ == "__main__":
    main()
