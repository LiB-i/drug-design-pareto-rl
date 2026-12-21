"""Compose the existing training and generation commands."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from itertools import product
from pathlib import Path

from run_baseline import ASSETS, DATASET, METHODS, MODELS, ROOT, SHARED_VAE, TASKS
from run_baseline import TRAINABLE, require_file
from run_clover import DEFAULT_BUDGET, jobs

CLOVER = "clover_mol"
SCRIPTS = ROOT / "scripts"
SHARED_VAE_METHOD = "polygon"
GRAPH = "graphpareto_nsga2"


def call(python, script, arguments, env):
    print(f"Running {script} {' '.join(str(arg) for arg in arguments)}", flush=True)
    subprocess.run(
        [python, str(SCRIPTS / script), *(str(arg) for arg in arguments)],
        cwd=ROOT, env=env, check=True,
    )


def interpreter(value):
    path = shutil.which(value) or value
    return str(require_file(Path(path).absolute()))


def verify_imports(python, packages, env):
    check = """
from importlib.util import find_spec
import sys
missing = [package for package in sys.argv[1:] if find_spec(package) is None]
if missing:
    sys.exit(f"{sys.executable} is missing {', '.join(missing)}. See the README installation steps.")
"""
    result = subprocess.run([python, "-c", check, *sorted(packages)], cwd=ROOT, env=env)
    if result.returncode:
        raise SystemExit(result.returncode)


def preflight(args, methods, tasks, retrain, env):
    dependencies = {}
    python = dict.fromkeys(methods, sys.executable)
    if "reinvent4" in methods and args.reinvent_python:
        python["reinvent4"] = interpreter(args.reinvent_python)
    if "mo_lso" in methods and args.mo_python:
        python["mo_lso"] = interpreter(args.mo_python)
    gp = None
    if "mo_lso" in methods:
        if not args.gp_python:
            raise SystemExit("Set --gp-python or MO_LSO_GP_PYTHON for the MO-LSO GPflow environment")
        gp = interpreter(args.gp_python)
        dependencies[gp] = {"gpflow", "tensorflow", "tensorflow_probability"}

    extras = {
        "reinvent4": {"reinvent"}, "drugex_v2": {"tqdm"},
        "mo_lso": {"pytorch_lightning", "tqdm"}, GRAPH: {"hydra"},
    }
    for method in methods:
        names = dependencies.setdefault(python[method], set())
        names.update({"numpy", "pandas", "scipy", "rdkit", "sklearn"})
        names.update(extras.get(method, ()))
        if method != GRAPH:
            names.add("torch")
        if method == CLOVER:
            names.add("matplotlib")

    for task in tasks:
        for target in task.split("-"):
            require_file(MODELS / "oracles" / f"target_{target}_model.pkl")
    if retrain:
        require_file(args.train_data.resolve())
    else:
        for method in methods:
            if method in (CLOVER, SHARED_VAE_METHOD):
                require_file(SHARED_VAE)
            else:
                for name in ASSETS[method]:
                    require_file(MODELS / "baselines" / method / name)
    if GRAPH in methods:
        require_file(DATASET)
    if CLOVER in methods:
        require_file(ROOT / "data" / "train_canonical_cache.txt")
    if CLOVER in methods or SHARED_VAE_METHOD in methods:
        require_file(ROOT / "vendor" / "polygon-main" / "data" / "fpscores.pkl.gz")

    for executable, packages in dependencies.items():
        verify_imports(executable, packages, env)
    return python, gp


def generate(method, task, seed, args, output, python, gp, prior, env):
    flags = ["--task", task, "--seed", seed, "--device", args.device, "--budget", args.budget]
    if method == CLOVER:
        flags.extend(["--output-root", output])
        if prior:
            flags.extend(["--vae-checkpoint", prior / "vae.pt"])
        call(python, "run_clover.py", ["main", *flags], env)
    else:
        leaf = output / task / f"seed_{seed}"
        flags.extend(["--method", method, "--workers", args.workers, "--output", leaf])
        if prior:
            flags.extend(["--model-dir", prior])
        if method == "mo_lso":
            flags.extend(["--gp-python", gp])
        call(python, "run_baseline.py", ["generate", *flags], env)


def train(method, args, output, python, env):
    flags = ["train", "--method", method, "--output", output, "--device", args.device,
             "--workers", args.workers, "--train-data", args.train_data.resolve()]
    for flag, value in (("--epochs", args.epochs), ("--batch-size", args.batch_size),
                        ("--shard-size", args.shard_size)):
        if value is not None:
            flags.extend([flag, value])
    call(python, "run_baseline.py", flags, env)


def main(retrain):
    allowed = (CLOVER, *(TRAINABLE if retrain else METHODS))
    parser = argparse.ArgumentParser(description=(
        "Train generators and then run generation." if retrain
        else "Generate with the published generators."
    ))
    parser.add_argument("--method", choices=allowed, action="append",
                        help="Repeat to select methods (default: all shown)")
    parser.add_argument("--task", choices=TASKS, action="append",
                        help="Repeat to select target pairs (default: EGFR-VEGFR2)")
    parser.add_argument("--seed", type=int, action="append",
                        help="Repeat to select generation seeds (default: 42)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, help="New directory for this launcher's outputs")
    parser.add_argument("--reinvent-python", default=os.environ.get("REINVENT4_PYTHON"))
    parser.add_argument("--mo-python", default=os.environ.get("MO_LSO_PYTHON"))
    parser.add_argument("--gp-python", default=os.environ.get("MO_LSO_GP_PYTHON"))
    if retrain:
        parser.add_argument("--train-data", type=Path, default=DATASET)
        parser.add_argument("--epochs", type=int)
        parser.add_argument("--batch-size", type=int)
        parser.add_argument("--shard-size", type=int, help="MO-LSO preprocessing shard size")
    args = parser.parse_args()
    methods = tuple(dict.fromkeys(args.method or allowed))
    tasks = tuple(dict.fromkeys(args.task or (TASKS[0],)))
    seeds = tuple(dict.fromkeys(args.seed or (42,)))
    if args.workers < 1:
        parser.error("--workers must be positive")
    if any(seed < 0 or seed >= 2**32 for seed in seeds):
        parser.error("--seed must be in the range 0 to 2**32 - 1")
    if CLOVER in methods:
        study_seeds = {seed for _, seed, _ in jobs("main")}
        if set(seeds) - study_seeds:
            parser.error("CLOVER-Mol main runs use seeds 42–51")
    for method in methods:
        unit = {"drugex_v2": 640, GRAPH: 1}.get(method, 64)
        if args.budget < unit or args.budget % unit:
            parser.error(f"{method} requires --budget to be a positive multiple of {unit}")
    if retrain:
        if any(size is not None and size < 1
               for size in (args.epochs, args.batch_size, args.shard_size)):
            parser.error("Training epochs, batch and shard sizes must be positive")

    env = dict(os.environ, OMP_NUM_THREADS=str(args.workers), MKL_NUM_THREADS=str(args.workers),
               OPENBLAS_NUM_THREADS=str(args.workers))
    if args.device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    python, gp = preflight(args, methods, tasks, retrain, env)
    if args.output:
        output = args.output.resolve()
        try:
            output.mkdir(parents=True)
        except FileExistsError:
            parser.error(f"Choose a new output directory: {output}")
    else:
        directory = ROOT / "outputs" / "launchers"
        directory.mkdir(parents=True, exist_ok=True)
        prefix = "retrain-" if retrain else "generate-"
        output = Path(tempfile.mkdtemp(prefix=prefix, dir=directory))
    print(f"Output directory: {output}", flush=True)

    priors = {}
    for method in methods:
        prior = None
        if retrain:
            generator = SHARED_VAE_METHOD if method == CLOVER else method
            if generator not in priors:
                priors[generator] = output / "priors" / generator
                train(generator, args, priors[generator], python[method], env)
            prior = priors[generator]
        for task, seed in product(tasks, seeds):
            generate(method, task, seed, args, output / "generation" / method,
                     python[method], gp, prior, env)
    print(f"Finished {len(methods) * len(tasks) * len(seeds)} generation runs in {output}")
