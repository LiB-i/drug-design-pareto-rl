"""Run CLOVER-Mol using the paper settings and evaluate the generated molecules."""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("EGFR-VEGFR2", "PARP1-BRD4")
RUNNER = "method/ablation/run_wc_two_targets_multiexplore.py"


def jobs(stage):
    if stage == "ablation":
        for seed in range(92, 102):
            for arm in ("full", "vae_only", "ppo_only", "neither"):
                yield TASKS[1], seed, arm
    else:
        for task in TASKS:
            for seed in range(42, 52):
                yield task, seed, stage


def run(stage, task, seed, arm, device):
    first, second = task.split("-")
    out = ROOT / "outputs" / "runs" / stage / task / arm / f"seed_{seed}"
    if (out / "complete").is_file():
        print("Already complete:", out)
        return
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Check incomplete run before restarting: {out}")
    vae = arm not in ("ppo_only", "neither")
    args = [
        "--protocol-config", "config/formal_experiments.json",
        "--model", "models/polygon_vae_best_valid_novel_stable_020.pt",
        "--target-pair-label", task, "--oracle-system", "original_rf",
        "--egfr-model", f"models/oracles/target_{first}_model.pkl",
        "--vegfr2-model", f"models/oracles/target_{second}_model.pkl",
        "--device", device, "--seed", str(seed), "--oracle-budget", "10240",
        "--batch", "64", "--trajectory-length", "1",
        "--controller-variant", "ours_full_corrected", "--weight-mode", "dynamic",
        "--critic-mode", "multi", "--channel-mode", "adaptive", "--exploration-mode", "multiscale",
        "--actor-mode", "frozen" if arm in ("vae_only", "neither") else "train",
        "--sample-preference-mode", "shared", "--sample-preference-blend", "0",
        "--sample-preference-start", "0.3", "--sample-preference-ramp-end", "0.7",
        "--archive-seed-fraction", "0", "--archive-seed-noise", "0.1",
        "--archive-seed-noise-end", "0.05", "--archive-seed-start", "0.3",
        "--archive-seed-ramp-end", "0.7", "--pareto-reward-start", "0.3",
        "--pareto-reward-ramp-end", "0.7", "--checkpoint-interval", "20",
        "--generator-training-source", "scored_valid" if stage == "replay" else "pareto_front",
        "--generator-update-scope", "decoder_only" if stage == "decoder" else "full",
        "--generator-elite-strategy", "raw_mean", "--generator-finetune-top", "512",
        "--generator-finetune-batch-size", "512", "--generator-finetune-lr", "0.0003",
        "--generator-finetune-interval", "16" if vae else "0",
        "--generator-finetune-epochs", "2" if vae else "0", "--output", str(out),
    ]
    subprocess.run([sys.executable, RUNNER, *args], cwd=ROOT, check=True)
    molecules = out / "all_generated_molecules.csv"
    with molecules.open(encoding="utf-8-sig", newline="") as f:
        if sum(1 for _ in csv.DictReader(f)) != 10240:
            raise RuntimeError(f"Unexpected number of samples: {molecules}")
    if stage == "main":
        ev = out / "evaluation"
        subprocess.run([sys.executable, "evaluation/evaluate_experiment.py", molecules, ev],
                       cwd=ROOT, check=True)
        subprocess.run([sys.executable, "evaluation/quality_constrained_metrics.py",
                        ev / "standardized_molecules.csv", ev / "quality_constrained"],
                       cwd=ROOT, check=True)
    (out / "complete").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["main", "ablation", "replay", "decoder"])
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    selected = [(t, s, a) for t, s, a in jobs(args.stage)
                if args.task in (None, t) and args.seed in (None, s)]
    if not selected:
        parser.error("Task or seed outside this stage's paper settings.")
    for item in selected:
        run(args.stage, *item, args.device)
