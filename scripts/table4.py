"""Recalculate Table 4 using the archived scores or a fresh Vina run."""
import argparse
import csv
import json
import math
import shutil
import subprocess
from pathlib import Path
from statistics import mean, median, variance

from table1 import METHODS, PAIRS

ROOT = Path(__file__).resolve().parents[1]
DOCK = ROOT / "docking"
OUT = ROOT / "outputs"


def score_pose(path):
    with path.open() as f:
        scores = [float(line.split()[3]) for line in f if line.startswith("REMARK VINA RESULT:")]
    if not scores or not all(map(math.isfinite, scores)):
        raise ValueError(f"No valid docking result in {path}")
    return min(scores)


def redock(executable, rows):
    vina = shutil.which(executable)
    if not vina:
        raise FileNotFoundError(f"Vina executable not found: {executable}")
    boxes = json.loads((DOCK / "boxes.json").read_text())
    with (DOCK / "tasks.csv").open(newline="") as f:
        tasks = list(csv.DictReader(f))
    expected = {(r["compound_id"], t) for r in rows for t in r["target_pair"].split("/")}
    if len(tasks) != 2400 or {(r["compound_id"], r["target"]) for r in tasks} != expected:
        raise ValueError("Mismatch between docking tasks and selected compounds")
    poses = OUT / "docking"
    poses.mkdir(parents=True, exist_ok=True)
    results = {}
    for i, task in enumerate(tasks, 1):
        cid, target = task["compound_id"], task["target"]
        pose = poses / f"{cid}_{target}.pdbqt"
        if not pose.exists():
            tmp = pose.with_suffix(".tmp.pdbqt")
            cmd = [vina, "--receptor", f"receptors/{target}.pdbqt",
                   "--ligand", f"ligands/{cid}.pdbqt", "--seed", task["seed"],
                   "--exhaustiveness", "32", "--num_modes", "9",
                   "--energy_range", "5", "--cpu", "4", "--out", f"../outputs/docking/{tmp.name}"]
            for key, value in boxes[target].items():
                cmd.extend([f"--{key}", str(value)])
            subprocess.run(cmd, cwd=DOCK, check=True, stdout=subprocess.DEVNULL)
            score_pose(tmp)
            tmp.replace(pose)
        results[cid, target] = score_pose(pose)
        if i % 10 == 0:
            print(f"{i}/{len(tasks)}", flush=True)
    for r in rows:
        for i, target in enumerate(r["target_pair"].split("/"), 1):
            r[f"target_{i}_vina"] = results[r["compound_id"], target]
    with (poses / "scores.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["compound_id", "target", "best_affinity"])
        writer.writerows((cid, t, s) for (cid, t), s in results.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vina", help="Rerun docking with this AutoDock Vina executable")
    args = parser.parse_args()
    with (ROOT / "data/table4.csv").open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.DictReader(f))
    if len(data) != 1200 or len({r["compound_id"] for r in data}) != 1200:
        raise ValueError("Expected 1,200 distinct candidate IDs")
    if args.vina:
        redock(args.vina, data)
    groups = {(p, m): [] for p in PAIRS for m in METHODS}
    for r in data:
        pair = r["target_pair"].replace("/", "–")
        method = r["method"].replace("GraphPareto-", "GraphPareto–")
        groups[pair, method].append(r)
    summary = []
    for (pair, method), rows in groups.items():
        if sorted(int(r["source_seed"]) for r in rows) != [s for s in range(42, 52) for _ in range(10)]:
            raise ValueError(f"Expected 10 candidates per seed for {pair}, {method}")
        scores = [max(float(r["target_1_vina"]), float(r["target_2_vina"])) for r in rows]
        chemistry = [mean(float(r[k]) for r in rows) for k in ("qed", "sa", "logp")]
        novelty = mean(1 - float(r["nearest_train_similarity"]) for r in rows)
        summary.append([pair, method, *(f"{fn(scores):.3f}" for fn in (min, mean, median, variance)),
                        f"{sum(s <= -7 for s in scores)}/100", *(f"{x:.3f}" for x in chemistry + [novelty])])
    dest = OUT / ("docking/table4.csv" if args.vina else "table4.csv")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Target pair", "Method", "Best", "Mean", "Median", "Variance",
                         "Dual pass", "QED", "SA", "LogP", "Mean novelty"])
        writer.writerows(summary)
    print(dest)


if __name__ == "__main__":
    main()
