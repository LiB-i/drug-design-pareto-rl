"""Rebuild Figure 3 and Table S5 from the decoder-only run summaries."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "figure3"
OUT = ROOT / "outputs"
TASKS = ("EGFR–VEGFR2", "PARP1–BRD4")
SEEDS = range(42, 52)
WINDOW = 1024


def table_s5():
    frame = pd.read_csv(DATA / "windows.csv", float_precision="round_trip")
    keys = ["task", "window_end", "seed"]
    expected = pd.MultiIndex.from_product([TASKS, range(WINDOW, 10241, WINDOW), SEEDS])
    if not frame.set_index(keys).sort_index().index.equals(expected):
        raise ValueError("Expected one record for each task, window and seed.")
    metrics = ["bidirectional_attainment", "scaffold_evenness", "mean_pairwise_ecfp4_distance"]
    rows = []
    for (task, end), group in frame.groupby(keys[:2]):
        row = {"task": task, "window_start": end - WINDOW + 1, "window_end": end}
        for name in metrics:
            q1, med, q3 = np.quantile(group[name], [0.25, 0.5, 0.75])
            row[name] = f"{med:.3f} ({q1:.3f}–{q3:.3f})"
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "tableS5.csv", index=False)


def snapshots(fig, grid):
    # Each snapshot pools the ten seeds, keeping one row per unique valid molecule.
    data = pd.read_csv(DATA / "snapshots.csv.gz")
    for row, task in enumerate(TASKS):
        for col, end in enumerate((1024, 2048, 5120, 10240)):
            ax = fig.add_subplot(grid[row, col])
            sample = data.loc[(data.task == task) & (data.window_end == end)]
            x, y = sample[["target_1", "target_2"]].to_numpy().T
            order = np.lexsort((-y, -x))
            peaks = np.maximum.accumulate(np.r_[-np.inf, y[order][:-1]])
            front = order[y[order] > peaks]
            ax.scatter(x, y, s=1.8, color="#9BA4AE", alpha=0.13, linewidths=0)
            ax.plot(x[front], y[front], "o-", color="#0F4D92", lw=1.05, ms=2.3)
            ax.set(xlim=(3, 10), ylim=(3, 10), aspect="equal",
                   xticks=[3, 5, 7, 9], yticks=[3, 5, 7, 9])
            ax.tick_params(labelleft=col == 0, labelbottom=row == 1)
            if row == 0:
                ax.set_title(f"{end - WINDOW + 1:,}–{end:,}", pad=3)
            else:
                ax.set_xlabel("PARP1 pActivity")
            if col == 0:
                ax.set_ylabel(f"{task}\n{task.split('–')[1]} pActivity")
                ax.text(-0.48, 1.07, "ab"[row], transform=ax.transAxes, weight="bold")


def validity(ax, data):
    counts = data.pivot(index="epoch", columns="seed", values="n_valid")
    rates = counts.loc[range(1, 161), list(SEEDS)] / 64
    q1, med, q3 = np.quantile(rates, [0.25, 0.5, 0.75], axis=1)
    ax.plot(rates.index, rates, color="#767676", lw=0.45, alpha=0.25)
    ax.fill_between(rates.index, q1, q3, color="#F6CFCB", alpha=0.75, lw=0)
    ax.plot(rates.index, med, color="#B64342", lw=1.5)
    for epoch in range(16, 160, 16):
        ax.axvline(epoch + 0.5, color="#4D4D4D", lw=0.55, ls=(0, (2, 2)), alpha=0.75)
    ax.set(xlim=(1, 160), ylim=(0.5, 1.01), xlabel="Training epoch")


def projection(ax, data, color):
    # Retain the original pooled PCA coordinates for each target pair.
    for label, shade in [("Early", "#A5A5A5"), ("Late", color)]:
        points = data.loc[data.window == label]
        ax.scatter(points.PC1, points.PC2, s=4.2, color=shade, alpha=0.13,
                   linewidths=0, label=label)
    ax.set_xlabel("ECFP4 PC1")
    ax.legend(loc="upper right", fontsize=6, handletextpad=0.3, markerscale=1.8)


def figure3():
    plt.rcParams.update({"font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 7, "axes.titlesize": 8, "axes.linewidth": 0.75,
                         "axes.spines.right": False, "axes.spines.top": False,
                         "xtick.labelsize": 6, "ytick.labelsize": 6})
    fig = plt.figure(figsize=(7.3, 8.2))
    for letter, title, y in [("A", "Frontier change", .985),
                             ("B", "Validity change", .54),
                             ("C", "Chemical-space distribution", .285)]:
        fig.text(.015, y, letter, fontsize=12, weight="bold")
        fig.text(.5, y, title, fontsize=10, weight="bold", ha="center")
    grid = fig.add_gridspec(2, 4, left=.118, right=.955, top=.945, bottom=.598,
                            hspace=.08, wspace=.18)
    snapshots(fig, grid)
    valid = pd.read_csv(DATA / "validity.csv")
    pca = pd.read_csv(DATA / "projection.csv.gz")
    for i, task in enumerate(TASKS):
        ax = fig.add_axes([.112 + i * .44, .346, .38, .143])
        validity(ax, valid.loc[valid.task == task])
        if i == 0:
            ax.set_ylabel("Validity per epoch")
        else:
            ax.tick_params(labelleft=False)
        pc = fig.add_axes([.135 + i * .445, .045, .35, .188])
        projection(pc, pca.loc[pca.task == task], ("#0F4D92", "#9A4D8E")[i])
        if i == 0:
            pc.set_ylabel("ECFP4 PC2")
        for panel in (ax, pc):
            panel.set_title(task, pad=4)
            panel.text(-.13, 1.04, "ab"[i], transform=panel.transAxes, weight="bold")
    fig.savefig(OUT / "figure3.png", dpi=300, bbox_inches="tight", pad_inches=.06)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    table_s5()
    figure3()
