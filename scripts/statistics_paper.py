"""Recalculate Tables 2, 3, S3 and S4 from per-seed and per-compound data."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score, root_mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
PAIRS = ("EGFR-VEGFR2", "PARP1-BRD4")


def write_table(name, rows):
    path = OUT / f"table{name}.csv"
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    print(f"Wrote {path.relative_to(ROOT)}")


def check_runs(frame, keys, expected):
    actual = pd.MultiIndex.from_frame(frame[keys])
    if frame.isna().any().any() or not actual.is_unique or not actual.sort_values().equals(expected.sort_values()):
        raise ValueError(f"Incomplete or duplicate observations for {keys}")


def ablation():
    data = pd.read_csv(DATA / "table2.csv")
    check_runs(data, ["ppo_update", "vae_update", "seed"],
               pd.MultiIndex.from_product([[0, 1], [0, 1], range(92, 102)]))
    rows = []
    for ppo, vae, label in [(1, 1, "Full"), (0, 1, "VAE only"), (1, 0, "PPO only"), (0, 0, "Neither")]:
        cell = data[(data.ppo_update == ppo) & (data.vae_update == vae)]
        rows.append({
            "Setting": label, "PPO update": bool(ppo), "VAE update": bool(vae),
            "HV": f"{cell.hv.mean():.4f} ± {cell.hv.std(ddof=1):.4f}",
            "Validity": f"{cell.validity.mean():.2%} ± {cell.validity.std(ddof=1):.2%}",
        })
    write_table(2, rows)


def replay():
    data = pd.read_csv(DATA / "table3.csv")
    check_runs(data, ["target_pair", "seed"], pd.MultiIndex.from_product([PAIRS, range(42, 52)]))
    samples = [data[data.target_pair == pair] for pair in PAIRS]
    # Apply Holm only to the two paired HV tests. Validity tests are unadjusted.
    p = np.array([stats.ttest_rel(s.pareto_raw_hv, s.scored_raw_hv).pvalue for s in samples])
    order = np.argsort(p)
    p[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    main, paired = [], []
    for pair, s, adjusted in zip(PAIRS, samples, p):
        scored, pareto = s.scored_raw_hv.mean(), s.pareto_raw_hv.mean()
        main.append({
            "Target pair": pair, "Scored-valid HV": f"{scored:.4f}",
            "Pareto HV": f"{pareto:.4f}" + ("*" if adjusted < 0.05 else ""),
            "Relative HV gain": f"{pareto / scored - 1:.1%}",
            "Scored-valid validity": f"{s.scored_validity.mean():.2%}",
            "Pareto validity": f"{s.pareto_validity.mean():.2%}",
        })
        for metric, a, b in [("HV", s.scored_raw_hv, s.pareto_raw_hv),
                             ("Validity", s.scored_validity, s.pareto_validity)]:
            hv = metric == "HV"
            delta = (b - a) * (1 if hv else 100)
            mean = delta.mean()
            half = stats.t.ppf(0.975, len(delta) - 1) * stats.sem(delta)
            decimals = 4 if hv else 2
            paired.append({
                "Target pair": pair, "Metric": metric,
                "Scored-valid": f"{a.mean():.4f}" if hv else f"{a.mean():.2%}",
                "Pareto": f"{b.mean():.4f}" if hv else f"{b.mean():.2%}",
                "Difference (95% CI)": (
                    f"{mean:+.{decimals}f} ({mean-half:+.{decimals}f}, {mean+half:+.{decimals}f})"
                    + ("" if hv else " pp")
                ),
                "Paired p": f"{adjusted:#.3g}" if hv else f"{stats.ttest_rel(b, a).pvalue:#.3g}",
                "Correction": "Holm" if hv else "None",
            })
        print(f"{pair} mean updates: scored-valid {s.scored_updates.mean():.1f}, Pareto {s.pareto_updates.mean():.1f}")
    write_table(3, main)
    write_table("S4", paired)


def predictors():
    data = pd.read_csv(DATA / "predictors.csv", float_precision="round_trip")
    rows = []
    for pair in PAIRS:
        for target in pair.split("-"):
            sample = data[data.target == target]
            y, pred = sample.observed, sample.predicted
            rows.append({
                "Target pair": pair, "Target": target, "n": len(sample),
                "R2": f"{r2_score(y, pred):.3f}", "RMSE": f"{root_mean_squared_error(y, pred):.3f}",
                "MAE": f"{mean_absolute_error(y, pred):.3f}",
                "Spearman rho": f"{stats.spearmanr(y, pred).statistic:.3f}",
                "AUROC@6.5": f"{roc_auc_score(y >= 6.5, pred):.3f}",
            })
    write_table("S3", rows)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ablation()
    replay()
    predictors()
