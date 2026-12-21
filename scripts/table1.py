"""Rebuild Table 1 from the manuscript's per-seed generation metrics."""

import csv
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
PAIRS = ("EGFR–VEGFR2", "PARP1–BRD4")
METHODS = ("GraphPareto–NSGA-II", "POLYGON", "REINVENT4", "DrugEx v2", "MO-LSO", "CLOVER-Mol")


def summarize(rows, field, digits, scale=1):
    values = [float(row[field]) * scale for row in rows]
    return f"{mean(values):.{digits}f}±{stdev(values):.{digits}f}"


def main():
    groups = {(pair, method): [] for pair in PAIRS for method in METHODS}
    with (ROOT / "data/table1.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            groups[row["target_pair"], row["method"]].append(row)

    table = []
    for (pair, method), rows in groups.items():
        if sorted(int(row["seed"]) for row in rows) != list(range(42, 52)):
            raise ValueError(f"Expected one run per seed (42–51) for {pair}, {method}")
        rates = " / ".join(summarize(rows, key, 2, 100) for key in ("validity", "novelty"))
        table.append([
            pair, method, rates,
            *(summarize(rows, key, 4) for key in ("hypervolume", "qc_hypervolume", "igd_plus")),
            *(summarize(rows, key, 3) for key in ("qed", "sa", "logp", "scaffold_diversity")),
            summarize(rows, "qc_best_min", 4),
        ])

    output = ROOT / "outputs/table1.csv"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Target pair", "Method", "Validity / Novelty (%)", "HV", "QC-HV",
                         "IGD+", "QED", "SA", "LogP", "Scaffold diversity", "Best balanced activity"])
        writer.writerows(table)
    print(output)


if __name__ == "__main__":
    main()
