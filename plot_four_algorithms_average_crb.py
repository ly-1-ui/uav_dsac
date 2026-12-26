"""Plot panel (a) using episode-level CRB proxies on matched Monte Carlo trials."""
import csv

import numpy as np
from scipy.stats import t

from plot_four_algorithms_convergence import COLORS, DEFAULT_RUNS, ROOT
import matplotlib.pyplot as plt


def main():
    reference = None
    results = []
    for name, run in DEFAULT_RUNS.items():
        directory = "monte_carlo_validation_speed_0_15" if name == "DSAC" else "monte_carlo_validation"
        path = run / directory / "monte_carlo_raw_results.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = sorted(csv.DictReader(stream), key=lambda row: int(row["trial"]))
        scenarios = [(int(r["trial"]), float(r["target_vx"]), float(r["target_vy"])) for r in rows]
        if len(rows) != 1000 or [r[0] for r in scenarios] != list(range(1000)):
            raise ValueError(f"Expected 1,000 distinct trials in {path}")
        if reference is None:
            reference = scenarios
        elif scenarios != reference:
            raise ValueError(f"Trial velocities differ in {path}")
        values = np.asarray([float(r["average_crb_rad2"]) for r in rows]) * 1e6
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite trial CRB in {path}")
        mean = values.mean()
        half_width = t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
        results.append((name, mean, half_width))

    plt.rcParams.update({"font.family": "serif", "font.size": 11})
    fig, ax = plt.subplots(figsize=(5.4, 3.8), constrained_layout=True)
    for name, mean, error in results:
        bar = ax.bar(name, mean, width=0.59, color=COLORS[name], yerr=error,
                     capsize=4, error_kw={"elinewidth": 1.1})
        ax.annotate(f"{mean:.2f}", (bar[0].get_x() + bar[0].get_width()/2, mean + error),
                    xytext=(0, 4), textcoords="offset points", ha="center")
        print(f"{name}: {mean:.4f} [{mean-error:.4f}, {mean+error:.4f}]")
    ax.set_ylim(0, max(mean + error for _, mean, error in results) * 1.16)
    ax.set_ylabel(r"Average CRB proxy ($\times 10^{-6}$ rad$^2$)")
    ax.set_xlabel("(a)")
    ax.grid(axis="y", alpha=0.24)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    out = ROOT / "runs/four_algorithms_monte_carlo/Average_CRB.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
