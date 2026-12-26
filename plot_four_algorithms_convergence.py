#!/usr/bin/env python3
"""Plot reward and cost convergence for the four SAC/CSAC variants."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/uav_dsac_matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_RUNS = {
    "CSAC-A": ROOT / "runs/csac_A",
    "CSAC-B": ROOT / "runs/single_actor_csac_seed1",
    "CSAC-C": ROOT / "runs/csac_C",
    "DSAC": ROOT / "runs/masac_csac_critic_1212_20261212_164944",
}
COLORS = {
    "CSAC-A": "#009E73",
    "CSAC-B": "#0072B2",
    "CSAC-C": "#CC00CC",
    "DSAC": "#E31A1C",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csac-a", type=Path, default=DEFAULT_RUNS["CSAC-A"])
    parser.add_argument("--csac-b", type=Path, default=DEFAULT_RUNS["CSAC-B"])
    parser.add_argument("--csac-c", type=Path, default=DEFAULT_RUNS["CSAC-C"])
    parser.add_argument("--dsac", type=Path, default=DEFAULT_RUNS["DSAC"])
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "runs/four_algorithms_convergence",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=100,
        help="Window in evaluation records. Evaluations are spaced 200 training steps apart.",
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def load_run(path):
    metrics_path = path / "training_metrics.csv"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Training metrics not found: {metrics_path}")
    data = np.genfromtxt(metrics_path, delimiter=",", names=True, dtype=np.float64)
    data = np.atleast_1d(data)
    names = set(data.dtype.names or ())

    def read_column(*candidates):
        for name in candidates:
            if name in names:
                return np.asarray(data[name], dtype=np.float64)
        raise ValueError(f"{metrics_path} is missing any of {candidates}")

    steps = read_column("train_steps")
    reward = read_column("task_return_mean", "task_return")
    cost = read_column("cost_return_mean", "cost_return")
    finite = np.isfinite(steps) & np.isfinite(reward) & np.isfinite(cost)
    if not np.any(finite):
        raise ValueError(f"No valid reward and cost rows in {metrics_path}")
    order = np.argsort(steps[finite], kind="stable")
    steps = steps[finite][order]
    reward = reward[finite][order]
    cost = cost[finite][order]

    # Remove duplicate evaluation steps if a run was resumed and logged twice.
    _, unique_indices = np.unique(steps, return_index=True)
    unique_indices.sort()
    steps, reward, cost = (
        values[unique_indices] for values in (steps, reward, cost)
    )
    return steps, reward, cost


def rolling_mean_std(values, window):
    window = max(1, min(int(window), len(values)))
    kernel = np.ones(window, dtype=np.float64) / window
    mean = np.convolve(values, kernel, mode="valid")
    second_moment = np.convolve(values**2, kernel, mode="valid")
    std = np.sqrt(np.maximum(second_moment - mean**2, 0.0))
    return mean, std, window


def plot_panel(ax, runs, metric_index, window, ylabel, panel_label):
    handles = []
    for name, (steps, reward, cost) in runs.items():
        values = (reward, cost)[metric_index]
        smooth, spread, used_window = rolling_mean_std(values, window)
        center = used_window // 2
        x = np.arange(center, center + len(smooth), dtype=np.float64) + 1
        lower = smooth - spread
        if metric_index == 1:
            lower = np.maximum(lower, 0.0)
        ax.fill_between(
            x,
            lower,
            smooth + spread,
            color=COLORS[name],
            alpha=0.13,
            linewidth=0,
            label="_nolegend_",
        )
        line, = ax.plot(
            x,
            smooth,
            color=COLORS[name],
            linewidth=2.0,
            label=name,
        )
        handles.append(line)

    if metric_index == 1:
        ax.axhline(
            0.0,
            color="black",
            linestyle="--",
            linewidth=1.0,
            label="_nolegend_",
        )
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Evaluation Episode")
    ax.grid(True, color="#bdbdbd", linewidth=0.7, alpha=0.7)
    ax.legend(handles=handles, labels=list(runs), loc="best", frameon=True)
    ax.text(0.5, -0.25, panel_label, transform=ax.transAxes, ha="center", va="top")


def main():
    args = parse_args()
    if args.smooth_window <= 0 or args.dpi <= 0:
        raise ValueError("--smooth-window and --dpi must be positive")

    run_paths = {
        "CSAC-A": args.csac_a,
        "CSAC-B": args.csac_b,
        "CSAC-C": args.csac_c,
        "DSAC": args.dsac,
    }
    runs = {name: load_run(path) for name, path in run_paths.items()}

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 11,
        "axes.labelsize": 12,
        "legend.fontsize": 10,
        "axes.unicode_minus": False,
    })
    fig, (reward_ax, cost_ax) = plt.subplots(2, 1, figsize=(5.5, 8.0))
    plot_panel(reward_ax, runs, 0, args.smooth_window, "Reward", "(a)")
    plot_panel(cost_ax, runs, 1, args.smooth_window, "Cost", "(b)")
    fig.tight_layout(h_pad=2.0)

    args.output.mkdir(parents=True, exist_ok=True)
    output_path = args.output / "Four_Algorithms_Reward_Cost_Convergence.png"
    fig.savefig(output_path, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {output_path.resolve()}")
    print(f"Rolling window: {args.smooth_window} evaluations")
    for name, path in run_paths.items():
        count = len(runs[name][0])
        print(f"{name}: {count} evaluations from {path}")


if __name__ == "__main__":
    main()
