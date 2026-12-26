#!/usr/bin/env python3
"""Plot MASAC reward and cost convergence in the uav_ra_sac style."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/uav_dsac_matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter


DEFAULT_RUN_DIR = Path("runs/csac_C")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=DEFAULT_RUN_DIR,
        help="Directory containing training_metrics.csv",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=10,
        help="Trailing moving-average window measured in evaluations",
    )
    parser.add_argument(
        "--x-axis",
        choices=("evaluation", "steps"),
        default="evaluation",
        help="Use evaluation index (uav_ra_sac style) or environment steps",
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--no-std-band",
        action="store_true",
        help="Hide the across-scenario standard-deviation bands",
    )
    return parser.parse_args()


def field(data, *names, required=True):
    available = set(data.dtype.names or ())
    for name in names:
        if name in available:
            return np.asarray(data[name], dtype=np.float64)
    if required:
        expected = " or ".join(names)
        raise ValueError(f"training_metrics.csv is missing required field: {expected}")
    return None


def load_metrics(path):
    if not path.is_file():
        raise FileNotFoundError(f"Training metrics not found: {path}")
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=np.float64)
    data = np.atleast_1d(data)
    if data.size == 0:
        raise ValueError(f"Training metrics are empty: {path}")

    steps = field(data, "train_steps")
    reward = field(data, "task_return_mean", "task_return")
    cost = field(data, "cost_return_mean", "cost_return")
    reward_std = field(data, "task_return_std", required=False)
    cost_std = field(data, "cost_return_std", required=False)
    arrival = field(data, "arrival_rate", "arrival", required=False)
    feasible = field(data, "constraint_feasible_rate", required=False)

    finite = np.isfinite(steps) & np.isfinite(reward) & np.isfinite(cost)
    if not np.any(finite):
        raise ValueError("No finite train_steps/reward/cost rows were found")
    order = np.argsort(steps[finite], kind="stable")

    def clean(values):
        return None if values is None else values[finite][order]

    return {
        "steps": clean(steps),
        "reward": clean(reward),
        "cost": clean(cost),
        "reward_std": clean(reward_std),
        "cost_std": clean(cost_std),
        "arrival": clean(arrival),
        "feasible": clean(feasible),
    }


def trailing_moving_average(x, values, window):
    window = max(1, min(int(window), values.size))
    cumulative = np.cumsum(np.insert(values, 0, 0.0), dtype=np.float64)
    smoothed = (cumulative[window:] - cumulative[:-window]) / window
    return x[window - 1:], smoothed, window


def configure_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 11,
        "axes.titlesize": 15,
        "axes.labelsize": 13,
        "legend.fontsize": 10,
        "axes.unicode_minus": False,
    })


def x_values(metrics, mode):
    if mode == "steps":
        return metrics["steps"], "Environment Steps"
    return np.arange(1, metrics["steps"].size + 1, dtype=np.float64), "Evaluation Episodes"


def plot_metric(
    ax,
    x,
    values,
    std,
    window,
    color,
    raw_label,
    smooth_label,
    ylabel,
    title,
    show_std,
):
    if show_std and std is not None:
        valid_std = np.nan_to_num(std, nan=0.0, posinf=0.0, neginf=0.0)
        lower = values - valid_std
        upper = values + valid_std
        if "Cost" in title:
            lower = np.maximum(lower, 0.0)
        ax.fill_between(
            x,
            lower,
            upper,
            color=color,
            alpha=0.10,
            linewidth=0.0,
            label="Evaluation mean +/- SD",
        )

    ax.plot(x, values, color=color, alpha=0.28, linewidth=1.0, label=raw_label)
    smooth_x, smooth_values, used_window = trailing_moving_average(x, values, window)
    ax.plot(
        smooth_x,
        smooth_values,
        color=color,
        linewidth=2.2,
        label=f"{smooth_label} (window={used_window})",
    )
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="best", frameon=True)


def plot_convergence(metrics, output_dir, args):
    x, xlabel = x_values(metrics, args.x_axis)
    fig, (reward_ax, cost_ax) = plt.subplots(1, 2, figsize=(13.0, 5.2))

    plot_metric(
        reward_ax,
        x,
        metrics["reward"],
        metrics["reward_std"],
        args.smooth_window,
        "#1747d1",
        "Raw Reward",
        "Smoothed Reward",
        "Cumulative Reward",
        "MASAC Reward Convergence",
        not args.no_std_band,
    )
    plot_metric(
        cost_ax,
        x,
        metrics["cost"],
        metrics["cost_std"],
        args.smooth_window,
        "#d7191c",
        "Raw Cost",
        "Smoothed Cost",
        "Cumulative Cost (Penalty)",
        "MASAC Cost Convergence",
        not args.no_std_band,
    )
    cost_ax.axhline(
        0.0,
        color="black",
        linestyle="--",
        linewidth=1.3,
        label="Zero Cost Threshold",
    )
    cost_min = min(0.0, float(np.nanmin(metrics["cost"])))
    cost_max = max(1.0, float(np.nanmax(metrics["cost"])))
    cost_ax.set_ylim(bottom=min(cost_min, -0.02 * cost_max))
    handles, labels = cost_ax.get_legend_handles_labels()
    cost_ax.legend(handles, labels, loc="best", frameon=True)

    for ax in (reward_ax, cost_ax):
        ax.set_xlabel(xlabel)
        if args.x_axis == "steps":
            formatter = ScalarFormatter(useMathText=True)
            formatter.set_powerlimits((-3, 4))
            ax.xaxis.set_major_formatter(formatter)

    fig.tight_layout()
    png_path = output_dir / "Convergence_Curves.png"
    pdf_path = output_dir / "Convergence_Curves.pdf"
    fig.savefig(png_path, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png_path, pdf_path


def plot_rates(metrics, output_dir, args):
    if metrics["arrival"] is None and metrics["feasible"] is None:
        return None
    x, xlabel = x_values(metrics, args.x_axis)
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    if metrics["arrival"] is not None:
        ax.plot(x, metrics["arrival"], color="#00796b", alpha=0.35, label="Raw arrival rate")
        sx, sy, window = trailing_moving_average(x, metrics["arrival"], args.smooth_window)
        ax.plot(sx, sy, color="#00796b", linewidth=2.1,
                label=f"Smoothed arrival rate (window={window})")
    if metrics["feasible"] is not None:
        ax.plot(x, metrics["feasible"], color="#7b1fa2", alpha=0.35,
                label="Raw feasible rate")
        sx, sy, window = trailing_moving_average(x, metrics["feasible"], args.smooth_window)
        ax.plot(sx, sy, color="#7b1fa2", linewidth=2.1,
                label=f"Smoothed feasible rate (window={window})")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Rate")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("MASAC Evaluation Success Rates")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="best")
    fig.tight_layout()
    output = output_dir / "Evaluation_Rates.png"
    fig.savefig(output, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def main():
    args = parse_args()
    if args.smooth_window <= 0:
        raise ValueError("--smooth-window must be positive")
    if args.dpi <= 0:
        raise ValueError("--dpi must be positive")

    configure_style()
    run_dir = args.run_dir.resolve()
    metrics = load_metrics(run_dir / "training_metrics.csv")
    convergence = plot_convergence(metrics, run_dir, args)
    rates = plot_rates(metrics, run_dir, args)

    print(f"Loaded {metrics['steps'].size} evaluations from {run_dir}")
    for path in convergence:
        print(f"Saved: {path}")
    if rates is not None:
        print(f"Saved: {rates}")


if __name__ == "__main__":
    main()
