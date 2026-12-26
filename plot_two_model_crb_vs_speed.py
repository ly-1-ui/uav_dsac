#!/usr/bin/env python3
"""Plot mean scaled CRB proxy versus target speed for two trained models.

Both models are evaluated deterministically from the same initial UAV/target
state.  At speed ``v``, the target velocity is ``vx=-v, vy=0``.  The proxy is
identical to ``monte_carlo_masac.py``: ``distance**4 / beam_gain * 1e-15``.
The arithmetic mean uses executed post-action samples only; the reset-only
sample at step zero is excluded.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

import compare_dsac_ra_sac_model1 as comparison


HERE = Path(__file__).resolve().parent
DEFAULT_RUN = HERE / "runs/masac_csac_critic_1212_20261212_164944"
DEFAULT_OUTPUT = DEFAULT_RUN / "crb_vs_speed_with_ra_sac_model1"
CRB_PROXY_SCALE = 1e-15
BEAM_GAIN_MIN = 0.01
BEAM_WIDTH_DEG = 15.0

PLOT_METHODS = {
    "dsac": {
        "label": "MASAC-CSAC-1212",
        "color": "#D55E00",
        "style": "-",
        "marker": "o",
    },
    "ra": {
        "label": "SAC_model (RA-SAC)",
        "color": "#0072B2",
        "style": "--",
        "marker": "s",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dsac-checkpoint", type=Path,
        default=DEFAULT_RUN / "masac_best.pt",
    )
    parser.add_argument(
        "--ra-checkpoint", type=Path,
        default=Path("/home/cly/uav_ra_sac/SAC_model1/actor_best.pth"),
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--speed-min", type=int, default=0)
    parser.add_argument("--speed-max", type=int, default=15)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--reuse-telemetry", action="store_true",
        help="Reuse existing telemetry CSVs in the output directory",
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scaled_crb_proxy(row: dict) -> float:
    position = np.asarray(
        [float(row["uav_x"]), float(row["uav_y"]), float(row["uav_z"])],
        dtype=np.float64,
    )
    target = np.asarray(
        [float(row["target_x"]), float(row["target_y"]), float(row["target_z"])],
        dtype=np.float64,
    )
    theta_target = float(np.arctan2(
        target[1] - position[1], target[0] - position[0]
    ))
    array_angle = float(row["array_direction_rad"])
    sensing_gain = comparison.beam_gain(
        theta_target, array_angle, BEAM_GAIN_MIN, BEAM_WIDTH_DEG
    )
    tracking_distance = float(np.linalg.norm(position - target))
    return (
        tracking_distance**4 / max(sensing_gain, 1e-9) * CRB_PROXY_SCALE
    )


def summarize(rows: list[dict], speeds: list[int]) -> list[dict]:
    summary = []
    for speed in speeds:
        for method_key, spec in PLOT_METHODS.items():
            selected = comparison.rows_for(rows, method_key, float(speed))
            # Step zero is the common reset state, not an executed policy step.
            executed = [row for row in selected if float(row["step"]) > 0.0]
            if not executed:
                raise ValueError(
                    f"No executed samples for {method_key} at {speed} m/s"
                )
            crb_proxy = np.asarray(
                [scaled_crb_proxy(row) for row in executed],
                dtype=np.float64,
            )
            if not np.all(np.isfinite(crb_proxy)) or np.any(crb_proxy <= 0.0):
                raise ValueError(
                    f"Invalid CRB proxy samples for {method_key} at {speed} m/s"
                )
            summary.append({
                "algorithm": spec["label"],
                "method_key": method_key,
                "target_speed_mps": speed,
                "target_vx_mps": -speed,
                "executed_steps": len(executed),
                "arrival": int(max(float(row["arrival"]) for row in executed)),
                "mean_scaled_crb_proxy": float(np.mean(crb_proxy)),
                "median_scaled_crb_proxy": float(np.median(crb_proxy)),
                "geometric_mean_scaled_crb_proxy": float(
                    np.exp(np.mean(np.log(crb_proxy)))
                ),
                "final_terminal_distance_m": float(executed[-1]["distance_to_terminal_m"]),
            })
    return summary


def plot(summary: list[dict], output: Path, speeds: list[int], dpi: int) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/uav_dsac_crb_speed_matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 10,
        "axes.unicode_minus": False,
    })
    fig, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    for method_key, spec in PLOT_METHODS.items():
        method_rows = sorted(
            (row for row in summary if row["method_key"] == method_key),
            key=lambda row: float(row["target_speed_mps"]),
        )
        ax.plot(
            [float(row["target_speed_mps"]) for row in method_rows],
            [float(row["mean_scaled_crb_proxy"]) for row in method_rows],
            color=spec["color"], linestyle=spec["style"],
            marker=spec["marker"], markersize=4.5, linewidth=1.7,
            markeredgewidth=0.7, label=spec["label"],
        )
    ax.set_yscale("log")
    ax.set_xticks(speeds)
    ax.set_xlim(min(speeds) - 0.35, max(speeds) + 0.35)
    ax.set_xlabel("Target speed (m/s)")
    ax.set_ylabel("Mean scaled CRB proxy")
    ax.set_title("Mean Scaled CRB Proxy versus Target Speed")
    ax.grid(True, which="major", color="#D0D0D0", linewidth=0.65, alpha=0.8)
    ax.grid(True, which="minor", axis="y", color="#E5E5E5",
            linestyle=":", linewidth=0.45, alpha=0.75)
    ax.legend(loc="best", frameon=True)
    fig.savefig(
        output / "Two_Model_Average_CRB_vs_Target_Speed.png",
        dpi=dpi, bbox_inches="tight", facecolor="white",
    )
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.speed_min < 0 or args.speed_max < args.speed_min:
        raise ValueError("Require 0 <= speed-min <= speed-max")
    if args.max_steps <= 0 or args.dpi <= 0:
        raise ValueError("--max-steps and --dpi must be positive")
    for checkpoint in (args.dsac_checkpoint, args.ra_checkpoint):
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)

    speeds = list(range(args.speed_min, args.speed_max + 1))
    args.output.mkdir(parents=True, exist_ok=True)
    speed_text = ",".join(str(speed) for speed in speeds)
    worker_args = argparse.Namespace(
        speeds=speed_text,
        max_steps=args.max_steps,
        seed=args.seed,
        dsac_checkpoint=args.dsac_checkpoint,
        ra_checkpoint=args.ra_checkpoint,
    )
    dsac_csv = args.output / "masac_csac_1212_speed_telemetry.csv"
    ra_csv = args.output / "ra_sac_model1_speed_telemetry.csv"
    if not args.reuse_telemetry or not dsac_csv.is_file():
        comparison.launch_worker(worker_args, "dsac", dsac_csv)
    if not args.reuse_telemetry or not ra_csv.is_file():
        comparison.launch_worker(worker_args, "ra", ra_csv)

    all_rows = read_csv(dsac_csv) + read_csv(ra_csv)
    summary = summarize(all_rows, speeds)
    summary_path = args.output / "two_model_average_crb_vs_speed.csv"
    write_csv(summary_path, summary)
    plot(summary, args.output, speeds, args.dpi)

    metadata = {
        "dsac_checkpoint": str(args.dsac_checkpoint.resolve()),
        "dsac_checkpoint_sha256": file_sha256(args.dsac_checkpoint),
        "ra_checkpoint": str(args.ra_checkpoint.resolve()),
        "ra_checkpoint_sha256": file_sha256(args.ra_checkpoint),
        "speeds_mps": speeds,
        "target_velocity_rule": "vx=-speed, vy=0",
        "max_steps": args.max_steps,
        "seed": args.seed,
        "evaluation_mode": "deterministic",
        "crb_proxy_definition": (
            "distance_to_target**4 / gaussian_beam_gain * 1e-15; arithmetic "
            "mean over executed post-action samples; reset-only step zero excluded"
        ),
        "crb_proxy_scale": CRB_PROXY_SCALE,
        "beam_gain_min": BEAM_GAIN_MIN,
        "beam_width_deg": BEAM_WIDTH_DEG,
        "crb_metric_note": (
            "This is the same scaled proxy used by monte_carlo_masac.py; it "
            "is not the physical angle CRB and is therefore not labeled rad^2."
        ),
        "initial_uav_state": comparison.UAV_INITIAL_STATE.tolist(),
        "initial_target_position": comparison.TARGET_INITIAL_POSITION.tolist(),
        "terminal_center": comparison.TERMINAL_CENTER.tolist(),
    }
    (args.output / "experiment_config.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Figure: {args.output / 'Two_Model_Average_CRB_vs_Target_Speed.png'}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
