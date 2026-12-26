#!/usr/bin/env python3
"""Monte Carlo validation for the best constrained MASAC checkpoint.

The default scenario distribution matches uav_ra_sac/monte_carlo_table_results.py:
the UAV, target, terminal, and initial energy are fixed, while target speed is
sampled uniformly from 0 to 15 m/s with motion along the negative x direction.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/uav_dsac_matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import antenna_config, isac_config
from masac_model import load_evaluation_agent as load_agent
from train_masac import (
    INITIAL_ENERGY,
    TARGET_INITIAL_POSITION,
    UAV_INITIAL_STATE,
    make_environment,
    set_seed,
)


DEFAULT_CHECKPOINT = Path(
    "runs/csac_C/masac_best.pt"
)
CRB_SCALE = 1e-15
FEASIBILITY_TOLERANCE = 1e-9


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--runs", type=int, default=1000)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=420)
    parser.add_argument("--speed-min", type=float, default=0.0)
    parser.add_argument("--speed-max", type=float, default=15.0)
    parser.add_argument("--vy-min", type=float, default=0.0)
    parser.add_argument("--vy-max", type=float, default=0.0)
    parser.add_argument("--crb-scale", type=float, default=CRB_SCALE)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.runs <= 0 or args.max_steps <= 0:
        raise ValueError("--runs and --max-steps must be positive")
    if args.speed_min < 0.0 or args.speed_max < args.speed_min:
        raise ValueError("Require 0 <= speed-min <= speed-max")
    if args.vy_max < args.vy_min:
        raise ValueError("Require vy-min <= vy-max")
    if args.crb_scale <= 0.0:
        raise ValueError("--crb-scale must be positive")


def output_directory(args: argparse.Namespace) -> Path:
    if args.output is not None:
        return args.output
    return args.checkpoint.parent / "monte_carlo_validation"


def checkpoint_label(checkpoint: Path) -> str:
    """Build a stable result label from the run directory name."""
    run_name = checkpoint.parent.name
    run_tokens = run_name.split("_")
    experiment_tag = next(
        (token for token in run_tokens if len(token) == 4 and token.isdigit()),
        run_name,
    )
    return f"MASAC-CSAC-{experiment_tag}-best"


def training_velocity_bounds() -> tuple[float, float]:
    vx_a = float(isac_config.get("target_vx_min", -10.0))
    vx_b = float(isac_config.get("target_vx_max", 4.0))
    return min(vx_a, vx_b), max(vx_a, vx_b)


def make_scenarios(args: argparse.Namespace) -> list[dict]:
    rng = np.random.default_rng(args.seed)
    train_vx_min, train_vx_max = training_velocity_bounds()
    train_random_vy = bool(isac_config.get("random_target_vy", False))
    train_vy_min = float(isac_config.get("target_vy_min", 0.0))
    train_vy_max = float(isac_config.get("target_vy_max", 0.0))
    train_vy_fixed = float(isac_config.get("target_vy_fixed", 0.0))
    scenarios = []
    for trial in range(args.runs):
        speed = float(rng.uniform(args.speed_min, args.speed_max))
        vx = -abs(speed) if abs(speed) >= 1e-12 else 0.0
        vy = float(rng.uniform(args.vy_min, args.vy_max))
        vy_in_training_range = (
            train_vy_min <= vy <= train_vy_max
            if train_random_vy
            else math.isclose(vy, train_vy_fixed, abs_tol=1e-12)
        )
        scenarios.append({
            "trial": trial,
            "target_speed": float(np.hypot(vx, vy)),
            "target_vx": vx,
            "target_vy": vy,
            "in_training_speed_range": int(
                train_vx_min <= vx <= train_vx_max and vy_in_training_range
            ),
        })
    return scenarios


def wrap_angle(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def body_yaw(state: np.ndarray) -> float:
    q0, q1, q2, q3 = state[9:13]
    return float(np.arctan2(
        2.0 * (q0 * q3 + q1 * q2),
        1.0 - 2.0 * (q2**2 + q3**2),
    ))


def gaussian_beam_gain(theta_reference: float, theta_beam: float) -> float:
    error = wrap_angle(theta_reference - theta_beam)
    gain_min = float(antenna_config.get("beam_gain_min", 0.01))
    sigma = max(
        np.deg2rad(float(antenna_config.get("beam_width_deg", 60.0))),
        1e-9,
    )
    return float(gain_min + (4.0 - gain_min) * np.exp(-((error / sigma) ** 2)))


def reset_environment(env, scenario: dict) -> np.ndarray:
    env.uav.init_state = UAV_INITIAL_STATE.copy()
    env.target.init_position = TARGET_INITIAL_POSITION.copy()
    state = env.reset()
    env.target.vx = float(scenario["target_vx"])
    env.target.vy = float(scenario["target_vy"])
    return env.observation_state()


def evaluate_one(
    agent,
    env,
    scenario: dict,
    max_steps: int,
    crb_scale: float,
    checkpoint: Path,
    checkpoint_training_step: int,
) -> dict:
    state = reset_environment(env, scenario)
    previous_position = np.asarray(env.uav.position, dtype=np.float64).copy()
    reward_total = 0.0
    cost_total = 0.0
    path_length = 0.0
    communication_violations = 0
    altitude_violations = 0
    hard_airspace_violations = 0
    arrival = 0
    crb_values = []
    tracking_distances = []
    beam_errors = []
    termination_reason = "time_limit"

    for step in range(1, max_steps + 1):
        action = agent.choose_action(state, deterministic=True)
        state, reward_cost, done, info = env.step(
            action,
            dt=1.0,
            target_control=True,
            vx=float(scenario["target_vx"]),
            vy=float(scenario["target_vy"]),
        )
        reward, cost = map(float, reward_cost)
        reward_total += reward
        cost_total += cost

        position = np.asarray(env.uav.position, dtype=np.float64).copy()
        target = np.asarray(env.target.position, dtype=np.float64).copy()
        path_length += float(np.linalg.norm(position - previous_position))
        previous_position = position

        theta_target = float(np.arctan2(
            target[1] - position[1], target[0] - position[0]
        ))
        theta_array = body_yaw(env.uav.state) + float(env.uav.state[14])
        beam_error = abs(wrap_angle(theta_target - theta_array))
        gain = gaussian_beam_gain(theta_target, theta_array)
        tracking_distance = float(np.linalg.norm(position - target))
        crb_values.append((tracking_distance**4) / max(gain, 1e-9) * crb_scale)
        tracking_distances.append(tracking_distance)
        beam_errors.append(np.rad2deg(beam_error))

        communication_violations += int(info.get("commun_con", 0))
        altitude_violations += int(info.get("height_con", 0))
        hard_airspace_violations += int(
            position[1] < 1500.0
            or position[1] > 3100.0
            or position[2] < 60.0
            or position[2] > 300.0
        )
        arrival = max(arrival, int(info.get("arrive_flag", 0)))
        if done:
            if arrival:
                termination_reason = "arrival"
            elif env.uav.energy <= 0.0:
                termination_reason = "energy_depleted"
            elif hard_airspace_violations:
                termination_reason = "hard_airspace"
            else:
                termination_reason = "environment_done"
            break

    steps = step
    final_distance = float(np.linalg.norm(env.uav.position - env.uav.end_point))
    final_energy = float(env.uav.energy)
    energy_used = INITIAL_ENERGY - final_energy
    method = "Single-actor constrained SAC" if agent.single_actor else checkpoint_label(checkpoint)
    if agent.switch_reward:
        method = "CSAC-A" if agent.single_actor else "CSAC-C"
    return {
        "method": method,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_training_step": checkpoint_training_step,
        **scenario,
        "steps": steps,
        "termination_reason": termination_reason,
        "average_crb_rad2": float(np.mean(crb_values)),
        "final_distance_m": final_distance,
        "mean_tracking_distance_m": float(np.mean(tracking_distances)),
        "mean_beam_error_deg": float(np.mean(beam_errors)),
        "reward": reward_total,
        "cost": cost_total,
        "communication_violation_steps": communication_violations,
        "altitude_violation_steps": altitude_violations,
        "hard_airspace_violation_steps": hard_airspace_violations,
        "arrival": arrival,
        "constraint_feasible": int(cost_total <= FEASIBILITY_TOLERANCE),
        "sensing_total": float(env.uav.sensing_total),
        "final_energy": final_energy,
        "energy_consumed": energy_used,
        "path_length_m": path_length,
        "energy_per_meter": energy_used / path_length if path_length > 1e-9 else math.nan,
    }


def finite_values(rows: list[dict], key: str) -> np.ndarray:
    values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
    return values[np.isfinite(values)]


def mean_std(rows: list[dict], key: str) -> tuple[float, float]:
    values = finite_values(rows, key)
    if values.size == 0:
        return math.nan, math.nan
    std = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
    return float(np.mean(values)), std


def format_mean_std(mean: float, std: float, scientific: bool = False) -> str:
    if not np.isfinite(mean):
        return "-"
    if scientific:
        return f"{mean:.2e} +/- {std:.2e}"
    return f"{mean:.2f} +/- {std:.2f}"


def summarize(rows: list[dict], label: str) -> dict:
    metrics = {
        "Average CRB (rad^2)": ("average_crb_rad2", True),
        "Distance (m)": ("final_distance_m", False),
        "Tracking Distance (m)": ("mean_tracking_distance_m", False),
        "Reward": ("reward", False),
        "Cost": ("cost", False),
        "Commun. Con.": ("communication_violation_steps", False),
        "Altitude Con.": ("altitude_violation_steps", False),
        "Energy per Meter": ("energy_per_meter", True),
        "Total Energy Used": ("energy_consumed", False),
        "Path Length (m)": ("path_length_m", False),
        "Sensing Total": ("sensing_total", False),
        "Beam Error (deg)": ("mean_beam_error_deg", False),
    }
    summary = {"Algorithm": label, "Trials": len(rows)}
    for display_name, (field, scientific) in metrics.items():
        mean, std = mean_std(rows, field)
        summary[display_name] = format_mean_std(mean, std, scientific)
    summary["Arrival Rate"] = f"{np.mean(finite_values(rows, 'arrival')):.3f}"
    summary["Feasible Rate"] = (
        f"{np.mean(finite_values(rows, 'constraint_feasible')):.3f}"
    )
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def latex_value(value: object) -> str:
    return str(value).replace("+/-", r"$\pm$")


def write_latex(summary: dict, path: Path) -> None:
    columns = (
        ("Algorithm", "Algorithm"),
        ("Average CRB (rad^2)", r"Average CRB (rad$^2$)"),
        ("Distance (m)", "Distance (m)"),
        ("Reward", "Reward"),
        ("Cost", "Cost"),
        ("Commun. Con.", "Commun. Con."),
        ("Altitude Con.", "Altitude Con."),
        ("Arrival Rate", "Arrival Rate"),
        ("Feasible Rate", "Feasible Rate"),
        ("Energy per Meter", "Energy/m"),
    )
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        rf"\caption{{Monte Carlo validation of {summary['Algorithm']}.}}",
        r"\label{tab:masac_mc_results}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccccc}",
        r"\hline",
        " & ".join(label for _, label in columns) + r" \\",
        r"\hline",
        " & ".join(latex_value(summary[key]) for key, _ in columns) + r" \\",
        r"\hline",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_table(summary: dict, path: Path, dpi: int) -> None:
    columns = [
        "Algorithm",
        "Average CRB (rad^2)",
        "Distance (m)",
        "Reward",
        "Cost",
        "Commun. Con.",
        "Altitude Con.",
        "Arrival Rate",
        "Feasible Rate",
        "Energy per Meter",
    ]
    labels = [
        "Algorithm", "Average CRB\n(rad$^2$)", "Distance\n(m)", "Reward",
        "Cost", "Commun.\nCon.", "Altitude\nCon.", "Arrival\nRate",
        "Feasible\nRate", "Energy/m",
    ]
    fig, ax = plt.subplots(figsize=(16.0, 3.0))
    ax.axis("off")
    ax.set_title(
        f"Monte Carlo Validation of {summary['Algorithm']}",
        fontsize=14,
        fontweight="bold",
        pad=14,
    )
    table = ax.table(
        cellText=[[summary[column] for column in columns]],
        colLabels=labels,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1.0, 1.8)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("black")
        cell.set_linewidth(0.7)
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#F2F2F2")
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    validate_args(args)
    checkpoint = args.checkpoint.resolve()
    output = output_directory(args).resolve()
    output.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    antenna_config["mode"] = "learned"
    antenna_config["rotatable"] = True
    env = make_environment()
    agent, checkpoint_training_step = load_agent(
        checkpoint, env.observation_dim, env.action_dim
    )
    scenarios = make_scenarios(args)
    write_csv(output / "mc_scenarios.csv", scenarios)

    print(f"Checkpoint: {checkpoint}")
    print(f"Checkpoint training step: {checkpoint_training_step}")
    print(f"Trials: {args.runs}, speed range: [{args.speed_min}, {args.speed_max}] m/s")
    raw_rows = []
    for index, scenario in enumerate(scenarios, start=1):
        raw_rows.append(
            evaluate_one(
                agent,
                env,
                scenario,
                args.max_steps,
                args.crb_scale,
                checkpoint,
                checkpoint_training_step,
            )
        )
        if args.progress_every > 0 and (
            index % args.progress_every == 0 or index == args.runs
        ):
            recent = raw_rows[-min(args.progress_every, len(raw_rows)):]
            arrival = np.mean([row["arrival"] for row in recent])
            feasible = np.mean([row["constraint_feasible"] for row in recent])
            print(
                f"Completed {index}/{args.runs}: "
                f"recent arrival={arrival:.1%}, feasible={feasible:.1%}"
            )

    method_label = raw_rows[0]["method"]
    summary = summarize(raw_rows, method_label)
    in_distribution = [row for row in raw_rows if row["in_training_speed_range"]]
    out_distribution = [row for row in raw_rows if not row["in_training_speed_range"]]
    distribution_summary = [summary]
    train_vx_min, train_vx_max = training_velocity_bounds()
    train_speed_min = min(abs(train_vx_min), abs(train_vx_max))
    train_speed_max = max(abs(train_vx_min), abs(train_vx_max))
    if in_distribution:
        distribution_summary.append(summarize(
            in_distribution,
            f"In-distribution [{train_speed_min:g},{train_speed_max:g}] m/s",
        ))
    if out_distribution:
        distribution_summary.append(summarize(out_distribution, "Out-of-distribution"))

    write_csv(output / "monte_carlo_raw_results.csv", raw_rows)
    write_csv(output / "monte_carlo_summary_table.csv", [summary])
    write_csv(output / "monte_carlo_distribution_summary.csv", distribution_summary)
    write_latex(summary, output / "monte_carlo_summary_table.tex")
    plot_table(summary, output / "Monte_Carlo_Summary_Table.png", args.dpi)
    metadata = {
        "checkpoint": str(checkpoint),
        "checkpoint_training_step": checkpoint_training_step,
        "runs": args.runs,
        "max_steps": args.max_steps,
        "seed": args.seed,
        "speed_min": args.speed_min,
        "speed_max": args.speed_max,
        "vy_min": args.vy_min,
        "vy_max": args.vy_max,
        "crb_scale": args.crb_scale,
        "fixed_uav_initial_state": UAV_INITIAL_STATE.tolist(),
        "fixed_target_initial_position": TARGET_INITIAL_POSITION.tolist(),
    }
    (output / "experiment_config.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print("Summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print(f"Results saved to: {output}")


if __name__ == "__main__":
    main()
