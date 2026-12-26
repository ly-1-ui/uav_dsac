#!/usr/bin/env python3
"""Evaluate a MASAC checkpoint and render its 3D tracking trajectory."""

from __future__ import annotations

import argparse
import csv
import json
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/uav_dsac_matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from config import antenna_config, isac_config, masac_config
from masac_model import load_evaluation_agent as load_agent
from train_masac import (
    TARGET_INITIAL_POSITION,
    UAV_INITIAL_STATE,
    make_environment,
    set_seed,
)


BASE_STATION = np.array([0.0, 2000.0, 30.0], dtype=np.float64)
HARD_Y_LIMITS = (1500.0, 3100.0)
HARD_Z_LIMITS = (60.0, 300.0)
SOFT_MIN_ALTITUDE = 100.0
ARRIVAL_RADIUS = 20.0
COLORS = {
    "uav": "#1565c0",
    "return": "#d1495b",
    "target": "#222222",
    "terminal": "#7b1fa2",
    "base": "#ef6c00",
    "sensing": "#2e7d32",
    "cost": "#c62828",
    "antenna": "#00897b",
}


@dataclass(frozen=True)
class Scenario:
    uav_state: np.ndarray
    target_position: np.ndarray
    target_vx: float
    target_vy: float
    source: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("runs/single_actor_csac_seed1/masac_best.pt"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Default: checkpoint directory/trajectory_vx_<velocity>",
    )
    parser.add_argument(
        "--scenario-file",
        type=Path,
        default=None,
        help="Evaluation scenario CSV; defaults beside the checkpoint",
    )
    parser.add_argument(
        "--scenario-index",
        type=int,
        default=None,
        help="Use a row from evaluation_scenarios.csv",
    )
    velocity = parser.add_mutually_exclusive_group()
    velocity.add_argument("--target-vx", type=float, default=None)
    velocity.add_argument(
        "--target-speed",
        type=float,
        default=None,
        help="Positive speed converted to a negative x velocity",
    )
    parser.add_argument("--target-vy", type=float, default=None)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=int(masac_config["max_episode_steps"]),
    )
    parser.add_argument("--seed", type=int, default=int(masac_config["seed"]))
    parser.add_argument(
        "--antenna-mode",
        choices=("learned", "fixed", "uniform"),
        default=None,
    )
    parser.add_argument("--beam-snapshots", type=int, default=10)
    parser.add_argument("--view-elev", type=float, default=27.0)
    parser.add_argument("--view-azim", type=float, default=-52.0)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "legend.fontsize": 8.5,
        "axes.unicode_minus": False,
    })


def configure_antenna(mode: str | None) -> None:
    if mode is None:
        return
    antenna_config["mode"] = mode
    antenna_config["rotatable"] = mode != "fixed"


def velocity_token(value: float) -> str:
    sign = "minus" if value < 0.0 else "plus"
    return f"{sign}{abs(value):g}".replace(".", "p")


def default_velocity() -> tuple[float, float]:
    vx =-15
    vy = float(isac_config.get("target_vy_fixed", 0.0))
    return vx, vy


def read_scenario(path: Path, index: int) -> Scenario:
    if not path.is_file():
        raise FileNotFoundError(f"Scenario file not found: {path}")
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if index < 0 or index >= len(rows):
        raise IndexError(f"scenario-index {index} is outside [0, {len(rows) - 1}]")
    row = rows[index]
    state = UAV_INITIAL_STATE.copy()
    state[:3] = [float(row["uav_x"]), float(row["uav_y"]), float(row["uav_z"])]
    state[13] = float(row.get("initial_energy", state[13]))
    target = np.array(
        [float(row["target_x"]), float(row["target_y"]), float(row["target_z"])],
        dtype=np.float64,
    )
    return Scenario(
        state,
        target,
        float(row["target_vx"]),
        float(row["target_vy"]),
        f"{path.name}[{index}]",
    )


def resolve_scenario(args: argparse.Namespace) -> Scenario:
    default_vx, default_vy = default_velocity()
    if args.scenario_index is None:
        scenario = Scenario(
            UAV_INITIAL_STATE.copy(),
            TARGET_INITIAL_POSITION.copy(),
            default_vx,
            default_vy,
            "standard initial state",
        )
    else:
        scenario_path = args.scenario_file
        if scenario_path is None:
            scenario_path = args.checkpoint.parent / "evaluation_scenarios.csv"
        scenario = read_scenario(scenario_path, args.scenario_index)

    vx = scenario.target_vx
    if args.target_speed is not None:
        if args.target_speed < 0.0:
            raise ValueError("--target-speed must be non-negative")
        vx = -args.target_speed
    elif args.target_vx is not None:
        vx = args.target_vx
    vy = scenario.target_vy if args.target_vy is None else args.target_vy
    return Scenario(
        scenario.uav_state.copy(),
        scenario.target_position.copy(),
        float(vx),
        float(vy),
        scenario.source,
    )


def resolve_output(args: argparse.Namespace, scenario: Scenario) -> Path:
    if args.output is not None:
        return args.output
    name = f"trajectory_vx_{velocity_token(scenario.target_vx)}"
    if scenario.target_vy != 0.0:
        name += f"_vy_{velocity_token(scenario.target_vy)}"
    if args.scenario_index is not None:
        name += f"_scenario_{args.scenario_index:02d}"
    return args.checkpoint.parent / name


def wrap_angle(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def unwrap_finite(values: np.ndarray) -> np.ndarray:
    """Interpolate missing initial references before unwrapping an angle trace."""
    values = np.asarray(values, dtype=np.float64).copy()
    finite = np.isfinite(values)
    if not np.any(finite):
        return np.zeros_like(values)
    if not np.all(finite):
        indices = np.arange(values.size)
        values[~finite] = np.interp(indices[~finite], indices[finite], values[finite])
    return np.unwrap(values)


def body_yaw(state: np.ndarray) -> float:
    q0, q1, q2, q3 = state[9:13]
    return float(np.arctan2(
        2.0 * (q0 * q3 + q1 * q2),
        1.0 - 2.0 * (q2**2 + q3**2),
    ))


def numeric(mapping: dict, key: str, default=0.0) -> float:
    value = mapping.get(key, default)
    return float(default if value is None else value)


def reset_environment(env, scenario: Scenario) -> np.ndarray:
    env.uav.init_state = scenario.uav_state.copy()
    env.target.init_position = scenario.target_position.copy()
    state = env.reset()
    env.target.vx = scenario.target_vx
    env.target.vy = scenario.target_vy
    return env.observation_state()


def validate_velocity(env, scenario: Scenario) -> None:
    if not env.target.vx_min <= scenario.target_vx <= env.target.vx_max:
        warnings.warn(
            f"target vx={scenario.target_vx:g} is outside the observation range "
            f"[{env.target.vx_min:g}, {env.target.vx_max:g}]"
        )
    train_min = float(isac_config.get("target_vx_min", scenario.target_vx))
    train_max = float(isac_config.get("target_vx_max", scenario.target_vx))
    if not train_min <= scenario.target_vx <= train_max:
        warnings.warn(
            f"target vx={scenario.target_vx:g} is outside the training range "
            f"[{train_min:g}, {train_max:g}]"
        )


def make_row(env, step, action, reward, cost, info, totals) -> dict:
    position = np.asarray(env.uav.position, dtype=np.float64)
    target = np.asarray(env.target.position, dtype=np.float64)
    velocity = np.asarray(env.uav.state[3:6], dtype=np.float64)
    yaw = body_yaw(env.uav.state)
    antenna_angle = float(env.uav.state[14])
    array_direction = wrap_angle(yaw + antenna_angle)
    theta_ref = numeric(env.rewards_step, "theta_ref", np.nan)
    theta_opt = numeric(info, "theta_opt", np.nan)
    array_error = (
        wrap_angle(array_direction - theta_ref) if np.isfinite(theta_ref) else np.nan
    )
    required_rate = numeric(
        info, "required_comm", env.uav.sen_rate + env.uav.video_rate
    )
    parts = env.rewards_step
    return {
        "step": int(step),
        "time_s": float(env.time_index),
        "uav_x": float(position[0]),
        "uav_y": float(position[1]),
        "uav_z": float(position[2]),
        "uav_vx": float(velocity[0]),
        "uav_vy": float(velocity[1]),
        "uav_vz": float(velocity[2]),
        "uav_speed": float(np.linalg.norm(velocity)),
        "target_x": float(target[0]),
        "target_y": float(target[1]),
        "target_z": float(target[2]),
        "target_vx": float(env.target.vx),
        "target_vy": float(env.target.vy),
        "distance_to_target": float(np.linalg.norm(position - target)),
        "distance_to_terminal": float(np.linalg.norm(position - env.uav.end_point)),
        "energy_remaining": float(env.uav.energy),
        "sensing_total": float(env.uav.sensing_total),
        "communication_total": float(env.uav.communication_total),
        "communication_rate": float(env.uav.com_rate),
        "sensing_rate": float(env.uav.sen_rate),
        "required_communication_rate": required_rate,
        "communication_margin": float(env.uav.com_rate - required_rate),
        "resource_allocation_rho": float(env.uav.pho),
        "body_yaw_rad": yaw,
        "antenna_angle_rad": antenna_angle,
        "antenna_rate_rad_s": float(env.uav.state[15]),
        "array_direction_rad": array_direction,
        "theta_opt_rad": theta_opt,
        "theta_ref_rad": theta_ref,
        "array_angle_error_rad": array_error,
        "action_u1": float(action[0]),
        "action_u2": float(action[1]),
        "action_u3": float(action[2]),
        "action_yaw": float(action[3]),
        "action_antenna": float(action[4]),
        "task_reward": float(reward),
        "cost": float(cost),
        "reward_sensing": numeric(parts, "r_rate"),
        "reward_guidance": numeric(parts, "r_guide"),
        "reward_antenna": numeric(parts, "r_phi"),
        "reward_arrival": numeric(parts, "r_arrive"),
        "reward_smoothness": (
            numeric(parts, "r_return_slow")
            + numeric(parts, "r_energy_save")
            + numeric(parts, "r_yaw_smooth")
        ),
        "cost_safety": numeric(parts, "c_bound"),
        "cost_communication": numeric(parts, "c_rate"),
        "cost_antenna": numeric(parts, "c_phi"),
        "cost_energy": numeric(parts, "c_arrive"),
        "cumulative_task_reward": float(totals["reward"]),
        "cumulative_scaled_reward": float(totals["scaled_reward"]),
        "cumulative_cost": float(totals["cost"]),
        "cumulative_scaled_cost": float(totals["scaled_cost"]),
        "return_phase": int(bool(info.get("return_phase", env.return_phase))),
        "communication_violation": int(info.get("commun_con", 0)),
        "soft_altitude_violation": int(info.get("height_con", 0)),
        "hard_y_violation": int(
            position[1] < HARD_Y_LIMITS[0] or position[1] > HARD_Y_LIMITS[1]
        ),
        "hard_z_violation": int(
            position[2] < HARD_Z_LIMITS[0] or position[2] > HARD_Z_LIMITS[1]
        ),
        "arrival": int(info.get("arrive_flag", 0)),
    }


def termination_reason(env, info, done, reached_limit) -> str:
    if int(info.get("arrive_flag", 0)):
        return "arrival"
    if env.uav.energy <= 0.0:
        return "energy_depleted"
    if not HARD_Y_LIMITS[0] <= float(env.uav.position[1]) <= HARD_Y_LIMITS[1]:
        return "y_boundary"
    if not HARD_Z_LIMITS[0] <= float(env.uav.position[2]) <= HARD_Z_LIMITS[1]:
        return "z_boundary"
    if reached_limit:
        return "time_limit"
    return "environment_done" if done else "running"


def evaluate(agent, env, scenario: Scenario, max_steps: int):
    state = reset_environment(env, scenario)
    validate_velocity(env, scenario)
    totals = {"reward": 0.0, "scaled_reward": 0.0, "cost": 0.0, "scaled_cost": 0.0}
    zero_action = np.zeros(env.action_dim, dtype=np.float64)
    rows = [make_row(env, 0, zero_action, 0.0, 0.0, {}, totals)]
    final_info = {}
    done = False

    for step in range(1, max_steps + 1):
        action = agent.choose_action(state, deterministic=True)
        state, reward_cost, done, final_info = env.step(action)
        reward, cost = map(float, reward_cost)
        totals["reward"] += reward
        totals["scaled_reward"] += reward / float(masac_config["reward_scale"])
        totals["cost"] += cost
        totals["scaled_cost"] += cost / float(masac_config["cost_scale"])
        rows.append(make_row(env, step, action, reward, cost, final_info, totals))
        if done:
            break

    reached_limit = len(rows) - 1 >= max_steps and not done
    return rows, termination_reason(env, final_info, done, reached_limit)


def column(rows, name, start=0):
    return np.asarray([row[name] for row in rows[start:]], dtype=np.float64)


def xyz(rows, prefix):
    return np.column_stack((
        column(rows, f"{prefix}_x"),
        column(rows, f"{prefix}_y"),
        column(rows, f"{prefix}_z"),
    ))


def save_figure(fig, output: Path, stem: str, dpi: int) -> None:
    fig.savefig(output / f"{stem}.png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_phase_path(ax, rows, uav, dimensions=3):
    return_indices = np.flatnonzero(column(rows, "return_phase") > 0)
    split = int(return_indices[0]) if return_indices.size else None
    draw = (lambda values: values.T) if dimensions == 3 else (lambda values: values[:, :2].T)
    if split is None:
        ax.plot(*draw(uav), color=COLORS["uav"], linewidth=2.4, label="UAV trajectory")
        return
    ax.plot(*draw(uav[:split + 1]), color=COLORS["uav"], linewidth=2.4,
            label="Tracking phase")
    ax.plot(*draw(uav[split:]), color=COLORS["return"], linewidth=2.4,
            label="Return phase")


def plot_trajectory_3d(rows, env, output, args, training_step, reason):
    uav, target = xyz(rows, "uav"), xyz(rows, "target")
    terminal = np.asarray(env.uav.end_point, dtype=np.float64)
    all_points = np.vstack((uav, target, terminal, BASE_STATION))
    spans = np.ptp(all_points, axis=0)
    padding = np.maximum(0.05 * spans, [50.0, 50.0, 15.0])
    lower, upper = np.min(all_points, axis=0) - padding, np.max(all_points, axis=0) + padding
    lower[2] = max(0.0, lower[2])

    fig = plt.figure(figsize=(11.0, 8.0), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    plot_phase_path(ax, rows, uav, dimensions=3)
    ax.plot(*target.T, color=COLORS["target"], linestyle="--", linewidth=1.8,
            label="Moving target")
    ax.scatter(*uav[0], color="black", marker="o", s=48, label="UAV start")
    ax.scatter(*uav[-1], color=COLORS["return"], marker="D", s=42, label="UAV final")
    ax.scatter(*target[0], color=COLORS["target"], marker="X", s=60, label="Target start")
    ax.scatter(*terminal, color=COLORS["terminal"], marker="*", s=140, label="Terminal")
    ax.scatter(*BASE_STATION, color=COLORS["base"], marker="^", s=90,
               edgecolor="black", linewidth=0.4, label="Base station")

    count = min(max(0, args.beam_snapshots), len(rows))
    if count:
        indices = np.unique(np.linspace(0, len(rows) - 1, count, dtype=int))
        beam_length = min(150.0, 0.12 * max(spans[0], spans[1]))
        directions = column(rows, "array_direction_rad")
        for index in indices:
            ax.quiver(
                *uav[index],
                beam_length * np.cos(directions[index]),
                beam_length * np.sin(directions[index]),
                0.0,
                color=COLORS["antenna"],
                alpha=0.65,
                linewidth=1.0,
                arrow_length_ratio=0.14,
            )

    ax.set_xlim(lower[0], upper[0])
    ax.set_ylim(lower[1], upper[1])
    ax.set_zlim(lower[2], upper[2])
    ax.set_box_aspect(np.maximum(upper - lower, 1.0))
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.view_init(elev=args.view_elev, azim=args.view_azim)
    ax.zaxis.set_major_locator(MaxNLocator(5))
    checkpoint = "unknown" if training_step is None else f"{training_step:,}"
    ax.set_title(
        f"MASAC UAV Trajectory | checkpoint {checkpoint}\n"
        f"target velocity=({rows[0]['target_vx']:g}, {rows[0]['target_vy']:g}) m/s | "
        f"outcome={reason.replace('_', ' ')}"
    )
    handles, labels = ax.get_legend_handles_labels()
    if count:
        handles.append(Line2D([0], [0], color=COLORS["antenna"], label="Beam snapshots"))
        labels.append("Beam snapshots")
    ax.legend(handles, labels, loc="upper left", ncol=2)
    save_figure(fig, output, "trajectory_3d", args.dpi)


def shade_return_phase(ax, rows):
    indices = np.flatnonzero(column(rows, "return_phase") > 0)
    if indices.size:
        start = rows[int(indices[0])]["time_s"]
        ax.axvspan(start, rows[-1]["time_s"], color=COLORS["return"], alpha=0.07)
        ax.axvline(start, color=COLORS["return"], linestyle="--", linewidth=1.0)


def plot_overview(rows, env, output, args):
    time = column(rows, "time_s")
    uav, target = xyz(rows, "uav"), xyz(rows, "target")
    terminal = np.asarray(env.uav.end_point, dtype=np.float64)
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2), constrained_layout=True)
    map_ax, distance_ax, energy_ax, motion_ax = axes.flat

    plot_phase_path(map_ax, rows, uav, dimensions=2)
    map_ax.plot(target[:, 0], target[:, 1], color=COLORS["target"], linestyle="--",
                label="Moving target")
    map_ax.scatter(*uav[0, :2], color="black", s=35, label="UAV start")
    map_ax.scatter(*uav[-1, :2], color=COLORS["return"], marker="D", s=32,
                   label="UAV final")
    map_ax.scatter(*target[0, :2], color=COLORS["target"], marker="X", s=45,
                   label="Target start")
    map_ax.scatter(*terminal[:2], color=COLORS["terminal"], marker="*", s=100,
                   label="Terminal")
    map_ax.scatter(*BASE_STATION[:2], color=COLORS["base"], marker="^", s=60,
                   label="Base station")
    map_ax.set_aspect("equal", adjustable="datalim")
    map_ax.set_xlabel("x (m)")
    map_ax.set_ylabel("y (m)")
    map_ax.set_title("Top-down trajectory")
    map_ax.legend(ncol=2)

    distance_ax.plot(time, column(rows, "distance_to_target"), label="Target distance")
    distance_ax.plot(time, column(rows, "distance_to_terminal"), label="Terminal distance")
    distance_ax.axhline(ARRIVAL_RADIUS, color=COLORS["terminal"], linestyle=":",
                       label="Arrival radius")
    distance_ax.set_ylabel("Distance (m)")
    distance_ax.set_title("Tracking and return distances")
    distance_ax.legend()

    energy_ax.plot(time, column(rows, "energy_remaining"), color=COLORS["base"],
                   label="Remaining energy")
    sensing_ax = energy_ax.twinx()
    sensing_ax.plot(time, column(rows, "sensing_total"), color=COLORS["sensing"],
                    label="Cumulative sensing")
    energy_ax.axhline(float(isac_config.get("return_energy_margin", 15.0)),
                      color=COLORS["return"], linestyle=":", label="Return reserve")
    energy_ax.set_ylabel("Energy")
    sensing_ax.set_ylabel("Cumulative sensing", color=COLORS["sensing"])
    energy_ax.set_title("Energy and sensing performance")
    lines = energy_ax.lines + sensing_ax.lines
    energy_ax.legend(lines, [line.get_label() for line in lines])

    motion_ax.plot(time, column(rows, "uav_speed"), color=COLORS["uav"], label="Speed")
    altitude_ax = motion_ax.twinx()
    altitude_ax.plot(time, column(rows, "uav_z"), color=COLORS["antenna"], label="Altitude")
    altitude_ax.axhline(SOFT_MIN_ALTITUDE, color=COLORS["cost"], linestyle=":",
                        label="Soft altitude limit")
    motion_ax.set_ylabel("Speed (m/s)")
    altitude_ax.set_ylabel("Altitude (m)", color=COLORS["antenna"])
    motion_ax.set_title("Flight motion")
    lines = motion_ax.lines + altitude_ax.lines
    motion_ax.legend(lines, [line.get_label() for line in lines])

    for ax in (distance_ax, energy_ax, motion_ax):
        shade_return_phase(ax, rows)
        ax.set_xlabel("Time (s)")
    for ax in axes.flat:
        ax.grid(True, linestyle="--", alpha=0.35)
    save_figure(fig, output, "trajectory_overview", args.dpi)


def plot_rates(rows, output, args):
    time = column(rows, "time_s", start=1)
    rc = column(rows, "communication_rate", start=1)
    rr = column(rows, "sensing_rate", start=1)
    required = column(rows, "required_communication_rate", start=1)
    rho = column(rows, "resource_allocation_rho", start=1)
    violation = column(rows, "communication_violation", start=1) > 0
    fig, (rate_ax, rho_ax) = plt.subplots(2, 1, figsize=(9.5, 7.0), sharex=True,
                                         constrained_layout=True)
    rate_ax.plot(time, rc, color=COLORS["uav"], label="Communication rate $R_c$")
    rate_ax.plot(time, required, color=COLORS["cost"], linestyle="--",
                 label="Required rate $R_r + R_v$")
    rate_ax.plot(time, rr, color=COLORS["sensing"], label="Sensing rate $R_r$")
    rate_ax.fill_between(time, rc, required, where=violation, color=COLORS["cost"],
                         alpha=0.18, label="Communication violation")
    rate_ax.set_ylabel("Rate")
    rate_ax.set_title("Communication and sensing rates")
    rate_ax.legend(ncol=2)

    rho_ax.plot(time, rho, color=COLORS["antenna"], linewidth=1.8)
    rho_ax.fill_between(time, 0.0, rho, color=COLORS["antenna"], alpha=0.12)
    rho_ax.set_ylim(-0.02, 1.02)
    rho_ax.set_xlabel("Time (s)")
    rho_ax.set_ylabel("Sensing allocation rho")
    rho_ax.set_title("ISAC resource allocation")
    for ax in (rate_ax, rho_ax):
        shade_return_phase(ax, rows)
        ax.grid(True, linestyle="--", alpha=0.35)
    save_figure(fig, output, "rates_and_allocation", args.dpi)


def plot_antenna(rows, output, args):
    time = column(rows, "time_s")
    degrees = 180.0 / np.pi
    yaw = unwrap_finite(column(rows, "body_yaw_rad")) * degrees
    antenna = unwrap_finite(column(rows, "antenna_angle_rad")) * degrees
    array = unwrap_finite(column(rows, "array_direction_rad")) * degrees
    reference = unwrap_finite(column(rows, "theta_ref_rad")) * degrees
    error = column(rows, "array_angle_error_rad") * degrees
    antenna_rate = column(rows, "antenna_rate_rad_s") * degrees

    fig, (angle_ax, error_ax) = plt.subplots(2, 1, figsize=(9.5, 7.2), sharex=True,
                                             constrained_layout=True)
    angle_ax.plot(time, yaw, label="Body yaw")
    angle_ax.plot(time, antenna, label="Relative antenna angle")
    angle_ax.plot(time, array, color=COLORS["antenna"], linewidth=1.8,
                  label="Array direction")
    angle_ax.plot(time, reference, color=COLORS["target"], linestyle="--",
                  label="Reference direction")
    angle_ax.set_ylabel("Angle (deg)")
    angle_ax.set_title("Body-antenna angular decoupling")
    angle_ax.legend(ncol=2)

    error_ax.plot(time, error, color=COLORS["cost"], label="Array tracking error")
    rate_ax = error_ax.twinx()
    rate_ax.plot(time, antenna_rate, color=COLORS["antenna"], alpha=0.75,
                 label="Antenna angular rate")
    error_ax.axhline(0.0, color="black", linewidth=0.8)
    error_ax.set_xlabel("Time (s)")
    error_ax.set_ylabel("Tracking error (deg)")
    rate_ax.set_ylabel("Angular rate (deg/s)", color=COLORS["antenna"])
    error_ax.set_title("Beam tracking accuracy")
    lines = error_ax.lines + rate_ax.lines
    lines = [line for line in lines if not line.get_label().startswith("_")]
    error_ax.legend(lines, [line.get_label() for line in lines])
    for ax in (angle_ax, error_ax):
        shade_return_phase(ax, rows)
        ax.grid(True, linestyle="--", alpha=0.35)
    save_figure(fig, output, "antenna_tracking", args.dpi)


def plot_reward_cost(rows, output, args):
    time = column(rows, "time_s")
    sample_time = column(rows, "time_s", start=1)
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.0), constrained_layout=True)
    cumulative_reward_ax, cumulative_cost_ax, reward_ax, cost_ax = axes.flat

    cumulative_reward_ax.plot(time, column(rows, "cumulative_task_reward"),
                              color=COLORS["uav"], linewidth=2.0)
    cumulative_reward_ax.set_ylabel("Cumulative reward")
    cumulative_reward_ax.set_title("Task reward")
    cumulative_cost_ax.plot(time, column(rows, "cumulative_cost"),
                            color=COLORS["cost"], linewidth=2.0)
    cumulative_cost_ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
    cumulative_cost_ax.set_ylabel("Cumulative cost")
    cumulative_cost_ax.set_title("Constraint cost")

    reward_components = (
        ("reward_sensing", "Sensing"),
        ("reward_guidance", "Guidance"),
        ("reward_antenna", "Antenna"),
        ("reward_arrival", "Arrival"),
        ("reward_smoothness", "Smoothness/energy"),
    )
    for field, label in reward_components:
        reward_ax.plot(sample_time, column(rows, field, start=1), label=label, alpha=0.85)
    reward_ax.set_yscale("symlog", linthresh=1.0)
    reward_ax.set_ylabel("Step reward")
    reward_ax.set_title("Reward components")
    reward_ax.legend(ncol=2)

    cost_components = (
        ("cost_safety", "Safety"),
        ("cost_communication", "Communication"),
        ("cost_antenna", "Antenna"),
        ("cost_energy", "Energy"),
    )
    for field, label in cost_components:
        cost_ax.plot(sample_time, column(rows, field, start=1), label=label, alpha=0.85)
    if np.allclose(column(rows, "cumulative_cost"), 0.0):
        cumulative_cost_ax.text(
            0.5, 0.55, "No constraint cost", transform=cumulative_cost_ax.transAxes,
            ha="center", va="center", color=COLORS["cost"], fontsize=11,
        )
        cost_ax.text(
            0.5, 0.55, "All cost components are zero", transform=cost_ax.transAxes,
            ha="center", va="center", color=COLORS["cost"], fontsize=11,
        )
    cost_ax.set_ylabel("Step cost")
    cost_ax.set_title("Cost components")
    cost_ax.legend(ncol=2)

    for ax in axes.flat:
        shade_return_phase(ax, rows)
        ax.set_xlabel("Time (s)")
        ax.grid(True, linestyle="--", alpha=0.35)
    save_figure(fig, output, "reward_cost_episode", args.dpi)


def export_results(rows, scenario, checkpoint, training_step, reason, output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "trajectory.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    uav = xyz(rows, "uav")
    samples = rows[1:]
    component_cost = {
        name: float(sum(row[field] for row in samples))
        for name, field in (
            ("safety", "cost_safety"),
            ("communication", "cost_communication"),
            ("antenna", "cost_antenna"),
            ("energy", "cost_energy"),
        )
    }
    total_cost = float(rows[-1]["cumulative_cost"])
    summary = {
        "schema_version": 4,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_training_step": training_step,
        "scenario_source": scenario.source,
        "initial_state": {
            "uav_position_m": scenario.uav_state[:3].tolist(),
            "initial_energy": float(scenario.uav_state[13]),
            "target_position_m": scenario.target_position.tolist(),
            "target_velocity_mps": [scenario.target_vx, scenario.target_vy],
        },
        "antenna_mode": str(antenna_config.get("mode", "learned")),
        "outcome": {
            "termination_reason": reason,
            "arrival": bool(max(row["arrival"] for row in rows)),
            "constraint_feasible": bool(total_cost <= 1e-9),
            "steps": len(samples),
            "simulation_time_s": float(rows[-1]["time_s"]),
        },
        "performance": {
            "task_return": float(rows[-1]["cumulative_task_reward"]),
            "scaled_task_return": float(rows[-1]["cumulative_scaled_reward"]),
            "cost_return": total_cost,
            "scaled_cost_return": float(rows[-1]["cumulative_scaled_cost"]),
            "cost_components": component_cost,
            "sensing_total": float(rows[-1]["sensing_total"]),
            "remaining_energy": float(rows[-1]["energy_remaining"]),
            "final_terminal_distance_m": float(rows[-1]["distance_to_terminal"]),
            "final_target_distance_m": float(rows[-1]["distance_to_target"]),
        },
        "trajectory": {
            "path_length_m": float(np.linalg.norm(np.diff(uav, axis=0), axis=1).sum()),
            "minimum_altitude_m": float(np.min(uav[:, 2])),
            "maximum_altitude_m": float(np.max(uav[:, 2])),
            "maximum_speed_mps": float(np.max(column(rows, "uav_speed"))),
        },
        "violations": {
            key: int(sum(row[key] for row in samples))
            for key in (
                "communication_violation",
                "soft_altitude_violation",
                "hard_y_violation",
                "hard_z_violation",
            )
        },
    }
    with (output / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=True)
    return summary


def validate_args(args):
    if args.max_steps <= 0:
        raise ValueError("--max-steps must be positive")
    if args.beam_snapshots < 0:
        raise ValueError("--beam-snapshots must be non-negative")
    if args.dpi <= 0:
        raise ValueError("--dpi must be positive")


def main() -> None:
    args = parse_args()
    validate_args(args)
    configure_style()
    configure_antenna(args.antenna_mode)
    set_seed(args.seed)
    scenario = resolve_scenario(args)
    output = resolve_output(args, scenario)

    env = make_environment()
    agent, training_step = load_agent(
        args.checkpoint,
        state_dim=env.observation_dim,
        action_dim=env.action_dim,
    )
    rows, reason = evaluate(agent, env, scenario, args.max_steps)
    summary = export_results(
        rows, scenario, args.checkpoint, training_step, reason, output
    )
    plot_trajectory_3d(rows, env, output, args, training_step, reason)

    print(json.dumps(summary, indent=2, ensure_ascii=True))
    print(f"Saved 3D trajectory PNG to: {(output / 'trajectory_3d.png').resolve()}")


if __name__ == "__main__":
    main()
