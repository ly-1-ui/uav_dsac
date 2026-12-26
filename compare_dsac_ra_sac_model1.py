#!/usr/bin/env python3
"""Compare the best MASAC-CSAC checkpoint with uav_ra_sac/SAC_model1.

The two projects have modules with the same names.  Evaluation therefore runs
in isolated worker processes and writes one common telemetry schema before any
figures are produced.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
RA_ROOT = Path("/home/cly/uav_ra_sac")
DEFAULT_RUN = HERE / "runs/masac_csac_critic_1212_20261212_164944"
DEFAULT_DSAC_CHECKPOINT = DEFAULT_RUN / "masac_best.pt"
DEFAULT_RA_CHECKPOINT = RA_ROOT / "SAC_model1/actor_best.pth"
DEFAULT_OUTPUT = DEFAULT_RUN / "comparison_with_ra_sac_model1"

INITIAL_ENERGY = 80.0
UAV_INITIAL_STATE = np.array(
    [500.0, 2600.0, 200.0, 0.0, 0.0, 0.0, 0.0, 0.0,
     0.0, 0.0, 0.0, 0.0, 1.0, INITIAL_ENERGY, 0.0, 0.0],
    dtype=np.float64,
)
TARGET_INITIAL_POSITION = np.array([500.0, 3000.0, 100.0], dtype=np.float64)
TERMINAL_CENTER = np.array([0.0, 2600.0, 200.0], dtype=np.float64)
BASE_STATION = np.array([0.0, 2000.0, 30.0], dtype=np.float64)
SAFE_Y = (1500.0, 3100.0)
SAFE_Z = (60.0, 300.0)
SOFT_MIN_ALTITUDE = 100.0
TERMINAL_RADIUS = 20.0

# Physical angle-CRB constants used by the RA Figure 3 implementation.
ARRAY_ELEMENTS = 4
BANDWIDTH_HZ = 10e6
CARRIER_HZ = 28e9
TOTAL_POWER_W = 1.0
RADAR_BLOCKS = 1000
RADAR_CROSS_SECTION = 2.0
NOISE_POWER = 1.38e-23 * 290.0 * BANDWIDTH_HZ
WAVELENGTH = 3e8 / CARRIER_HZ

METHODS = {
    "dsac": {
        "label": "MASAC-CSAC (DSAC best)",
        "short": "MASAC-CSAC",
        "color": "#D55E00",
        "style": "-",
    },
    "ra": {
        "label": "SAC_model1 (RA-SAC)",
        "short": "SAC_model1",
        "color": "#0072B2",
        "style": "--",
    },
}

# Trajectory/key-state evaluation uses SAC_model1, while convergence is read
# from the user-selected RA training run.  Keep the labels independent so the
# resulting figures cannot imply that both artifacts came from one checkpoint.
CONVERGENCE_METHODS = {
    "dsac": METHODS["dsac"],
    "ra": {
        "label": "sac_model_ra (RA-SAC)",
        "short": "sac_model_ra",
        "color": METHODS["ra"]["color"],
        "style": METHODS["ra"]["style"],
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dsac-checkpoint", type=Path, default=DEFAULT_DSAC_CHECKPOINT)
    parser.add_argument("--ra-checkpoint", type=Path, default=DEFAULT_RA_CHECKPOINT)
    parser.add_argument("--dsac-metrics", type=Path,
                        default=DEFAULT_RUN / "training_metrics.csv")
    parser.add_argument(
        "--ra-convergence-dir", "--ra-model-dir",
        dest="ra_convergence_dir", type=Path,
        default=RA_ROOT / "sac_model_ra",
        help="Directory containing the RA reward/cost convergence NPY files",
    )
    parser.add_argument("--speeds", default="5,10,15")
    parser.add_argument("--key-state-speed", type=float, default=10.0)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smooth-window", type=int, default=50)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--reuse-telemetry", action="store_true")
    parser.add_argument("--worker", choices=("dsac", "ra"), default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, default=None,
                        help=argparse.SUPPRESS)
    return parser.parse_args()


def parse_speeds(text: str) -> list[float]:
    speeds = [float(item.strip()) for item in text.split(",") if item.strip()]
    if not speeds or any(not np.isfinite(value) or value < 0.0 for value in speeds):
        raise ValueError("--speeds must contain nonnegative finite numbers")
    if len(set(speeds)) != len(speeds):
        raise ValueError("--speeds must not contain duplicates")
    return speeds


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wrap_angle(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def body_yaw(state: np.ndarray) -> float:
    q0, q1, q2, q3 = state[9:13]
    return float(np.arctan2(
        2.0 * (q0 * q3 + q1 * q2),
        1.0 - 2.0 * (q2**2 + q3**2),
    ))


def beam_gain(theta_reference: float, theta_beam: float,
              gain_min: float, beam_width_deg: float) -> float:
    error = wrap_angle(theta_reference - theta_beam)
    sigma = max(np.deg2rad(beam_width_deg), 1e-9)
    return float(gain_min + (ARRAY_ELEMENTS - gain_min) * np.exp(-(error / sigma) ** 2))


def physical_angle_crb(position: np.ndarray, target: np.ndarray,
                       array_angle: float, sensing_gain: float) -> float:
    theta_target = float(np.arctan2(target[1] - position[1], target[0] - position[0]))
    relative_angle = wrap_angle(theta_target - array_angle)
    indices = np.arange(ARRAY_ELEMENTS, dtype=float) - (ARRAY_ELEMENTS - 1.0) / 2.0
    derivative = max(float(np.sum((np.pi * indices * np.cos(relative_angle)) ** 2)), 1e-12)
    distance = max(float(np.linalg.norm(position - target)), 1.0)
    reflection_power = (
        RADAR_CROSS_SECTION * WAVELENGTH**2 /
        ((4.0 * np.pi) ** 3 * distance**4)
    )
    denominator = (
        2.0 * RADAR_BLOCKS * reflection_power * TOTAL_POWER_W *
        derivative * max(sensing_gain, 1e-12)
    )
    return float(NOISE_POWER / max(denominator, 1e-300))


def telemetry_row(env, method_key: str, speed: float, step: int,
                  reward: float, cost: float, info: dict,
                  gain_min: float, beam_width_deg: float) -> dict:
    position = np.asarray(env.uav.position, dtype=np.float64)
    target = np.asarray(env.target.position, dtype=np.float64)
    yaw = body_yaw(np.asarray(env.uav.state))
    antenna_angle = float(env.uav.state[14])
    array_angle = yaw + antenna_angle
    theta_target = float(np.arctan2(target[1] - position[1], target[0] - position[0]))
    gain = beam_gain(theta_target, array_angle, gain_min, beam_width_deg)
    sensing_rate = float(env.uav.sen_rate)
    communication_rate = float(env.uav.com_rate)
    required_rate = float(info.get("required_comm", sensing_rate + env.uav.video_rate))
    altitude = float(position[2])
    return {
        "method_key": method_key,
        "algorithm": METHODS[method_key]["label"],
        "target_speed_mps": speed,
        "target_vx": -speed,
        "target_vy": 0.0,
        "step": step,
        "time_s": float(env.time_index),
        "uav_x": float(position[0]),
        "uav_y": float(position[1]),
        "uav_z": altitude,
        "target_x": float(target[0]),
        "target_y": float(target[1]),
        "target_z": float(target[2]),
        "distance_to_target_m": float(np.linalg.norm(position - target)),
        "distance_to_terminal_m": float(np.linalg.norm(position - TERMINAL_CENTER)),
        "remaining_energy": float(env.uav.energy),
        "sensing_total": float(env.uav.sensing_total),
        "communication_rate": communication_rate,
        "sensing_rate": sensing_rate,
        "required_communication_rate": required_rate,
        "communication_margin": communication_rate - required_rate,
        "altitude_margin": altitude - SOFT_MIN_ALTITUDE,
        "resource_allocation_rho": float(env.uav.pho),
        "body_yaw_rad": yaw,
        "antenna_angle_rad": antenna_angle,
        "array_direction_rad": wrap_angle(array_angle),
        "angle_crb_rad2": physical_angle_crb(position, target, array_angle, gain),
        "reward": reward,
        "cost": cost,
        "communication_violation": int(info.get("commun_con", 0)),
        "altitude_violation": int(info.get("height_con", 0)),
        "hard_airspace_violation": int(
            not SAFE_Y[0] <= position[1] <= SAFE_Y[1]
            or not SAFE_Z[0] <= position[2] <= SAFE_Z[1]
        ),
        "arrival": int(info.get("arrive_flag", 0)),
    }


def evaluate_speeds(agent, make_env, antenna_config: dict, method_key: str,
                    speeds: list[float], max_steps: int, seed: int) -> list[dict]:
    rows: list[dict] = []
    gain_min = float(antenna_config.get("beam_gain_min", 0.01))
    beam_width = float(antenna_config.get("beam_width_deg", 60.0))
    for speed in speeds:
        random.seed(seed)
        np.random.seed(seed)
        try:
            import torch
            torch.manual_seed(seed)
        except ImportError:
            pass
        env = make_env()
        state = env.reset()
        env.target.vx = -speed
        env.target.vy = 0.0
        state = env.observation_state()
        rows.append(telemetry_row(
            env, method_key, speed, 0, 0.0, 0.0, {}, gain_min, beam_width
        ))
        for step in range(1, max_steps + 1):
            action = agent.choose_action(state, deterministic=True)
            state, reward_cost, done, info = env.step(
                action, dt=1.0, target_control=True, vx=-speed, vy=0.0
            )
            rows.append(telemetry_row(
                env, method_key, speed, step, float(reward_cost[0]),
                float(reward_cost[1]), info, gain_min, beam_width
            ))
            if done:
                break
        final = rows[-1]
        print(
            f"{METHODS[method_key]['short']} speed={speed:g}: "
            f"steps={final['step']}, arrival={final['arrival']}, "
            f"distance={final['distance_to_terminal_m']:.2f} m"
        )
    return rows


def prepare_ra_imports() -> None:
    ra = RA_ROOT.resolve()
    here = HERE.resolve()
    sys.path = [str(ra)] + [
        item for item in sys.path
        if item and Path(item).resolve() not in (ra, here)
    ]
    # The legacy RA config parses process arguments at import time.
    sys.argv = sys.argv[:1]
    os.chdir(ra)


def run_ra_worker(args: argparse.Namespace, speeds: list[float]) -> None:
    prepare_ra_imports()
    import torch
    from config import antenna_config
    from env import Environment
    import sac_model1
    from sac_model1 import SAC, device

    antenna_config["mode"] = "learned"
    antenna_config["rotatable"] = True
    sac_model1.args.capacity = 512
    agent = SAC(29, 5)
    try:
        state_dict = torch.load(args.ra_checkpoint, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(args.ra_checkpoint, map_location=device)
    agent.actor.load_state_dict(state_dict)
    agent.actor.eval()

    def make_env():
        return Environment(
            UAV_INITIAL_STATE.copy(), TARGET_INITIAL_POSITION.copy(),
            TERMINAL_CENTER.copy(), INITIAL_ENERGY, time_slot=1.0,
        )

    write_csv(args.worker_output, evaluate_speeds(
        agent, make_env, antenna_config, "ra", speeds, args.max_steps, args.seed
    ))


def run_dsac_worker(args: argparse.Namespace, speeds: list[float]) -> None:
    import torch
    from config import antenna_config
    from masac_model import load_evaluation_agent
    from train_masac import make_environment

    antenna_config["mode"] = "learned"
    antenna_config["rotatable"] = True
    env = make_environment()
    agent, _ = load_evaluation_agent(args.dsac_checkpoint, env.observation_dim, env.action_dim)
    torch.set_grad_enabled(False)
    write_csv(args.worker_output, evaluate_speeds(
        agent, make_environment, antenna_config, "dsac", speeds,
        args.max_steps, args.seed
    ))


def run_worker(args: argparse.Namespace, speeds: list[float]) -> None:
    if args.worker_output is None:
        raise ValueError("Worker mode requires --worker-output")
    if args.worker == "ra":
        run_ra_worker(args, speeds)
    else:
        run_dsac_worker(args, speeds)


def launch_worker(args: argparse.Namespace, worker: str, output: Path) -> None:
    command = [
        sys.executable, str(Path(__file__).resolve()),
        "--worker", worker,
        "--worker-output", str(output),
        "--speeds", args.speeds,
        "--max-steps", str(args.max_steps),
        "--seed", str(args.seed),
        "--dsac-checkpoint", str(args.dsac_checkpoint.resolve()),
        "--ra-checkpoint", str(args.ra_checkpoint.resolve()),
    ]
    environment = dict(os.environ)
    environment.setdefault("CUDA_VISIBLE_DEVICES", "")
    subprocess.run(command, cwd=HERE, env=environment, check=True)


def number(row: dict, field: str) -> float:
    return float(row[field])


def rows_for(rows: list[dict], method_key: str, speed: float) -> list[dict]:
    selected = [
        row for row in rows
        if row["method_key"] == method_key
        and math.isclose(number(row, "target_speed_mps"), speed, abs_tol=1e-9)
    ]
    return sorted(selected, key=lambda row: number(row, "step"))


def xyz(rows: list[dict], prefix: str) -> np.ndarray:
    return np.asarray([
        [number(row, f"{prefix}_x"), number(row, f"{prefix}_y"),
         number(row, f"{prefix}_z")]
        for row in rows
    ], dtype=np.float64)


def values(rows: list[dict], field: str) -> np.ndarray:
    return np.asarray([number(row, field) for row in rows], dtype=np.float64)


def draw_safety_box(ax, xlim: tuple[float, float]) -> None:
    xmin, xmax = xlim
    y0, y1 = SAFE_Y
    z0, z1 = SAFE_Z
    corners = [
        (xmin, y0, z0), (xmax, y0, z0), (xmax, y1, z0), (xmin, y1, z0),
        (xmin, y0, z1), (xmax, y0, z1), (xmax, y1, z1), (xmin, y1, z1),
    ]
    for start, end in (
        (0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6),
        (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7),
    ):
        a, b = corners[start], corners[end]
        ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]],
                color="#8c8c8c", linestyle=":", linewidth=0.65, alpha=0.55)


def draw_terminal(ax) -> None:
    u = np.linspace(0, 2 * np.pi, 20)
    v = np.linspace(0, np.pi, 10)
    x = TERMINAL_CENTER[0] + TERMINAL_RADIUS * np.outer(np.cos(u), np.sin(v))
    y = TERMINAL_CENTER[1] + TERMINAL_RADIUS * np.outer(np.sin(u), np.sin(v))
    z = TERMINAL_CENTER[2] + TERMINAL_RADIUS * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_wireframe(x, y, z, color="#8E44AD", linewidth=0.35, alpha=0.65,
                      rstride=3, cstride=3)


def plot_trajectory_panel(ax, all_rows: list[dict], speed: float,
                          show_legend: bool) -> None:
    method_rows = {key: rows_for(all_rows, key, speed) for key in METHODS}
    points = [BASE_STATION, TERMINAL_CENTER, UAV_INITIAL_STATE[:3], TARGET_INITIAL_POSITION]
    for rows in method_rows.values():
        points.extend(xyz(rows, "uav"))
        points.extend(xyz(rows, "target"))
    points_array = np.asarray(points)
    padding = np.maximum(np.ptp(points_array, axis=0) * 0.05, [45.0, 45.0, 15.0])
    low = np.min(points_array, axis=0) - padding
    high = np.max(points_array, axis=0) + padding
    low[2] = max(0.0, low[2])

    longest = max(method_rows.values(), key=len)
    target = xyz(longest, "target")
    ax.plot(*target.T, color="#222222", linestyle=(0, (2, 2)), linewidth=1.7,
            label="Moving target")
    for key, spec in METHODS.items():
        uav = xyz(method_rows[key], "uav")
        ax.plot(*uav.T, color=spec["color"], linestyle=spec["style"],
                linewidth=2.2, label=spec["short"])
        ax.scatter(*uav[-1], color=spec["color"], marker="o", s=25)
    ax.scatter(*UAV_INITIAL_STATE[:3], color="#111111", marker="D", s=38,
               label="UAV start")
    ax.scatter(*TARGET_INITIAL_POSITION, color="#222222", marker="X", s=52,
               label="Target start")
    ax.scatter(*TERMINAL_CENTER, color="#8E44AD", marker="*", s=100,
               label="Terminal")
    ax.scatter(*BASE_STATION, color="#E69F00", marker="P", s=65,
               edgecolor="black", linewidth=0.4, label="Base station")
    draw_terminal(ax)
    draw_safety_box(ax, (low[0], high[0]))
    ax.set_xlim(low[0], high[0]); ax.set_ylim(low[1], high[1]); ax.set_zlim(low[2], high[2])
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
    ax.set_title(f"Target speed = {speed:g} m/s")
    ax.view_init(elev=28, azim=-48)
    ax.grid(True, alpha=0.4)
    ax.set_box_aspect((high[0] - low[0], high[1] - low[1], high[2] - low[2]))
    if show_legend:
        ax.legend(loc="upper left", fontsize=7.4, frameon=True)


def save_trajectory_figures(rows: list[dict], speeds: list[float], output: Path,
                            dpi: int) -> None:
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(18.0, 6.2), constrained_layout=True)
    for index, speed in enumerate(speeds, start=1):
        plot_trajectory_panel(
            fig.add_subplot(1, len(speeds), index, projection="3d"),
            rows, speed, show_legend=index == 1,
        )
    fig.suptitle("UAV Trajectory Comparison Across Target Speeds", fontsize=15)
    fig.savefig(output / "Two_Algorithm_MultiSpeed_3D_Trajectories.png",
                dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    for speed in speeds:
        fig = plt.figure(figsize=(9.2, 7.0), constrained_layout=True)
        plot_trajectory_panel(fig.add_subplot(111, projection="3d"), rows, speed, True)
        fig.savefig(output / f"Trajectory_Comparison_Speed_{speed:g}ms.png",
                    dpi=dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def moving_average(values_array: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    window = max(1, min(int(window), len(values_array)))
    smooth = np.convolve(values_array, np.ones(window) / window, mode="valid")
    return smooth, np.arange(window - 1, len(values_array))


def read_dsac_convergence(path: Path) -> dict[str, np.ndarray]:
    rows = read_csv(path)
    return {
        "steps": np.asarray([float(row["train_steps"]) for row in rows]),
        "reward": np.asarray([float(row["task_return_mean"]) for row in rows]),
        "cost": np.asarray([float(row["cost_return_mean"]) for row in rows]),
    }


def read_ra_convergence(model_dir: Path) -> dict[str, np.ndarray]:
    reward = np.load(model_dir / "rewards_test_list.npy").astype(float)
    cost = np.load(model_dir / "costs_test_list.npy").astype(float)
    count = min(len(reward), len(cost))
    return {
        "steps": np.arange(1, count + 1, dtype=float) * 200.0,
        "reward": reward[:count],
        "cost": cost[:count],
    }


def plot_convergence_metric(data: dict[str, dict[str, np.ndarray]], field: str,
                            ylabel: str, title: str, output_path: Path,
                            window: int, dpi: int) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.2, 5.2), constrained_layout=True)
    for key, spec in CONVERGENCE_METHODS.items():
        y = data[key][field]
        # One x-axis unit is one recorded deterministic validation.  Do not
        # infer a shared training-step horizon across independent projects.
        x = np.arange(1, len(y) + 1, dtype=float)
        ax.plot(x, y, color=spec["color"], linewidth=0.55, alpha=0.13)
        smooth, indices = moving_average(y, window)
        ax.plot(x[indices], smooth, color=spec["color"], linestyle=spec["style"],
                linewidth=1.8, label=spec["label"])
    ax.set_xlabel("Evaluation number")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, color="#D0D0D0", linewidth=0.65, alpha=0.8)
    if field == "cost":
        ax.axhline(0.0, color="#222222", linestyle=":", linewidth=0.9)
    ax.legend(frameon=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def convergence_summary(data: dict[str, dict[str, np.ndarray]]) -> list[dict]:
    rows = []
    for key, spec in CONVERGENCE_METHODS.items():
        for field in ("reward", "cost"):
            values_array = data[key][field]
            tail = values_array[-min(50, len(values_array)):]
            rows.append({
                "algorithm": spec["label"],
                "metric": field,
                "evaluations": len(values_array),
                "last_training_step": data[key]["steps"][-1],
                "last": values_array[-1],
                "best_max": np.max(values_array),
                "best_min": np.min(values_array),
                "last_50_mean": np.mean(tail),
                "last_50_std": np.std(tail, ddof=1) if len(tail) > 1 else 0.0,
            })
    return rows


def plot_key_states(rows: list[dict], speed: float, output: Path, dpi: int) -> None:
    import matplotlib.pyplot as plt

    # Figure 3 is a post-action validation.  Exclude the reset-only row, whose
    # zero communication state and undefined broadside derivative distort CRB.
    data = {key: rows_for(rows, key, speed)[1:] for key in METHODS}
    panels = [
        ("angle_crb_rad2", "Angle CRB (rad$^2$)", "CRB", True),
        ("communication_rate", "Rate", "Communication Rate", False),
        ("uav_z", "Altitude (m)", "Flight Altitude", False),
        ("remaining_energy", "Remaining energy", "Remaining Energy", False),
        ("distance_to_target_m", "Distance (m)", "UAV-to-Target Distance", False),
    ]
    fig = plt.figure(figsize=(14.0, 11.0), constrained_layout=True)
    grid = fig.add_gridspec(3, 2)
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]),
            fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1]),
            fig.add_subplot(grid[2, :])]
    for ax, (field, ylabel, title, logarithmic) in zip(axes, panels):
        for key, spec in METHODS.items():
            time = values(data[key], "time_s")
            trace = values(data[key], field)
            if logarithmic:
                ax.semilogy(time, np.maximum(trace, 1e-300), color=spec["color"],
                            linestyle=spec["style"], linewidth=1.8, label=spec["short"])
            else:
                ax.plot(time, trace, color=spec["color"], linestyle=spec["style"],
                        linewidth=1.8, label=spec["short"])
        if field == "uav_z":
            ax.axhline(100.0, color="#CCAA00", linestyle=":", linewidth=1.0,
                       label="Soft minimum (100 m)")
            ax.axhline(60.0, color="#666666", linestyle=":", linewidth=0.9)
            ax.axhline(300.0, color="#666666", linestyle=":", linewidth=0.9)
        if field == "remaining_energy":
            ax.axhline(0.0, color="#666666", linestyle=":", linewidth=0.9)
        ax.set_xlabel("Time (s)"); ax.set_ylabel(ylabel); ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=True, fontsize=8)
    fig.suptitle(f"Key-State Validation at Target Speed {speed:g} m/s", fontsize=15)
    fig.savefig(output / "Two_Algorithm_Key_State_Time_Series.png",
                dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    for field, ylabel, title, logarithmic in panels:
        fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
        for key, spec in METHODS.items():
            time = values(data[key], "time_s")
            trace = values(data[key], field)
            plot = ax.semilogy if logarithmic else ax.plot
            plot(time, np.maximum(trace, 1e-300) if logarithmic else trace,
                 color=spec["color"], linestyle=spec["style"], linewidth=1.8,
                 label=spec["label"])
        if field == "uav_z":
            ax.axhline(100.0, color="#CCAA00", linestyle=":", linewidth=1.0,
                       label="Soft minimum (100 m)")
            ax.axhline(60.0, color="#666666", linestyle=":", linewidth=0.9)
            ax.axhline(300.0, color="#666666", linestyle=":", linewidth=0.9)
        if field == "remaining_energy":
            ax.axhline(0.0, color="#666666", linestyle=":", linewidth=0.9)
        ax.set_xlabel("Time (s)"); ax.set_ylabel(ylabel); ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.35); ax.legend(frameon=True, fontsize=8)
        stem = {
            "angle_crb_rad2": "CRB",
            "communication_rate": "Communication_Rate",
            "uav_z": "Altitude",
            "remaining_energy": "Remaining_Energy",
            "distance_to_target_m": "Tracking_Distance",
        }[field]
        fig.savefig(output / f"Key_State_{stem}.png", dpi=dpi,
                    bbox_inches="tight", facecolor="white")
        plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(8.5, 7.0), constrained_layout=True)
    for ax, field, ylabel, title in (
        (axes[0], "communication_margin", "$R_c-R_{th}$", "Communication Constraint Margin"),
        (axes[1], "altitude_margin", "$z-z_{min}$ (m)", "Soft Altitude Constraint Margin"),
    ):
        for key, spec in METHODS.items():
            ax.plot(values(data[key], "time_s"), values(data[key], field),
                    color=spec["color"], linestyle=spec["style"], linewidth=1.8,
                    label=spec["label"])
        ax.axhline(0.0, color="#222222", linestyle=":", linewidth=1.0)
        ax.set_xlabel("Time (s)"); ax.set_ylabel(ylabel); ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.35); ax.legend(frameon=True, fontsize=8)
    fig.savefig(output / "Two_Algorithm_Constraint_Margins.png",
                dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def summarize_trajectories(rows: list[dict], speeds: list[float]) -> list[dict]:
    summary = []
    for speed in speeds:
        for key, spec in METHODS.items():
            selected = rows_for(rows, key, speed)
            uav = xyz(selected, "uav")
            samples = selected[1:] if len(selected) > 1 else selected
            reward = values(samples, "reward")
            cost = values(samples, "cost")
            summary.append({
                "algorithm": spec["label"],
                "target_speed_mps": speed,
                "target_vx": -speed,
                "steps": int(number(selected[-1], "step")),
                "arrival": int(max(number(row, "arrival") for row in selected)),
                "final_terminal_distance_m": number(selected[-1], "distance_to_terminal_m"),
                "mean_tracking_distance_m": float(np.mean(values(samples, "distance_to_target_m"))),
                "mean_angle_crb_rad2": float(np.mean(values(samples, "angle_crb_rad2"))),
                "episode_reward": float(np.sum(reward)),
                "episode_cost": float(np.sum(cost)),
                "final_energy": number(selected[-1], "remaining_energy"),
                "path_length_m": float(np.sum(np.linalg.norm(np.diff(uav, axis=0), axis=1))),
                "communication_violation_steps": int(np.sum(values(samples, "communication_violation"))),
                "altitude_violation_steps": int(np.sum(values(samples, "altitude_violation"))),
                "hard_airspace_violation_steps": int(np.sum(values(samples, "hard_airspace_violation"))),
            })
    return summary


def configure_plotting() -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/uav_dsac_compare_matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 10,
        "axes.unicode_minus": False,
    })


def main() -> None:
    args = parse_args()
    speeds = parse_speeds(args.speeds)
    if args.max_steps <= 0 or args.smooth_window <= 0:
        raise ValueError("--max-steps and --smooth-window must be positive")
    if args.worker is not None:
        run_worker(args, speeds)
        return

    for path in (args.dsac_checkpoint, args.ra_checkpoint, args.dsac_metrics):
        if not path.is_file():
            raise FileNotFoundError(path)
    args.output.mkdir(parents=True, exist_ok=True)
    dsac_csv = args.output / "dsac_trajectory_telemetry.csv"
    ra_csv = args.output / "ra_sac_model1_trajectory_telemetry.csv"
    if not args.reuse_telemetry or not dsac_csv.is_file():
        launch_worker(args, "dsac", dsac_csv)
    if not args.reuse_telemetry or not ra_csv.is_file():
        launch_worker(args, "ra", ra_csv)

    all_rows = read_csv(dsac_csv) + read_csv(ra_csv)
    write_csv(args.output / "two_algorithm_trajectory_telemetry.csv", all_rows)
    trajectory_summary = summarize_trajectories(all_rows, speeds)
    write_csv(args.output / "two_algorithm_trajectory_summary.csv", trajectory_summary)

    configure_plotting()
    save_trajectory_figures(all_rows, speeds, args.output, args.dpi)
    convergence = {
        "dsac": read_dsac_convergence(args.dsac_metrics),
        "ra": read_ra_convergence(args.ra_convergence_dir),
    }
    plot_convergence_metric(
        convergence, "reward", "Episode reward", "Reward Convergence",
        args.output / "Two_Algorithm_Reward_Convergence.png",
        args.smooth_window, args.dpi,
    )
    plot_convergence_metric(
        convergence, "cost", "Episode cost", "Cost Convergence",
        args.output / "Two_Algorithm_Cost_Convergence.png",
        args.smooth_window, args.dpi,
    )
    write_csv(args.output / "two_algorithm_convergence_summary.csv",
              convergence_summary(convergence))
    plot_key_states(all_rows, args.key_state_speed, args.output, args.dpi)

    config = {
        "dsac_checkpoint": str(args.dsac_checkpoint.resolve()),
        "dsac_checkpoint_sha256": sha256(args.dsac_checkpoint),
        "ra_checkpoint": str(args.ra_checkpoint.resolve()),
        "ra_checkpoint_sha256": sha256(args.ra_checkpoint),
        "speeds_mps": speeds,
        "velocity_rule": "target_vx=-speed, target_vy=0",
        "key_state_speed_mps": args.key_state_speed,
        "max_steps": args.max_steps,
        "seed": args.seed,
        "evaluation_mode": "deterministic",
        "initial_uav_state": UAV_INITIAL_STATE.tolist(),
        "initial_target_position": TARGET_INITIAL_POSITION.tolist(),
        "terminal_center": TERMINAL_CENTER.tolist(),
        "convergence_evaluation_interval_steps": 200,
        "ra_convergence_directory": str(args.ra_convergence_dir.resolve()),
        "convergence_note": (
            "The convergence x-axis is the recorded validation number. DSAC and "
            "sac_model_ra each contain 10000 validation points. Trajectory and "
            "key-state figures still use SAC_model1/actor_best.pth. Raw episode "
            "reward/cost come from each project's own environment."
        ),
        "crb_definition": "Physical angle CRB used by uav_ra_sac Figure 3",
    }
    (args.output / "experiment_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    print(f"Comparison results saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
