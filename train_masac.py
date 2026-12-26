#!/usr/bin/env python3
"""Train constrained heterogeneous MASAC for UAV and antenna control."""

import argparse
import csv
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from config import isac_config, masac_config
from env import Environment
from masac_model import MASAC


INITIAL_ENERGY = 80.0
UAV_INITIAL_STATE = np.array([
    500.0, 2600.0, 200.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 1.0, INITIAL_ENERGY, 0.0, 0.0,
])
TARGET_INITIAL_POSITION = np.array([500.0, 3000.0, 100.0])
UAV_END_POINT = np.array([0.0, 2600.0, 200.0])


@dataclass(frozen=True)
class EvaluationScenario:
    uav_state: np.ndarray
    target_position: np.ndarray
    target_vx: float
    target_vy: float


def training_parser(description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=masac_config["seed"])
    parser.add_argument(
        "--max-train-steps", type=int, default=masac_config["max_train_steps"]
    )
    parser.add_argument("--warmup-steps", type=int, default=masac_config["warmup_steps"])
    parser.add_argument("--batch-size", type=int, default=masac_config["batch_size"])
    parser.add_argument(
        "--max-episode-steps", type=int, default=masac_config["max_episode_steps"]
    )
    parser.add_argument("--eval-every", type=int, default=masac_config["eval_every"])
    parser.add_argument(
        "--eval-episodes", type=int, default=masac_config["eval_episodes"]
    )
    parser.add_argument("--eval-seed", type=int, default=masac_config["eval_seed"])
    parser.add_argument(
        "--eval-position-jitter",
        type=float,
        default=masac_config["eval_position_jitter"],
    )
    parser.add_argument(
        "--robust-eval-every",
        type=int,
        default=masac_config["robust_eval_every"],
    )
    parser.add_argument(
        "--robust-eval-episodes",
        type=int,
        default=masac_config["robust_eval_episodes"],
    )
    parser.add_argument(
        "--robust-eval-seed",
        type=int,
        default=masac_config["robust_eval_seed"],
    )
    parser.add_argument(
        "--update-every", type=int, default=masac_config["update_every"]
    )
    parser.add_argument(
        "--updates-per-cycle", "--updates-per-step",
        dest="updates_per_cycle", type=int,
        default=masac_config["updates_per_cycle"],
    )
    parser.add_argument(
        "--reward-scale", type=float, default=masac_config["reward_scale"]
    )
    parser.add_argument(
        "--cost-scale", type=float, default=masac_config["cost_scale"]
    )
    return parser


def parse_args():
    parser = training_parser()
    parser.add_argument("--single-actor", action="store_true", help="Train baseline B with one joint UAV/antenna actor")
    return parser.parse_args()


def create_fresh_output_dir(requested):
    """Create a run directory without ever reusing an existing directory."""
    requested = Path(requested)
    requested.parent.mkdir(parents=True, exist_ok=True)
    if not requested.exists():
        requested.mkdir()
        return requested

    timestamp = datetime.now().strftime("%m%d")
    for suffix in range(10_000):
        tag = timestamp if suffix == 0 else f"{timestamp}_{suffix:02d}"
        candidate = requested.with_name(f"{requested.name}_{tag}")
        try:
            candidate.mkdir()
        except FileExistsError:
            continue
        return candidate
    raise RuntimeError(f"Could not allocate a fresh output directory for {requested}")


def make_environment():
    return Environment(
        UAV_INITIAL_STATE.copy(),
        TARGET_INITIAL_POSITION.copy(),
        UAV_END_POINT.copy(),
        INITIAL_ENERGY,
        time_slot=1.0,
    )


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_evaluation_scenarios(env, count, seed, position_jitter):
    """Create a fixed evaluation suite without consuming the training RNG."""
    rng = np.random.default_rng(seed)
    scenarios = []
    vx_min = float(isac_config.get("target_vx_min", -16.0))
    vx_max = float(isac_config.get("target_vx_max", 0.0))
    random_vy = bool(isac_config.get("random_target_vy", False))
    vy_min = float(isac_config.get("target_vy_min", -2.0))
    vy_max = float(isac_config.get("target_vy_max", 2.0))
    fixed_vy = float(isac_config.get("target_vy_fixed", 0.0))
    uav_position_min = np.array([
        env.uav.x_min, env.uav.y_min, max(100.0, env.uav.z_min)
    ], dtype=np.float64)
    uav_position_max = np.array([
        env.uav.x_max, env.uav.y_max, env.uav.z_max
    ], dtype=np.float64)
    position_low = np.maximum(UAV_INITIAL_STATE[:3] - position_jitter, uav_position_min)
    position_high = np.minimum(UAV_INITIAL_STATE[:3] + position_jitter, uav_position_max)

    for _ in range(count):
        uav_state = UAV_INITIAL_STATE.copy()
        uav_state[:3] = rng.uniform(position_low, position_high)

        target_position = TARGET_INITIAL_POSITION.copy()
        target_position[:2] += rng.uniform(-position_jitter, position_jitter, size=2)
        target_vx = float(rng.uniform(vx_min, vx_max))
        target_vy = float(rng.uniform(vy_min, vy_max)) if random_vy else fixed_vy
        scenarios.append(EvaluationScenario(
            uav_state=uav_state,
            target_position=target_position,
            target_vx=target_vx,
            target_vy=target_vy,
        ))
    return scenarios


def reset_to_scenario(env, scenario):
    env.uav.init_state = scenario.uav_state.copy()
    env.target.init_position = scenario.target_position.copy()

    # Target.reset randomizes velocity using NumPy's global RNG. Preserve that
    # RNG because evaluation must not alter the subsequent training trajectory.
    numpy_rng_state = np.random.get_state()
    try:
        env.reset()
    finally:
        np.random.set_state(numpy_rng_state)
    env.target.vx = scenario.target_vx
    env.target.vy = scenario.target_vy
    return env.observation_state()


def save_evaluation_scenarios(path, scenarios):
    fields = (
        "scenario", "uav_x", "uav_y", "uav_z", "initial_energy",
        "target_x", "target_y", "target_z", "target_vx", "target_vy",
    )
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, scenario in enumerate(scenarios):
            writer.writerow({
                "scenario": index,
                "uav_x": scenario.uav_state[0],
                "uav_y": scenario.uav_state[1],
                "uav_z": scenario.uav_state[2],
                "initial_energy": scenario.uav_state[13],
                "target_x": scenario.target_position[0],
                "target_y": scenario.target_position[1],
                "target_z": scenario.target_position[2],
                "target_vx": scenario.target_vx,
                "target_vy": scenario.target_vy,
            })


def evaluate(env, agent, scenarios, max_episode_steps, cost_tolerance=0.0):
    episodes = []
    for scenario in scenarios:
        state = reset_to_scenario(env, scenario)
        task_return = 0.0
        cost_return = 0.0
        arrival = 0
        steps = 0
        for steps in range(1, max_episode_steps + 1):
            action = agent.choose_action(state, deterministic=True)
            state, reward_cost, done, info = env.step(action)
            task_return += float(reward_cost[0])
            cost_return += float(reward_cost[1])
            arrival = max(arrival, int(info.get("arrive_flag", 0)))
            if done:
                break
        episodes.append({
            "task_return": task_return,
            "cost_return": cost_return,
            "sensing_total": float(env.uav.sensing_total),
            "episode_steps": float(steps),
            "arrival": float(arrival),
            "constraint_feasible": float(cost_return <= cost_tolerance),
        })

    result = {}
    for key in ("task_return", "cost_return", "sensing_total", "episode_steps"):
        values = np.asarray([episode[key] for episode in episodes], dtype=np.float64)
        result[f"{key}_mean"] = float(values.mean())
        result[f"{key}_std"] = float(values.std(ddof=0))
    result["arrival_rate"] = float(np.mean([row["arrival"] for row in episodes]))
    result["constraint_feasible_rate"] = float(
        np.mean([row["constraint_feasible"] for row in episodes])
    )
    return result


def append_metrics(path, row):
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def validate_args(args):
    positive = {
        "max_train_steps": args.max_train_steps,
        "batch_size": args.batch_size,
        "max_episode_steps": args.max_episode_steps,
        "eval_every": args.eval_every,
        "eval_episodes": args.eval_episodes,
        "robust_eval_every": args.robust_eval_every,
        "robust_eval_episodes": args.robust_eval_episodes,
        "update_every": args.update_every,
        "updates_per_cycle": args.updates_per_cycle,
        "reward_scale": args.reward_scale,
        "cost_scale": args.cost_scale,
    }
    invalid = [name for name, value in positive.items() if value <= 0]
    if invalid:
        raise ValueError(f"These arguments must be positive: {', '.join(invalid)}")
    if args.warmup_steps < 0:
        raise ValueError("warmup_steps must be non-negative")
    if args.eval_position_jitter < 0:
        raise ValueError("eval_position_jitter must be non-negative")
    if args.eval_episodes != 1:
        raise ValueError("eval_episodes must be 1 for the dense 200-step curve")


def train(args, switch_reward=False):
    validate_args(args)
    if args.output is None:
        args.output = Path("runs/single_actor_csac") if args.single_actor else Path("MASAC_model")
    args.output = create_fresh_output_dir(args.output)
    print(f"Training output directory: {args.output.resolve()}")
    set_seed(args.seed)

    env = make_environment()
    eval_env = make_environment()
    robust_eval_env = make_environment()
    evaluation_scenarios = make_evaluation_scenarios(
        eval_env, args.eval_episodes, args.eval_seed, args.eval_position_jitter
    )
    robust_evaluation_scenarios = make_evaluation_scenarios(
        robust_eval_env,
        args.robust_eval_episodes,
        args.robust_eval_seed,
        args.eval_position_jitter,
    )
    save_evaluation_scenarios(
        args.output / "evaluation_scenarios.csv", evaluation_scenarios
    )
    save_evaluation_scenarios(
        args.output / "robust_evaluation_scenarios.csv",
        robust_evaluation_scenarios,
    )

    agent = MASAC(
        single_actor=args.single_actor,
        switch_reward=switch_reward,
        state_dim=env.observation_dim,
        uav_action_dim=masac_config["uav_action_dim"],
        antenna_action_dim=masac_config["antenna_action_dim"],
        actor_lr=masac_config["actor_lr"],
        critic_lr=masac_config["critic_lr"],
        alpha_lr=masac_config["alpha_lr"],
        gamma=masac_config["gamma"],
        tau=masac_config["tau"],
        batch_size=args.batch_size,
        replay_capacity=masac_config["replay_capacity"],
        initial_alpha_uav=masac_config["initial_alpha_uav"],
        initial_alpha_antenna=masac_config["initial_alpha_antenna"],
        policy_delay=masac_config["policy_delay"],
        cost_limit=masac_config["cost_limit"],
        lagrange_lr=masac_config["lagrange_lr"],
        initial_lagrange=masac_config["initial_lagrange"],
        max_lagrange=masac_config["max_lagrange"],
    )
    if agent.joint_action_dim != env.action_dim:
        raise ValueError("MASAC joint action dimension does not match the environment")

    total_steps = 0
    episode = 0
    best_score = None
    next_evaluation = args.eval_every
    next_robust_evaluation = args.robust_eval_every
    metrics_path = args.output / "training_metrics.csv"
    robust_metrics_path = args.output / "robust_training_metrics.csv"
    description = "Single-actor constrained SAC" if args.single_actor else "MASAC Training"
    if switch_reward:
        description = "CSAC-A" if args.single_actor else "CSAC-C"
    progress = tqdm(total=args.max_train_steps, desc=description, unit="step")

    while total_steps < args.max_train_steps:
        episode += 1
        state = env.reset_random_init()
        for episode_step in range(1, args.max_episode_steps + 1):
            if total_steps < args.warmup_steps:
                action = np.random.normal(0.0, 2.0, size=env.action_dim).clip(-1.0, 1.0)
            else:
                action = agent.choose_action(state)

            next_state, reward_cost, env_done, _ = env.step(action)
            task_reward = float(reward_cost[0])
            environment_cost = float(reward_cost[1])
            truncated = episode_step >= args.max_episode_steps
            transition_done = bool(env_done or truncated)
            training_reward = task_reward / args.reward_scale
            if switch_reward and environment_cost > 0:
                training_reward = -environment_cost / args.cost_scale
            agent.replay_buffer.add(
                state,
                action,
                training_reward,
                environment_cost / args.cost_scale,
                next_state,
                float(transition_done),
            )
            state = next_state
            total_steps += 1
            progress.update(1)

            update_metrics = None
            if (
                total_steps >= args.warmup_steps
                and total_steps % args.update_every == 0
                and len(agent.replay_buffer) >= args.batch_size
            ):
                for _ in range(args.updates_per_cycle):
                    update_metrics = agent.update()

            if total_steps >= next_evaluation or total_steps >= args.max_train_steps:
                evaluated = evaluate(
                    eval_env,
                    agent,
                    evaluation_scenarios,
                    args.max_episode_steps,
                )
                row = {
                    "train_steps": total_steps,
                    "episode": episode,
                    **evaluated,
                    "alpha_uav": float(agent.alpha_uav.detach()),
                    "alpha_antenna": float(agent.alpha_antenna.detach()),
                    **({} if switch_reward else {"lagrange": float(agent.lagrange.detach())}),
                }
                update_fields = (
                    "critic_loss",
                    *(() if switch_reward else ("cost_critic_loss", "lagrange_loss")),
                    *(("actor_loss",) if args.single_actor else ("uav_actor_loss", "antenna_actor_loss")),
                    "alpha_uav_loss",
                    "alpha_antenna_loss", "batch_cost_mean",
                    "actor_updated",
                )
                row.update({key: np.nan for key in update_fields})
                if update_metrics is not None:
                    row.update({key: update_metrics[key] for key in update_fields})
                append_metrics(metrics_path, row)

                progress.set_postfix({
                    "reward": f"{evaluated['task_return_mean']:.1f}+/-{evaluated['task_return_std']:.1f}",
                    "cost": f"{evaluated['cost_return_mean']:.1f}+/-{evaluated['cost_return_std']:.1f}",
                    "arrival": f"{evaluated['arrival_rate']:.0%}",
                })
                while next_evaluation <= total_steps:
                    next_evaluation += args.eval_every

            if (
                total_steps >= next_robust_evaluation
                or total_steps >= args.max_train_steps
            ):
                robust_evaluated = evaluate(
                    robust_eval_env,
                    agent,
                    robust_evaluation_scenarios,
                    args.max_episode_steps,
                )
                robust_row = {
                    "train_steps": total_steps,
                    "episode": episode,
                    **robust_evaluated,
                    "alpha_uav": float(agent.alpha_uav.detach()),
                    "alpha_antenna": float(agent.alpha_antenna.detach()),
                    **({} if switch_reward else {"lagrange": float(agent.lagrange.detach())}),
                }
                append_metrics(robust_metrics_path, robust_row)

                score = (
                    robust_evaluated["constraint_feasible_rate"],
                    robust_evaluated["arrival_rate"],
                    robust_evaluated["sensing_total_mean"],
                    robust_evaluated["task_return_mean"],
                )
                if best_score is None or score > best_score:
                    best_score = score
                    agent.save(args.output / "masac_best.pt", total_steps)
                while next_robust_evaluation <= total_steps:
                    next_robust_evaluation += args.robust_eval_every

            if transition_done or total_steps >= args.max_train_steps:
                break

    progress.close()
    agent.save(args.output / "masac_last.pt", total_steps)
    agent.replay_buffer.save(args.output / "replay_buffer.pt")


def main():
    train(parse_args())


if __name__ == "__main__":
    main()
