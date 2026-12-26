import argparse
import os


parser = argparse.ArgumentParser()
parser.add_argument('--tau',  default=0.005, type=float)  # target smoothing coefficient
parser.add_argument('--target_update_interval', default=1, type=int)
parser.add_argument('--iteration', default=5, type=int)

parser.add_argument('--learning_rate', default=3e-4, type=float)
parser.add_argument('--gamma', default=0.99, type=float)  # discounted factor
parser.add_argument('--capacity', default=50000, type=int)  # replay buffer size
parser.add_argument('--num_iteration', default=100000, type=int)  # num of  games
parser.add_argument('--batch_size', default=256, type=int)  # mini batch size
parser.add_argument('--seed', default=1, type=int)

# optional parameters
parser.add_argument('--num_hidden_layers', default=2, type=int)
parser.add_argument('--sample_frequency', default=256, type=int)
parser.add_argument('--activation', default='Relu', type=str)
parser.add_argument('--render', default=False, type=bool)  # show UI or not
parser.add_argument('--log_interval', default=50, type=int)  #
parser.add_argument('--load', default=False, type=bool)  # load model
parser.add_argument('--render_interval', default=100, type=int)  # after render_interval, the env.render() will work
parser.add_argument('--policy_noise', default=0.1, type=float)
parser.add_argument('--noise_clip', default=0.2, type=float)
parser.add_argument('--policy_delay', default=2, type=int)
parser.add_argument('--exploration_noise', default=0.1, type=float)
parser.add_argument('--max_episode', default=2000, type=int)
parser.add_argument('--print_log', default=5, type=int)
# Shared configuration must not consume another entry point's command line.
# Legacy code that imports config.args still receives parser defaults, while
# sac_model1.py explicitly parses its own command line from parser.
args = parser.parse_args([])

model_config = {
    'replay_size': 1048576*2,
}

train_config = {
    'batch_size': 256,
    'max_train_steps': 2e6,
    'learning_rate': 3e-4,
    'update_interval': 16,
    'gamma': 0.99,
    'tau': 0.005,
    'n_episodes': 10000,
    'max_trajectory_length': 10000,
    'exploration_noise': 0.1,
    'random_location_pro': 0.2,
    'seed': 1,
}

masac_config = {
    'seed': 1,
    'uav_action_dim': 4,
    'antenna_action_dim': 1,
    'actor_lr': 1e-4,
    'critic_lr': 3e-4,
    'alpha_lr': 3e-4,
    # A lower initial entropy temperature reduces early policy instability.
    'initial_alpha_uav': 0.2,
    'initial_alpha_antenna': 0.2,
    'gamma': 0.99,
    'tau': 0.005,
    'batch_size': 256,
    'replay_capacity': 500_000,
    'warmup_steps': 1_000,
    'max_train_steps': 2_000_000,
    'max_episode_steps': 2_000,
    'update_every': 1,
    'updates_per_cycle': 1,
    'policy_delay': 2,
    'eval_every': 200,
    'eval_episodes': 1,
    'eval_seed': 20261125,
    'eval_position_jitter': 20.0,
    'robust_eval_every': 5_000,
    'robust_eval_episodes': 10,
    'robust_eval_seed': 20261126,
    'reward_scale': 100.0,
    'cost_scale': 100.0,
    # Budget for the normalized immediate cost stored in replay.
    'cost_limit': 0.05,
    'lagrange_lr': 1e-5,
    'initial_lagrange': 0.1,
    'max_lagrange': 10.0,
}

reward_config = {
    'arrival_reward': 1000.,
    'not_arrival_reward': -5000.,
    'target_dis_reward_scale': 1.,
    'bound_penalty': -100.
}

env_config = {
    'env_mode': 2,
}

map_scale = {
    'x_max': 600,
    'x_min': -100,
    'y_max': 3100,
    'y_min': 2500,
    'z_max': 300,
    'z_min': 30,
}

# TD-ISCC / rotatable antenna settings used by utils.py and env.py.
# Set rotatable=False for the Fixed-ULA baseline. In that case phi and dot_phi
# are forced to zero and the beam direction is the UAV body yaw only.
isac_config = {
    'rate_scale': 10.0,          # Keeps the original code scale for accumulated rates.
    'video_rate': 15.0,           # R_v in the paper's Rc >= Rr + Rv constraint.
    'comm_cost_weight': 10.0,
    'height_cost_weight': 10.0,
    'boundary_cost_weight': 5.0,
    'energy_cost_weight': 5.0,
    # Keep the original SAC reward and cost scales.
    'sensing_reward_normalizer': 1.0,
    'cost_normalizer': 1.0,
    # Conservative sensing/tracking reward rebalance: make dense per-step
    # feedback more influential without changing the reward formulation.
    'tracking_reward_weight': 3.0,
    'tracking_lookahead_time': 3.0,        # track the predicted target point instead of its current point.
    'tracking_align_reward_weight': 2.0,   # reward velocity projected toward the predicted target point.
    'tracking_reverse_penalty_weight': 3.0,
    'random_target_vx': True,              # randomize Target.vx at every episode reset.
    # Target moves along negative x; this corresponds to speeds of 0--16 m/s.
    'target_vx_min': -16.0,
    'target_vx_max': 0.0,
    'random_target_vy': False,
    'target_vy_min': -2.0,
    'target_vy_max': 2.0,
    'target_vy_fixed': 0.0,
    'return_reward_weight': 4.0,
    'return_energy_margin': 15.0,          # reserve energy that should remain after returning.
    'return_energy_per_meter': 0.05,       # conservative energy/meter estimate for return feasibility.
    'return_start_time': 100.0,            # fallback: start returning after this time, set <=0 to disable.
    'return_slow_radius': 150.0,           # slow down near endpoint during return phase.
    'return_speed_penalty_weight': 8.0,
    'sensing_reward_weight': 2.5,
    'energy_save_weight': 0.05,
    'yaw_action_smooth_weight': 4.0,       # allow sustained turning while discouraging excessive yaw commands.
    'yaw_action_delta_weight': 3.0,        # penalize abrupt changes of action[3].
    'yaw_rate_smooth_weight': 1.0,         # penalize UAV body yaw rate omega_z.
    'yaw_acc_smooth_weight': 0.8,          # penalize UAV body yaw acceleration.
    'arrival_reward': 1000.0,
    'arrival_energy_weight': 2.0,
    # Keep arrival sensing valuable, but reduce its terminal-step dominance.
    'arrival_sensing_weight': 4.0,
}

antenna_config = {
    'rotatable': True,
    'mode': 'learned',             # learned | fixed | uniform. uniform ignores action[4].
    'beam_gain_model': 'gaussian',
    'beam_gain_min': 0.01,
    'beam_width_deg': 60.0,         # Gaussian angular width used by gain exp(-(err/sigma)^2).
    'angle_control': True,          # action[4] controls a small angle increment, not torque.
    'delta_phi_max_deg': 8.0,       # max relative antenna-angle change per step.
    'dot_phi_max': 0.5,             # rad/s, 360-degree servo speed limit.
    'ddot_phi_max': 0.3,            # rad/s^2, angular acceleration limit.
    'uniform_omega_deg_s': 10.0,    # fixed antenna angular speed for uniform-rotation baseline.
    'uniform_phi0_deg': 0.0,        # initial antenna angle for uniform-rotation baseline.
    'angle_search_points': 181,     # Discrete search points for theta_opt in [-pi, pi].
    'theta_ref_smooth_alpha': 0.15, # low-pass smoothing for the searched best beam angle.
    'angle_reward_weight': 5.0,
    'angle_error_penalty_weight': 1.0,
    'angle_comm_penalty': 10.0,
    'dot_phi_smooth_weight': 0.10,
    'ddot_phi_smooth_weight': 0.35,
    'phi_step_smooth_weight': 0.15,
    'phi_action_smooth_weight': 0.35,
    'dot_phi_cost_weight': 2.0,
    'ddot_phi_cost_weight': 5.0,
}


def _env_flag(name, default):
    value = os.environ.get(name)
    if value is None:
        return default
    return str(value).strip().lower() not in ('0', 'false', 'no', 'off')


def _env_float(name, default):
    value = os.environ.get(name)
    if value is None:
        return default
    return float(value)


antenna_config['rotatable'] = _env_flag('UAV_ROTATABLE', antenna_config.get('rotatable', True))
if 'UAV_ANTENNA_MODE' in os.environ:
    antenna_config['mode'] = os.environ['UAV_ANTENNA_MODE'].strip().lower()
if str(antenna_config.get('mode', 'learned')).strip().lower() == 'fixed':
    antenna_config['rotatable'] = False
if 'UAV_BEAM_GAIN_MODEL' in os.environ:
    antenna_config['beam_gain_model'] = os.environ['UAV_BEAM_GAIN_MODEL']
antenna_config['uniform_omega_deg_s'] = _env_float(
    'UAV_UNIFORM_OMEGA_DEG',
    antenna_config.get('uniform_omega_deg_s', 10.0)
)
antenna_config['uniform_phi0_deg'] = _env_float(
    'UAV_UNIFORM_PHI0_DEG',
    antenna_config.get('uniform_phi0_deg', 0.0)
)
