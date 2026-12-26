# env.py - 强化学习环境文件
# 该文件定义了无人机跟踪目标的仿真环境，包括目标(Target)、无人机(Uav)和环境(Environment)类
# 用于 SAC (Soft Actor-Critic) 算法的训练和测试
#！！！更改有/无旋转：Class UAV def step处修改第五个控制量（tau_a 力矩）

from utils import *  # 导入工具函数
from config import *  # 导入配置文件

import random  # 随机数生成
import copy  # 深拷贝，用于对象复制


# Target 类：表示运动的目标对象
# 作用：模拟一个在二维平面上运动的目标，具有位置、速度和运动轨迹
# class Target(object):
#     # 初始化方法：设置目标的初始状态
#     # 参数：
#     #   position: 初始位置 [x, y]
#     def __init__(self, position):
#         self.position = copy.deepcopy(position)  # 当前位置 [x, y]，深拷贝避免引用问题
#         self.vx = -10  # x方向速度，初始向左移动
#         self.vy = 0  # y方向速度，初始无垂直运动
#         self.vx_min, self.vx_max = -20, 0  # x速度范围：-20到0（只能向左或不动）
#         self.vy_min, self.vy_max = -10, 10  # y速度范围：-10到10
#         self.r = 10  # 轨迹振幅参数
#         # 初始化y位置为正弦波轨迹：y = 3000 + r * sin(0.02 * x)
#         self.position[1] = 2700 + self.r * sin(0.02 * self.position[0])
#         self.init_position = self.position  # 保存初始位置用于重置

#         # 计算速度范围的尺度，用于归一化
#         self.vx_scale = self.vx_max - self.vx_min
#         self.vy_scale = self.vy_max - self.vy_min




#     # step 方法：更新目标位置（随机运动）
#     # 参数：
#     #   dt: 时间步长，默认1.0
#     def step(self, dt=1.):
#         # # 更新x速度：添加高斯噪声，标准差为2
#         # self.vx = np.random.normal(self.vx, 2)
#         # # 限制x速度：不能向右移动（vx > 0），最小为vx_min
#         # if self.vx > 0:
#         #     self.vx = 0
#         # elif self.vx < self.vx_min:
#         #     self.vx = self.vx_min  
#         # # 更新x位置
#         # self.position[0] += self.vx * dt

#         # last_y = self.position[1]  # 保存上一时刻的y位置
#         # # 计算轨迹边界：上边界和下边界
#         # ru = 2410 + self.r * sin(0.02 * self.position[0])  # 上边界
#         # rl = 2390 + self.r * sin(0.02 * self.position[0])  # 下边界
#         # # 更新y位置：基于正弦轨迹 + 高斯噪声
#         # self.position[1] = 2400 + self.r * sin(0.02 * self.position[0]) + np.random.normal(0, 0.5)*dt
#         # # 限制y位置在边界内
#         # if self.position[1] > ru:
#         #     self.position[1] = ru
#         # elif self.position[1] < rl:
#         #     self.position[1] = rl

#         # # 计算y方向速度
#         # self.vy = (self.position[1] - last_y) / dt

#         self.vx = -8
#         self.vy = 0
        
#         self.position[0] += self.vx * dt
#         self.position[1] += self.vy * dt

#     # step_velocity 方法：使用指定速度更新目标位置
#     # 参数：
#     #   vx, vy: 指定的x和y方向速度
#     #   dt: 时间步长，默认1.0
#     def step_velocity(self, vx, vy, dt=1.):
#         self.vx = vx
#         # 限制x速度
#         if self.vx > 0:
#             self.vx = 0
#         elif self.vx < self.vx_min:
#             self.vx = self.vy_min  # 同样是笔误
#         # 更新x位置
#         self.position[0] += self.vx * dt

#         last_y = self.position[1]
#         # 计算轨迹边界
#         ru = 3010 + self.r * sin(0.02 * self.position[0])
#         rl = 2990 + self.r * sin(0.02 * self.position[0])
#         # 更新y位置
#         self.position[1] += vy*dt
#         # 限制边界
#         if self.position[1] > ru:
#             self.position[1] = ru
#         elif self.position[1] < rl:
#             self.position[1] = rl

#         # 计算y速度
#         self.vy = (self.position[1] - last_y) / dt

#     # reset 方法：重置目标到初始状态
#     def reset(self):
#         self.position = copy.deepcopy(self.init_position)
#         self.vx = -8
#         self.vy = 0

#     # reset_init_position 方法：重置初始位置和速度
#     # 参数：
#     #   init_position: 新的初始位置
#     #   velocity: 新的初始速度
#     def reset_init_position(self, init_position, velocity):
#         self.init_position = init_position
#         self.position = copy.deepcopy(init_position)
#         self.vx = velocity

# Target 类：表示运动的目标对象
# 作用：模拟一个在二维平面上运动的目标，当前设定为匀速直线运动
class Target(object):
    def __init__(self, position):
        # 1. 忠实记录外部传入的坐标，绝不强制覆写
        self.position = copy.deepcopy(position)  
        self.init_position = copy.deepcopy(position)  
        
        # 2. 统一初始化直线运动的速度
        self.vx = -10.0  
        self.vy = 0.0  
        
        # 3. 保留归一化需要的物理极限（供神经网络观测空间使用）
        self.vx_min, self.vx_max = -20.0, 0.0  
        self.vy_min, self.vy_max = -10.0, 10.0  
        
        self.vx_scale = self.vx_max - self.vx_min
        self.vy_scale = self.vy_max - self.vy_min

    # step 方法：按设定速度自然运动
    def step(self, dt=1.):
        # 极简纯粹的运动方程
        self.position[0] += self.vx * dt
        self.position[1] += self.vy * dt

    # step_velocity 方法：外界强行改变速度时的更新逻辑
    def step_velocity(self, vx, vy, dt=1.):
        self.vx = vx
        self.vy = vy
        
        # 仅对横向速度作合理的物理限制
        if self.vx > 0:
            self.vx = 0.0
        elif self.vx < self.vx_min:
            self.vx = self.vx_min  
            
        self.position[0] += self.vx * dt
        self.position[1] += self.vy * dt

    # reset 方法：回合结束时重置状态
    def reset(self):
        self.position = copy.deepcopy(self.init_position)
        if bool(isac_config.get('random_target_vx', False)):
            vx_min = float(isac_config.get('target_vx_min', -16.0))
            vx_max = float(isac_config.get('target_vx_max', 0.0))
            self.vx = float(np.random.uniform(vx_min, vx_max))
        else:
            self.vx = float(isac_config.get('target_vx_fixed', -8.0))

        if bool(isac_config.get('random_target_vy', False)):
            vy_min = float(isac_config.get('target_vy_min', -2.0))
            vy_max = float(isac_config.get('target_vy_max', 2.0))
            self.vy = float(np.random.uniform(vy_min, vy_max))
        else:
            self.vy = float(isac_config.get('target_vy_fixed', 0.0))

    # reset_init_position 方法：运行中途彻底改变初始锚点
    def reset_init_position(self, init_position, velocity):
        self.init_position = copy.deepcopy(init_position)
        self.position = copy.deepcopy(init_position)
        self.vx = velocity


# Uav 类：表示无人机智能体
# 作用：模拟无人机的运动、能量消耗、感知和通信能力
class Uav(object):
    # 初始化方法：设置无人机的初始状态和参数
    # 参数：
    #   init_state: 初始状态向量（14维）
    #   time_slot: 时间槽长度
    #   init_energy: 初始能量
    #   end_point: 目标终点位置
    def __init__(self, init_state, time_slot, init_energy, end_point):
        self.time_slot = time_slot  # 时间槽长度
        self.state = copy.deepcopy(init_state)  # 当前状态向量（14维）
        self.init_state = init_state  # 初始状态备份
        self.position = self.state[0:3]  # 当前位置 [x, y, z]
        self.energy = self.state[13]  # 当前能量
        self.flying_time = 0  # 飞行时间累计

        # 位置边界限制
        self.x_min, self.x_max = -200, 500  # x coordinate range
        self.y_min, self.y_max = 1500, 3000
        self.z_min, self.z_max = 60, 200
        self.velocity_max = 25

        self.energy_total = init_energy
        self.end_point = end_point
        self.distance_end_point = dist(self.position, self.end_point)

        self.x_scale = self.x_max - self.x_min
        self.y_scale = self.y_max - self.y_min
        self.z_scale = self.z_max - self.z_min

        self.com_rate = 0
        self.sen_rate = 0
        self.pho = 0
        self.sen_com_rate = 0
        self.sensing_total = 0
        self.communication_total = 0
        self.video_rate = float(isac_config.get('video_rate', 2.0))

        self.phi_max = np.pi
        self.dot_phi_max = float(antenna_config.get('dot_phi_max', 2.0))
        self.ddot_phi_max = float(antenna_config.get('ddot_phi_max', 0.6))
        self.delta_phi_max = min(np.deg2rad(float(antenna_config.get('delta_phi_max_deg', 8.0))),
                                 self.dot_phi_max * max(self.time_slot, 1e-9))
        self._reset_antenna_state()
        self.last_tau_a = 0.0
        self.last_phi_action = 0.0
        self.last_phi_action_delta = 0.0
        self.last_phi_delta = 0.0
        self.last_yaw_action = 0.0
        self.last_yaw_action_delta = 0.0
        self.last_yaw_rate = float(self.state[8])
        self.last_yaw_acc = 0.0
        self.last_dot_phi = float(self.state[15])
        self.last_ddot_phi = 0.0

        print('---------------------uav built!---------------------------')

    @staticmethod
    def _wrap_angle(angle):
        return float(np.arctan2(np.sin(angle), np.cos(angle)))

    @staticmethod
    def _antenna_mode():
        return str(antenna_config.get('mode', 'learned')).strip().lower()

    def _is_uniform_antenna(self):
        return bool(antenna_config.get('rotatable', True)) and self._antenna_mode() in (
            'uniform', 'uniform_rotate', 'uniform-rotate', 'uniform_rotation', 'uniform-rotation'
        )

    def _uniform_dot_phi(self):
        omega = np.deg2rad(float(antenna_config.get('uniform_omega_deg_s', 10.0)))
        return float(np.clip(omega, -self.dot_phi_max, self.dot_phi_max))

    def _reset_antenna_state(self):
        if not bool(antenna_config.get('rotatable', True)):
            self.state[14] = 0.0
            self.state[15] = 0.0
        elif self._is_uniform_antenna():
            self.state[14] = self._wrap_angle(np.deg2rad(float(antenna_config.get('uniform_phi0_deg', 0.0))))
            self.state[15] = self._uniform_dot_phi()

    def step(self, control, target_positions, dt):
        u1 = 16 + 10 * control[0]
        u2 = 0.7 * control[1]
        u3 = 0.7 * control[2]
        control_3 = float(control[3]) if len(control) > 3 else 0.0
        u4 = 0.05 * control_3
        prev_yaw_rate = float(self.state[8])
        prev_yaw_action = self.last_yaw_action

        rotatable_antenna = bool(antenna_config.get('rotatable', True))
        angle_control = bool(antenna_config.get('angle_control', True))
        uniform_antenna = self._is_uniform_antenna()
        control_5 = float(control[4]) if len(control) > 4 else 0.0
        prev_phi = float(self.state[14])
        prev_dot_phi = float(self.state[15])
        prev_action = self.last_phi_action

        if uniform_antenna:
            uniform_dot_phi = self._uniform_dot_phi()
            delta_phi = uniform_dot_phi * dt
            self.state[14] = self._wrap_angle(prev_phi + delta_phi)
            self.state[15] = uniform_dot_phi
            self.last_ddot_phi = 0.0
            self.last_phi_delta = delta_phi
            self.last_phi_action = 0.0
            self.last_phi_action_delta = 0.0
            self.last_tau_a = 0.0
            u5 = 0.0
        elif rotatable_antenna and angle_control:
            raw_delta_phi = float(np.clip(control_5, -1.0, 1.0)) * self.delta_phi_max
            raw_dot_phi = raw_delta_phi / max(dt, 1e-9)
            max_delta_dot = self.ddot_phi_max * max(dt, 1e-9)
            limited_dot_phi = float(np.clip(raw_dot_phi,
                                            prev_dot_phi - max_delta_dot,
                                            prev_dot_phi + max_delta_dot))
            limited_dot_phi = float(np.clip(limited_dot_phi, -self.dot_phi_max, self.dot_phi_max))
            delta_phi = limited_dot_phi * dt
            self.state[14] = float(np.arctan2(np.sin(prev_phi + delta_phi), np.cos(prev_phi + delta_phi)))
            self.state[15] = limited_dot_phi
            self.last_ddot_phi = (limited_dot_phi - prev_dot_phi) / max(dt, 1e-9)
            self.last_phi_delta = delta_phi
            self.last_phi_action = float(np.clip(control_5, -1.0, 1.0))
            self.last_phi_action_delta = self.last_phi_action - prev_action
            self.last_tau_a = 0.0
            u5 = 0.0
        else:
            u5 = 0.01 * control_5 if rotatable_antenna else 0.0
            self.last_tau_a = u5

        u = [u1, u2, u3, u4, u5]
        self.state, pho, reward, sen_rate, com_rate = uavint(self.state, target_positions, u, dt)
        current_yaw_rate = float(self.state[8])
        self.last_yaw_rate = current_yaw_rate
        self.last_yaw_acc = (current_yaw_rate - prev_yaw_rate) / max(dt, 1e-9)
        self.last_yaw_action = float(np.clip(control_3, -1.0, 1.0))
        self.last_yaw_action_delta = self.last_yaw_action - prev_yaw_action

        if uniform_antenna:
            uniform_dot_phi = self._uniform_dot_phi()
            self.state[14] = self._wrap_angle(self.state[14])
            self.state[15] = uniform_dot_phi
            self.last_dot_phi = uniform_dot_phi
        elif rotatable_antenna and not angle_control:
            raw_dot_phi = float(self.state[15])
            max_delta = self.ddot_phi_max * max(dt, 1e-9)
            acc_limited_dot_phi = float(np.clip(raw_dot_phi, prev_dot_phi - max_delta, prev_dot_phi + max_delta))
            limited_dot_phi = float(np.clip(acc_limited_dot_phi, -self.dot_phi_max, self.dot_phi_max))
            self.last_ddot_phi = (limited_dot_phi - prev_dot_phi) / max(dt, 1e-9)
            self.state[15] = limited_dot_phi
            self.last_dot_phi = limited_dot_phi
        elif rotatable_antenna:
            self.state[14] = float(np.arctan2(np.sin(self.state[14]), np.cos(self.state[14])))
            self.last_dot_phi = float(self.state[15])
        else:
            self.state[14] = 0.0
            self.state[15] = 0.0
            self.last_phi_action = 0.0
            self.last_phi_action_delta = 0.0
            self.last_phi_delta = 0.0
            self.last_ddot_phi = 0.0
            self.last_dot_phi = 0.0

        self.com_rate = com_rate
        self.sen_rate = sen_rate
        self.pho = pho
        self.sen_com_rate = sen_rate + self.video_rate * dt

        if com_rate >= self.sen_com_rate:
            self.sensing_total += sen_rate
            self.communication_total += self.sen_com_rate

        self.position = self.state[0:3]
        self.energy = self.state[13]
        self.distance_end_point = dist(self.position, self.end_point)
        self.flying_time += dt

        return reward

    def reset(self):  # reset init_position and target_position.
        self.state = copy.deepcopy(self.init_state)  # 重置状态
        self.energy = copy.deepcopy(self.energy_total)  # 重置能量
        self.position = self.state[0:3]  # 重置位置
        self.flying_time = 0  # 重置飞行时间
        self.distance_end_point = dist(self.position, self.end_point)  # 重置距离
        self.sensing_total = 0  # 重置感知总量
        self.communication_total = 0  # 重置通信总量
        self._reset_antenna_state()
        self.last_tau_a = 0.0
        self.last_phi_action = 0.0
        self.last_phi_action_delta = 0.0
        self.last_phi_delta = 0.0
        self.last_yaw_action = 0.0
        self.last_yaw_action_delta = 0.0
        self.last_yaw_rate = float(self.state[8])
        self.last_yaw_acc = 0.0
        self.last_dot_phi = float(self.state[15])
        self.last_ddot_phi = 0.0

    # reset_random_init 方法：随机重置初始状态
    def reset_random_init(self):
        self.state = copy.deepcopy(self.init_state)
        self.energy = random.random() * copy.deepcopy(self.energy_total)  # 随机能量
        self.state[13] = self.energy
        # 随机位置
        self.state[0] = self.x_min + random.random() * self.x_scale  # 随机x
        self.state[1] = self.y_min + random.random() * self.y_scale  # 随机y
        self.state[2] = self.z_min + random.random() * self.z_scale  # 随机z
        self.position = self.state[0:3]
        self.flying_time = 0
        self.distance_end_point = dist(self.position, self.end_point)
        self.sensing_total = 0
        self.communication_total = 0
        self._reset_antenna_state()
        self.last_tau_a = 0.0
        self.last_phi_action = 0.0
        self.last_phi_action_delta = 0.0
        self.last_phi_delta = 0.0
        self.last_yaw_action = 0.0
        self.last_yaw_action_delta = 0.0
        self.last_yaw_rate = float(self.state[8])
        self.last_yaw_acc = 0.0
        self.last_dot_phi = float(self.state[15])
        self.last_ddot_phi = 0.0

    # reset_random_location 方法：如果位置超出边界则随机重置
    def reset_random_location(self):
        # 检查y边界
        if self.state[1] < map_scale['y_min'] or self.state[1] > map_scale['y_max']:
            self.state[1] = self.y_min + random.random() * self.y_scale

        # 检查z边界
        if self.state[2] < map_scale['z_min'] or self.state[2] > map_scale['z_max']:
            self.state[2] = self.z_min + random.random() * self.z_scale

        self.position = self.state[0:3]
        self.distance_end_point = dist(self.position, self.end_point)


# Environment 类：强化学习环境
# 作用：管理无人机和目标的交互，计算奖励和状态观测，实现环境接口
class Environment(object):
    # 初始化方法：创建环境实例
    # 参数：
    #   uav_init_state: 无人机初始状态
    #   target_position: 目标初始位置
    #   uav_end_point: 无人机目标终点
    #   init_energy: 初始能量
    #   time_slot: 时间槽长度
    def __init__(self, uav_init_state, target_position, uav_end_point, init_energy, time_slot):
        self.time_slot = time_slot  # time_slot: time_slot_length
        self.time_index = 0  # 当前时间索引
        self.target = Target(target_position)  # 创建目标对象
        self.uav = Uav(uav_init_state, time_slot, init_energy, uav_end_point)  # 创建无人机对象
        self.rewards_step = {'num': 0, 'r_height': 0, 'r_arrive': 0, 'r_bound': 0, 'r_rate': 0, 'r_energy': 0, 'r_all': 0}  # 存储过程奖励

        self.observation_dim = 29  # 14 UAV + 3 endpoint + 3 target + 2 target velocity + 2 antenna + 4 angle features + 1 sensing total
        self.action_dim = 5  # 4 flight controls + 1 antenna angle-increment command; Fixed-ULA ignores action[4]
        self.theta_ref = None
        self.return_phase = False

        print('----------------Environment Built!--------------------')


    def _wrap_angle(self, angle):
        return np.arctan2(np.sin(angle), np.cos(angle))

    def _body_yaw(self):
        q0, q1, q2, q3 = self.uav.state[9:13]
        return np.arctan2(2 * (q0 * q3 + q1 * q2), 1 - 2 * (q2 ** 2 + q3 ** 2))

    def _beam_gain(self, theta_ref, theta_beam):
        return beam_gain(theta_ref, theta_beam)

    def _td_iscc_rates_for_beam(self, theta_beam):
        pos = self.uav.position
        bs_position = np.array([0., 2000., 30.])
        theta_c = np.arctan2(bs_position[1] - pos[1], bs_position[0] - pos[0])
        theta_s = np.arctan2(self.target.position[1] - pos[1], self.target.position[0] - pos[0])
        bs_dist = dist(pos, bs_position)
        target_dist = dist(pos, self.target.position)

        gain_c = self._beam_gain(theta_c, theta_beam)
        gain_s = self._beam_gain(theta_s, theta_beam)
        rate_c_raw = log2(1 + (gain_c * lambda1) / max(bs_dist ** 2, 1e-9))
        rate_s_raw = log2(1 + (gain_s * lambda2) / max(target_dist ** 4, 1e-9))
        rate_scale = float(isac_config.get('rate_scale', 10.0))
        video_rate = float(isac_config.get('video_rate', 2.0))
        rho_upper = (rate_scale * rate_c_raw - video_rate) / (rate_scale * (rate_c_raw + rate_s_raw) + 1e-9)
        rho = float(np.clip(rho_upper, 0.0, 1.0))
        rc = rate_scale * (1.0 - rho) * rate_c_raw
        rr = rate_scale * rho * rate_s_raw
        return rc, rr, rho, theta_c, theta_s

    def _optimal_beam_direction(self):
        n = int(antenna_config.get('angle_search_points', 181))
        n = max(31, n)
        if n % 2 == 0:
            n += 1
        candidates = np.linspace(-np.pi, np.pi, n)
        best_theta = 0.0
        best_utility = -1e30
        best_rc, best_rr, best_rho = 0.0, 0.0, 0.0
        video_rate = float(isac_config.get('video_rate', 2.0))
        comm_penalty = float(antenna_config.get('angle_comm_penalty', 10.0))

        for theta in candidates:
            rc, rr, rho, _, _ = self._td_iscc_rates_for_beam(theta)
            shortage = max(0.0, rr + video_rate - rc)
            utility = rr - comm_penalty * shortage ** 2
            if utility > best_utility:
                best_utility = utility
                best_theta = float(theta)
                best_rc, best_rr, best_rho = rc, rr, rho

        return best_theta, best_utility, best_rc, best_rr, best_rho


    # step 方法：执行一个时间步的环境交互
    # 参数：
    #   control: 控制动作 [4维]
    #   dt: 时间步长，默认1.0
    #   target_control: 是否控制目标运动，默认False
    #   vx, vy: 目标速度控制（当target_control=True时使用）
    # 返回：
    #   state_: 下一状态观测
    #   [reward, cost]: 奖励和成本
    #   done: 是否结束
    #   info: 额外信息
    def step(self, control, dt=1., target_control=False, vx=0., vy=0):
        """
        :param control:
        :param dt:
        :return:
        """
        control = np.asarray(control, dtype=np.float64)
        if control.shape != (self.action_dim,):
            raise ValueError(
                f"Expected a joint action with shape ({self.action_dim},), "
                f"received {control.shape}"
            )
        self.time_index += dt  # 更新时间索引
        last_dis = self.uav.distance_end_point  # 上一步到终点的距离
        tracking_lookahead = float(isac_config.get('tracking_lookahead_time', 0.0))
        last_target_pred = self.target.position + np.array([self.target.vx, self.target.vy, 0.0]) * tracking_lookahead
        last_dis_target = dist(self.uav.position, last_target_pred)  # distance to previous predicted target point
        last_energy = self.uav.energy  # 上一步能量

        reward = 0.  # 总奖励
        cost = 0.  # 总成本
        height_con = 0  # 高度约束违反标志
        commun_con = 0  # 通信约束违反标志

        # 更新目标位置
        if target_control:
            self.target.step_velocity(vx, vy, dt)  # 使用指定速度
        else:
            self.target.step(dt)  # 随机运动

        # 执行无人机动作；reward/cost 在下面按论文约束统一计算
        _ = self.uav.step(control, self.target.position, dt)
        self.rewards_step['r_height'] = 0.0

        # 计算当前位置到终点和目标的距离
        dis = dist(self.uav.position, self.uav.end_point)  # 到终点距离
        target_pred = self.target.position + np.array([self.target.vx, self.target.vy, 0.0]) * tracking_lookahead
        dis_target = dist(self.uav.position, target_pred)  # distance to predicted target point
        dis_target_actual = dist(self.uav.position, self.target.position)

        # # 判断是否到达终点（距离小于20）
        # if dis <= 20.:
        #     arrive_flag = 1  # 已到达
        # else:
        #     arrive_flag = 0  # 未到达

        # # 根据能量和到达状态计算奖励
        # if self.uav.energy <= 0:
        #     self.uav.energy = 0.  # 能量清零
        #     done = 1  #  episode结束
        #     reward_tmp = 0 
        #     dis_cost = dis * 5  # 坠毁重罚
        #     arrive_flag = 0

        # # 2. 提前到达终点，立刻通关
        # elif dis <= 20.0:
        #     arrive_flag = 1
        #     done = 1  # 到达立刻结束回合
        #     dis_cost = 0
            
        #     # 巨额通关奖励 + 剩余电量折算奖金+ 累计感知奖励
        #     # 剩余能量越多，奖励越大
        #     energy_bonus = self.uav.energy * 20.0  
        #     reward_tmp = 1000.0 + energy_bonus + self.uav.sensing_total*5
            
        # # 3. 还在飞行途中
        # else:
        #     arrive_flag = 0
        #     done = 0
        #     reward_tmp = 0
        #     dis_cost = 0

        # cost += dis_cost  # 累加距离成本
        # self.rewards_step['r_arrive'] = reward_tmp  # 到达奖励
        # self.rewards_step['c_arrive'] = dis  # 到达成本
        # reward += reward_tmp  # 累加奖励

        # # 检查高度约束
        # if self.uav.position[2] < 60:
        #     height_con = 1  # 高度过低

        # # 检查边界约束
        # if self.uav.position[0] > 600 or self.uav.position[0] < -300 or \
        #         self.uav.position[1] > 3100 or self.uav.position[1] < 2500 or \
        #         self.uav.position[2] > 200 or self.uav.position[2] < 30:
        #     done = 1  # 超出边界，结束
        #     #--------修改越界惩罚------4
        #     reward_tmp = -1000  # 禁止撞墙
        #     cost += 5*dis  # 禁止坠毁
        # else:
        #     reward_tmp = dt  # 保持在边界内给予时间奖励
        # self.rewards_step['r_bound'] = reward_tmp  # 边界奖励
        # reward += reward_tmp  # 累加奖励

        # # 检查通信约束
        # if self.uav.video_rate*dt > self.uav.com_rate:
        #     cost_tmp = (self.uav.video_rate * dt - self.uav.com_rate)  # 通信不足的成本
        #     reward_tmp = 0.  # 无奖励
        #     commun_con = 1  # 通信约束违反
        # else:
        #     cost_tmp = 0.  # 无成本
        #     reward_tmp = self.uav.sen_rate  # 感知速率作为奖励
        # self.rewards_step['r_rate'] = reward_tmp  # 速率奖励
        # self.rewards_step['c_rate'] = cost_tmp  # 速率成本
        # reward += reward_tmp  # 累加奖励
        # cost += cost_tmp  # 累加成本

        # #--------检查天线旋转机械约束----1
        # phi_current = self.uav.state[14]
        # if abs(phi_current) > self.uav.phi_max:
        #     cost_tmp = abs(phi_current) - self.uav.phi_max
        #     reward_tmp = 0.
        # else:
        #     cost_tmp = 0.
        #     reward_tmp = dt * 0.1 # 安全范围内给个极小奖励
            
        # self.rewards_step['r_phi'] = reward_tmp
        # self.rewards_step['c_phi'] = cost_tmp
        # reward += reward_tmp
        # cost += cost_tmp
        # #----------------------------1

        # # 能量相关奖励
        # if self.uav.energy < 15:
        #     reward_tmp = max(last_dis - dis, 0)  # 能量低时，接近终点给予奖励
        # else:
        #     reward_tmp = max(last_dis_target - dis_target, 0)  # 能量充足时，接近目标给予奖励
        # self.rewards_step['r_energy'] = reward_tmp  # 能量奖励
        # reward += reward_tmp  # 累加奖励

        # # 记录总奖励和成本
        # self.rewards_step['r_all'] = reward
        # self.rewards_step['c_all'] = cost

        # self.uav.distance_end_point = dis  # 更新无人机到终点距离

        # state_ = self.observation_state()  # 获取观测状态

        # info = {'cost': cost, 'arrive_flag': arrive_flag,
        #         'height_con': height_con, 'commun_con': commun_con}  # 返回额外信息
        # return state_, [reward, cost], done, info

        # =====================================================================
        # Paper-aligned reward/cost structure for TD-ISCC with rotatable antenna
        # =====================================================================
        cfg = isac_config
        rotatable_antenna = bool(antenna_config.get('rotatable', True))

        done = 0
        arrive_flag = 0
        energy_used = max(last_energy - self.uav.energy, 0.0)

        # ---------------- cost: communication shortage + safety + energy depletion
        energy_cost = 0.0
        if self.uav.energy <= 0:
            self.uav.energy = 0.0
            done = 1
            energy_cost = dis * float(cfg.get('energy_cost_weight', 5.0))
        cost += energy_cost

        height_cost = 0.0
        if self.uav.position[2] < 100:
            height_con = 1
            height_cost = (100.0 - self.uav.position[2]) * float(cfg.get('height_cost_weight', 10.0))

        boundary_cost = 0.0
        # x is intentionally not bounded; y/z retain the safe-airspace constraint.
        if self.uav.position[1] > 3100 or self.uav.position[1] < 1500 or \
                self.uav.position[2] > 300 or self.uav.position[2] < 60:
            done = 1
            boundary_cost = dis * float(cfg.get('boundary_cost_weight', 5.0))
        cost += height_cost + boundary_cost
        self.rewards_step['r_bound'] = 0.0
        self.rewards_step['c_bound'] = height_cost + boundary_cost

        required_comm = self.uav.sen_rate + self.uav.video_rate * dt
        communication_satisfied = self.uav.com_rate >= required_comm
        if not communication_satisfied:
            shortage = required_comm - self.uav.com_rate
            cost_tmp = shortage * float(cfg.get('comm_cost_weight', 10.0))
            commun_con = 1
        else:
            cost_tmp = 0.0
        cost += cost_tmp
        self.rewards_step['c_rate'] = cost_tmp

        # Keep sensing reward continuous. Communication shortage is handled by
        # the independent cost critic instead of switching the task reward off.
        effective_sensing_data = self.uav.sen_rate
        sensing_reward_normalizer = max(
            float(cfg.get('sensing_reward_normalizer', 1.0)), 1e-9
        )
        sensing_reward_raw = (
            effective_sensing_data * float(cfg.get('sensing_reward_weight', 1.0))
        )
        sensing_reward = sensing_reward_raw / sensing_reward_normalizer
        reward += sensing_reward
        self.rewards_step['r_rate'] = sensing_reward
        self.rewards_step['r_rate_raw'] = sensing_reward_raw
        self.rewards_step['effective_sensing_data'] = effective_sensing_data

        return_margin = float(cfg.get('return_energy_margin', 15.0))
        return_energy_per_meter = max(float(cfg.get('return_energy_per_meter', 0.10)), 1e-9)
        returnable_distance = max(0.0, (self.uav.energy - return_margin) / return_energy_per_meter)
        return_start_time = float(cfg.get('return_start_time', 0.0))
        energy_return_trigger = dis > returnable_distance
        time_return_trigger = return_start_time > 0.0 and self.time_index >= return_start_time
        low_energy_trigger = self.uav.energy <= return_margin
        if energy_return_trigger or time_return_trigger or low_energy_trigger:
            self.return_phase = True

        if self.return_phase:
            guide_reward = (last_dis - dis) * float(cfg.get('return_reward_weight', 4.0))
            track_align_reward = 0.0
            track_reverse_penalty = 0.0
            track_velocity_projection = 0.0
        else:
            guide_reward = (last_dis_target - dis_target) * float(cfg.get('tracking_reward_weight', 2.0))
            track_vec = target_pred - self.uav.position
            track_norm = np.linalg.norm(track_vec)
            if track_norm > 1e-9:
                track_dir = track_vec / track_norm
                track_velocity_projection = float(np.dot(self.uav.state[3:6], track_dir))
            else:
                track_velocity_projection = 0.0
            track_align_reward = (
                float(cfg.get('tracking_align_reward_weight', 0.0)) *
                track_velocity_projection / max(self.uav.velocity_max, 1e-9)
            )
            track_reverse_penalty = (
                float(cfg.get('tracking_reverse_penalty_weight', 0.0)) *
                max(0.0, -track_velocity_projection / max(self.uav.velocity_max, 1e-9))
            )
            guide_reward += track_align_reward - track_reverse_penalty
        reward += guide_reward
        self.rewards_step['r_energy'] = guide_reward
        self.rewards_step['r_guide'] = guide_reward
        self.rewards_step['r_track_align'] = track_align_reward
        self.rewards_step['r_track_reverse'] = -track_reverse_penalty
        self.rewards_step['track_velocity_projection'] = track_velocity_projection
        self.rewards_step['target_speed'] = float(np.hypot(self.target.vx, self.target.vy))
        self.rewards_step['target_vx'] = float(self.target.vx)
        self.rewards_step['target_vy'] = float(self.target.vy)
        self.rewards_step['target_pred_x'] = float(target_pred[0])
        self.rewards_step['target_pred_y'] = float(target_pred[1])
        self.rewards_step['target_pred_z'] = float(target_pred[2])
        self.rewards_step['dist_target_pred'] = dis_target
        self.rewards_step['dist_target_actual'] = dis_target_actual
        self.rewards_step['tracking_lookahead'] = tracking_lookahead
        self.rewards_step['return_phase'] = 1.0 if self.return_phase else 0.0
        self.rewards_step['returnable_distance'] = returnable_distance
        self.rewards_step['return_energy_trigger'] = 1.0 if energy_return_trigger else 0.0
        self.rewards_step['return_time_trigger'] = 1.0 if time_return_trigger else 0.0

        speed_norm = np.linalg.norm(self.uav.state[3:6]) / max(self.uav.velocity_max, 1e-9)
        slow_radius = float(cfg.get('return_slow_radius', 150.0))
        slow_factor = max(0.0, (slow_radius - dis) / max(slow_radius, 1e-9)) if self.return_phase else 0.0
        return_slow_penalty = float(cfg.get('return_speed_penalty_weight', 0.0)) * slow_factor * speed_norm ** 2
        reward -= return_slow_penalty
        self.rewards_step['r_return_slow'] = -return_slow_penalty
        self.rewards_step['return_slow_factor'] = slow_factor

        energy_save_reward = -energy_used * float(cfg.get('energy_save_weight', 0.05))
        reward += energy_save_reward
        self.rewards_step['r_energy_save'] = energy_save_reward

        yaw_action = self.uav.last_yaw_action
        yaw_action_delta = self.uav.last_yaw_action_delta
        yaw_rate = self.uav.last_yaw_rate
        yaw_acc = self.uav.last_yaw_acc
        yaw_smooth_penalty = (
            float(cfg.get('yaw_action_smooth_weight', 0.0)) * yaw_action ** 2 +
            float(cfg.get('yaw_action_delta_weight', 0.0)) * yaw_action_delta ** 2 +
            float(cfg.get('yaw_rate_smooth_weight', 0.0)) * yaw_rate ** 2 +
            float(cfg.get('yaw_acc_smooth_weight', 0.0)) * yaw_acc ** 2
        )
        reward -= yaw_smooth_penalty
        self.rewards_step['r_yaw_smooth'] = -yaw_smooth_penalty
        self.rewards_step['yaw_action'] = yaw_action
        self.rewards_step['yaw_action_delta'] = yaw_action_delta
        self.rewards_step['yaw_rate'] = yaw_rate
        self.rewards_step['yaw_acc'] = yaw_acc

        dot_phi = self.uav.state[15] if rotatable_antenna else 0.0
        ddot_phi = self.uav.last_ddot_phi if rotatable_antenna else 0.0
        phi_step = self.uav.last_phi_delta if rotatable_antenna else 0.0
        phi_action_delta = self.uav.last_phi_action_delta if rotatable_antenna else 0.0

        theta_opt, theta_opt_utility, theta_opt_rc, theta_opt_rr, theta_opt_rho = self._optimal_beam_direction()
        theta_body = self._body_yaw()
        theta_ra = theta_body + (self.uav.state[14] if rotatable_antenna else 0.0)
        alpha_ref = float(antenna_config.get('theta_ref_smooth_alpha', 0.15))
        alpha_ref = float(np.clip(alpha_ref, 0.0, 1.0))
        if self.theta_ref is None:
            self.theta_ref = theta_opt
        else:
            self.theta_ref = self._wrap_angle(self.theta_ref + alpha_ref * self._wrap_angle(theta_opt - self.theta_ref))
        angle_error = self._wrap_angle(theta_ra - self.theta_ref)
        angle_reward = (float(antenna_config.get('angle_reward_weight', 2.0)) * np.cos(angle_error) -
                        float(antenna_config.get('angle_error_penalty_weight', 0.0)) * angle_error ** 2)
        reward += angle_reward

        antenna_smooth_penalty = (
            float(antenna_config.get('dot_phi_smooth_weight', 0.05)) * (dot_phi / max(self.uav.dot_phi_max, 1e-9)) ** 2 +
            float(antenna_config.get('ddot_phi_smooth_weight', 0.10)) * (ddot_phi / max(self.uav.ddot_phi_max, 1e-9)) ** 2 +
            float(antenna_config.get('phi_step_smooth_weight', 0.0)) * (phi_step / max(self.uav.delta_phi_max, 1e-9)) ** 2 +
            float(antenna_config.get('phi_action_smooth_weight', 0.0)) * phi_action_delta ** 2
        )
        reward -= antenna_smooth_penalty

        phi_speed_over = max(0.0, abs(dot_phi) - self.uav.dot_phi_max)
        phi_acc_over = max(0.0, abs(ddot_phi) - self.uav.ddot_phi_max)
        phi_cost = (float(antenna_config.get('dot_phi_cost_weight', 2.0)) * phi_speed_over ** 2 +
                    float(antenna_config.get('ddot_phi_cost_weight', 5.0)) * phi_acc_over ** 2)
        cost += phi_cost

        self.rewards_step['r_phi'] = angle_reward - antenna_smooth_penalty
        self.rewards_step['r_phi_align'] = angle_reward
        self.rewards_step['r_phi_smooth'] = -antenna_smooth_penalty
        self.rewards_step['c_phi'] = phi_cost
        self.rewards_step['theta_opt'] = theta_opt
        self.rewards_step['theta_ref'] = self.theta_ref
        self.rewards_step['phi_action_delta'] = phi_action_delta
        self.rewards_step['phi_step'] = phi_step
        self.rewards_step['theta_opt_rc'] = theta_opt_rc
        self.rewards_step['theta_opt_rr'] = theta_opt_rr
        self.rewards_step['theta_opt_rho'] = theta_opt_rho

        arrive_reward = 0.0
        if dis <= 20.0:
            arrive_flag = 1
            done = 1
            arrive_reward = (float(cfg.get('arrival_reward', 1000.0)) +
                             self.uav.energy * float(cfg.get('arrival_energy_weight', 2.0)) +
                             self.uav.sensing_total * float(cfg.get('arrival_sensing_weight', 10.0)))
            reward += arrive_reward
        self.rewards_step['r_arrive'] = arrive_reward
        self.rewards_step['c_arrive'] = energy_cost

        raw_cost = cost
        cost_normalizer = max(float(cfg.get('cost_normalizer', 1.0)), 1e-9)
        cost = raw_cost / cost_normalizer
        for cost_key in ('c_bound', 'c_rate', 'c_phi', 'c_arrive'):
            self.rewards_step[cost_key + '_raw'] = self.rewards_step.get(cost_key, 0.0)
            self.rewards_step[cost_key] = self.rewards_step.get(cost_key, 0.0) / cost_normalizer

        self.rewards_step['r_all'] = reward
        self.rewards_step['c_all_raw'] = raw_cost
        self.rewards_step['c_all'] = cost
        self.uav.distance_end_point = dis

        state_ = self.observation_state()
        info = {'cost': cost, 'raw_cost': raw_cost,
                'cost_normalizer': cost_normalizer,
                'effective_sensing_data': effective_sensing_data,
                'sensing_reward_raw': sensing_reward_raw,
                'sensing_reward': sensing_reward,
                'arrive_flag': arrive_flag,
                'height_con': height_con, 'commun_con': commun_con,
                'required_comm': required_comm,
                'return_phase': 1.0 if self.return_phase else 0.0,
                'returnable_distance': returnable_distance,
                'theta_opt': theta_opt,
                'theta_opt_rc': theta_opt_rc,
                'theta_opt_rr': theta_opt_rr,
                'theta_opt_rho': theta_opt_rho}
        return state_, [reward, cost], done, info

    # reset 方法：重置环境到初始状态
    def reset(self):
        self.time_index = 0  # 重置时间
        self.uav.reset()  # ?????
        self.target.reset()  # ????
        self.theta_ref = None
        self.return_phase = False
        state_ = self.observation_state()  # 获取初始观测
        return state_

    # reset_random_location 方法：随机重置无人机位置
    def reset_random_location(self):
        self.uav.reset_random_location()  # 随机重置无人机位置

    # reset_random_init 方法：完全随机重置环境
    def reset_random_init(self):
        self.time_index = 0  # 重置时间
        self.uav.reset_random_init()  # 随机重置无人机
        self.target.reset()  # 重置目标
        self.theta_ref = None
        self.return_phase = False
        state_ = self.observation_state()  # 获取观测
        return state_

    # observation_state 方法：生成状态观测向量
    # 返回：归一化的观测向量，包含无人机状态、相对位置、目标信息等
    def observation_state(self):
        observation = []  # 初始化观测列表

        # 无人机位置（归一化）
        observation = np.append(observation, (self.uav.position[0] - self.uav.x_min) / self.uav.x_scale)  # x位置
        observation = np.append(observation, (self.uav.position[1] - self.uav.y_min) / self.uav.y_scale)  # y位置
        observation = np.append(observation, (self.uav.position[2] - self.uav.z_min) / self.uav.z_scale)  # z位置（高度）

        # 无人机速度（归一化）
        observation = np.append(observation, self.uav.state[3:6] / self.uav.velocity_max)  # vx, vy, vz

        # 无人机其他状态（角度、角速度等）
        observation = np.append(observation, self.uav.state[6:13])  # phi, theta, psi, p, q, r, dot_phi等

        # 无人机能量（归一化）
        observation = np.append(observation, self.uav.energy / self.uav.energy_total)

        # 相对终点位置（归一化）
        observation = np.append(observation,
                                (self.uav.end_point[0] - self.uav.position[0]) / self.uav.x_scale)  # 相对x
        observation = np.append(observation,
                                (self.uav.end_point[1] - self.uav.position[1]) / self.uav.y_scale)  # 相对y
        observation = np.append(observation,
                                (self.uav.end_point[2] - self.uav.position[2]) / self.uav.z_scale)  # 相对z

        # 相对目标位置（归一化）
        observation = np.append(observation,
                                (self.target.position[0] - self.uav.position[0]) / self.uav.x_scale)  # 相对x
        observation = np.append(observation,
                                (self.target.position[1] - self.uav.position[1]) / self.uav.y_scale)  # 相对y
        observation = np.append(observation,
                                (self.target.position[2] - self.uav.position[2]) / self.uav.z_scale)  # 相对z

        # 目标速度（归一化）
        observation = np.append(observation,
                                (self.target.vx - self.target.vx_min) / self.target.vx_scale)  # vx
        observation = np.append(observation,
                                (self.target.vy - self.target.vy_min) / self.target.vy_scale)  # vy

        #-----天线部分----1
        # 360-degree servo: observe wrapped phi, not accumulated absolute angle.
        rotatable_antenna = bool(antenna_config.get('rotatable', True))
        if rotatable_antenna:
            phi_wrapped = np.arctan2(np.sin(self.uav.state[14]), np.cos(self.uav.state[14]))
            observation = np.append(observation, phi_wrapped / np.pi)
            observation = np.append(observation, self.uav.state[15] / self.uav.dot_phi_max)
        else:
            observation = np.append(observation, 0.0)
            observation = np.append(observation, 0.0)

        # Channel gain is computed in utils.py only from theta_RA = body_yaw + antenna_phi.
        pos = self.uav.position
        q0, q1, q2, q3 = self.uav.state[9:13]
        theta_body = np.arctan2(2*(q0*q3 + q1*q2), 1 - 2*(q2**2 + q3**2))
        theta_RA = theta_body + (self.uav.state[14] if rotatable_antenna else 0.0)

        bs_position = np.array([0., 2000., 30.])
        theta_c = np.arctan2(bs_position[1] - pos[1], bs_position[0] - pos[0])
        theta_s = np.arctan2(self.target.position[1] - pos[1], self.target.position[0] - pos[0])

        err_c = self._wrap_angle(theta_c - theta_RA)
        err_s = self._wrap_angle(theta_s - theta_RA)
        observation = np.append(observation, np.sin(err_s))
        observation = np.append(observation, np.cos(err_s))
        observation = np.append(observation, np.sin(err_c))
        observation = np.append(observation, np.cos(err_c))
        #-----------------1

        # 感知总量（归一化）
        observation = np.append(observation, (self.uav.sensing_total / 1000.))

        return observation
