"""Heterogeneous cooperative MASAC with two actors and a centralized twin critic."""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from masac_buffer import JointReplayBuffer


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_mlp(input_dim, output_dim, hidden_dims=(128, 256, 256, 256, 256, 128)):
    layers = []
    dimensions = (input_dim, *hidden_dims, output_dim)
    for index in range(len(dimensions) - 2):
        layers.extend((nn.Linear(dimensions[index], dimensions[index + 1]), nn.ReLU()))
    layers.append(nn.Linear(dimensions[-2], dimensions[-1]))
    return nn.Sequential(*layers)


class SquashedGaussianActor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action=1.0):
        super().__init__()
        self.action_dim = int(action_dim)
        self.max_action = float(max_action)
        self.backbone = nn.Sequential(
            build_mlp(state_dim, 128, hidden_dims=(128, 256, 256, 256, 256)),
            nn.ReLU(),
        )
        self.mean = nn.Linear(128, self.action_dim)
        self.log_std = nn.Linear(128, self.action_dim)

    def forward(self, state, deterministic=False, with_logprob=True, sum_logprob=True):
        features = self.backbone(state)
        mean = self.mean(features)
        log_std = self.log_std(features).clamp(-20.0, 2.0)
        distribution = Normal(mean, log_std.exp())
        pre_tanh = mean if deterministic else distribution.rsample()

        log_prob = None
        if with_logprob:
            log_prob = distribution.log_prob(pre_tanh)
            correction = 2.0 * (np.log(2.0) - pre_tanh - F.softplus(-2.0 * pre_tanh))
            log_prob = log_prob - correction
            if sum_logprob:
                log_prob = log_prob.sum(dim=-1, keepdim=True)

        action = self.max_action * torch.tanh(pre_tanh)
        return action, log_prob


class CentralizedTwinCritic(nn.Module):
    def __init__(self, state_dim, joint_action_dim):
        super().__init__()
        input_dim = int(state_dim) + int(joint_action_dim)
        self.q1 = build_mlp(input_dim, 1)
        self.q2 = build_mlp(input_dim, 1)

    def forward(self, state, joint_action):
        features = torch.cat((state, joint_action), dim=-1)
        return self.q1(features), self.q2(features)


class MASAC:
    """Two policies with independent centralized reward and cost critics."""

    def __init__(
        self,
        state_dim,
        uav_action_dim=4,
        antenna_action_dim=1,
        max_action=1.0,
        actor_lr=1e-4,
        critic_lr=3e-4,
        alpha_lr=3e-4,
        gamma=0.99,
        tau=0.005,
        batch_size=256,
        replay_capacity=50_000,
        initial_alpha_uav=1.0,
        initial_alpha_antenna=1.0,
        policy_delay=2,
        cost_limit=0.05,
        lagrange_lr=1e-5,
        initial_lagrange=0.1,
        max_lagrange=10.0,
        replay_device=None,
        single_actor=False,
        switch_reward=False,
    ):
        self.state_dim = int(state_dim)
        self.uav_action_dim = int(uav_action_dim)
        self.antenna_action_dim = int(antenna_action_dim)
        self.joint_action_dim = self.uav_action_dim + self.antenna_action_dim
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.batch_size = int(batch_size)
        self.policy_delay = max(1, int(policy_delay))
        self.cost_limit = float(cost_limit)
        self.max_lagrange = float(max_lagrange)
        self.update_step = 0

        self.switch_reward = switch_reward
        self.single_actor = single_actor
        if single_actor:
            self.actor = SquashedGaussianActor(
                self.state_dim, self.joint_action_dim, max_action
            ).to(device)
            self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        else:
            self.actor_uav = SquashedGaussianActor(
                self.state_dim, self.uav_action_dim, max_action
            ).to(device)
            self.actor_antenna = SquashedGaussianActor(
                self.state_dim, self.antenna_action_dim, max_action
            ).to(device)
        self.critic = CentralizedTwinCritic(
            self.state_dim, self.joint_action_dim
        ).to(device)
        self.critic_target = CentralizedTwinCritic(
            self.state_dim, self.joint_action_dim
        ).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_target.requires_grad_(False)
        if not self.switch_reward:
            self.cost_critic = CentralizedTwinCritic(
                self.state_dim, self.joint_action_dim
            ).to(device)
            self.cost_critic_target = CentralizedTwinCritic(
                self.state_dim, self.joint_action_dim
            ).to(device)
            self.cost_critic_target.load_state_dict(self.cost_critic.state_dict())
            self.cost_critic_target.requires_grad_(False)

        if not single_actor:
            self.actor_uav_optimizer = torch.optim.Adam(
                self.actor_uav.parameters(), lr=actor_lr
            )
            self.actor_antenna_optimizer = torch.optim.Adam(
                self.actor_antenna.parameters(), lr=actor_lr
            )
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)
        if not self.switch_reward:
            self.cost_critic_optimizer = torch.optim.Adam(
                self.cost_critic.parameters(), lr=critic_lr
            )

        self.log_alpha_uav = torch.tensor(
            np.log(initial_alpha_uav), dtype=torch.float32, device=device, requires_grad=True
        )
        self.log_alpha_antenna = torch.tensor(
            np.log(initial_alpha_antenna), dtype=torch.float32, device=device,
            requires_grad=True,
        )
        self.alpha_uav_optimizer = torch.optim.Adam([self.log_alpha_uav], lr=alpha_lr)
        self.alpha_antenna_optimizer = torch.optim.Adam(
            [self.log_alpha_antenna], lr=alpha_lr
        )
        if not self.switch_reward:
            self.log_lagrange = torch.tensor(
                np.log(initial_lagrange), dtype=torch.float32, device=device,
                requires_grad=True,
            )
            self.lagrange_optimizer = torch.optim.Adam(
                [self.log_lagrange], lr=lagrange_lr
            )
        self.target_entropy_uav = -float(self.uav_action_dim)
        self.target_entropy_antenna = -float(self.antenna_action_dim)

        buffer_device = device if replay_device is None else replay_device
        self.replay_buffer = JointReplayBuffer(
            replay_capacity, self.state_dim, self.joint_action_dim, buffer_device
        )

    @property
    def alpha_uav(self):
        return self.log_alpha_uav.exp()

    @property
    def alpha_antenna(self):
        return self.log_alpha_antenna.exp()

    @property
    def lagrange(self):
        return self.log_lagrange.exp().clamp(max=self.max_lagrange)

    def _sample_joint_policy(self, state):
        if self.single_actor:
            action, logp = self.actor(state, sum_logprob=False)
            uav, antenna = logp.split((self.uav_action_dim, self.antenna_action_dim), dim=-1)
            return action, uav.sum(dim=-1, keepdim=True), antenna.sum(dim=-1, keepdim=True)
        uav, logp_uav = self.actor_uav(state)
        antenna, logp_antenna = self.actor_antenna(state)
        return torch.cat((uav, antenna), dim=-1), logp_uav, logp_antenna

    @torch.no_grad()
    def choose_action(self, state, deterministic=False):
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device)
        if state_tensor.ndim == 1:
            state_tensor = state_tensor.unsqueeze(0)
        if self.single_actor:
            joint_action, _ = self.actor(state_tensor, deterministic, False)
        else:
            action_uav, _ = self.actor_uav(state_tensor, deterministic, False)
            action_antenna, _ = self.actor_antenna(state_tensor, deterministic, False)
            joint_action = torch.cat((action_uav, action_antenna), dim=-1)
        return joint_action.squeeze(0).cpu().numpy()

    def _policy_value(self, state, joint_action):
        q1, q2 = self.critic(state, joint_action)
        value = torch.minimum(q1, q2)
        if not self.switch_reward:
            c1, c2 = self.cost_critic(state, joint_action)
            value = value - self.lagrange.detach() * torch.maximum(c1, c2)
        return value

    def update(self):
        state, action, reward, cost, next_state, done = self.replay_buffer.sample(
            self.batch_size
        )
        if state.device != device:
            state, action, reward, cost, next_state, done = (
                item.to(device)
                for item in (state, action, reward, cost, next_state, done)
            )

        with torch.no_grad():
            next_joint_action, next_logp_uav, next_logp_antenna = self._sample_joint_policy(next_state)
            target_q1, target_q2 = self.critic_target(next_state, next_joint_action)
            target_soft_q = (
                torch.min(target_q1, target_q2)
                - self.alpha_uav * next_logp_uav
                - self.alpha_antenna * next_logp_antenna
            )
            target_q = reward + self.gamma * (1.0 - done) * target_soft_q
            if not self.switch_reward:
                target_cost_q1, target_cost_q2 = self.cost_critic_target(
                    next_state, next_joint_action
                )
                target_future_cost = torch.max(target_cost_q1, target_cost_q2)
                target_cost_q = cost + self.gamma * (1.0 - done) * target_future_cost

        current_q1, current_q2 = self.critic(state, action)
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(
            current_q2, target_q
        )
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        if not self.switch_reward:
            current_cost_q1, current_cost_q2 = self.cost_critic(state, action)
            cost_critic_loss = F.mse_loss(
                current_cost_q1, target_cost_q
            ) + F.mse_loss(current_cost_q2, target_cost_q)
            self.cost_critic_optimizer.zero_grad(set_to_none=True)
            cost_critic_loss.backward()
            self.cost_critic_optimizer.step()

            lagrange_loss = -(
                self.log_lagrange.exp() * (cost.detach().mean() - self.cost_limit)
            )
            self.lagrange_optimizer.zero_grad(set_to_none=True)
            lagrange_loss.backward()
            self.lagrange_optimizer.step()
            with torch.no_grad():
                self.log_lagrange.clamp_(
                    min=np.log(1e-8), max=np.log(self.max_lagrange)
                )

        self.update_step += 1
        actor_updated = self.update_step % self.policy_delay == 0
        uav_actor_loss = torch.tensor(float("nan"), device=device)
        antenna_actor_loss = torch.tensor(float("nan"), device=device)
        alpha_uav_loss = torch.tensor(float("nan"), device=device)
        alpha_antenna_loss = torch.tensor(float("nan"), device=device)

        if actor_updated:
            self.critic.requires_grad_(False)
            if not self.switch_reward:
                self.cost_critic.requires_grad_(False)
            if self.single_actor:
                joint_action, logp_uav, logp_antenna = self._sample_joint_policy(state)
                actor_loss = (
                    self.alpha_uav.detach() * logp_uav
                    + self.alpha_antenna.detach() * logp_antenna
                    - self._policy_value(state, joint_action)
                ).mean()
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                self.actor_optimizer.step()
            else:
                uav_action, logp_uav = self.actor_uav(state)
                antenna_action, logp_antenna = self.actor_antenna(state)
                uav_joint_action = torch.cat(
                    (uav_action, antenna_action.detach()), dim=-1
                )
                uav_actor_loss = (
                    self.alpha_uav.detach() * logp_uav
                    - self._policy_value(state, uav_joint_action)
                ).mean()

                antenna_joint_action = torch.cat(
                    (uav_action.detach(), antenna_action), dim=-1
                )
                antenna_actor_loss = (
                    self.alpha_antenna.detach() * logp_antenna
                    - self._policy_value(state, antenna_joint_action)
                ).mean()

                self.actor_uav_optimizer.zero_grad(set_to_none=True)
                self.actor_antenna_optimizer.zero_grad(set_to_none=True)
                uav_actor_loss.backward()
                antenna_actor_loss.backward()
                self.actor_uav_optimizer.step()
                self.actor_antenna_optimizer.step()

            alpha_uav_loss = -(
                self.log_alpha_uav
                * (logp_uav + self.target_entropy_uav).detach()
            ).mean()
            alpha_antenna_loss = -(
                self.log_alpha_antenna
                * (logp_antenna + self.target_entropy_antenna).detach()
            ).mean()
            self.alpha_uav_optimizer.zero_grad(set_to_none=True)
            alpha_uav_loss.backward()
            self.alpha_uav_optimizer.step()
            self.alpha_antenna_optimizer.zero_grad(set_to_none=True)
            alpha_antenna_loss.backward()
            self.alpha_antenna_optimizer.step()

            self.critic.requires_grad_(True)
            if not self.switch_reward:
                self.cost_critic.requires_grad_(True)

        with torch.no_grad():
            for parameter, target_parameter in zip(
                self.critic.parameters(), self.critic_target.parameters()
            ):
                target_parameter.mul_(1.0 - self.tau).add_(parameter, alpha=self.tau)
            if not self.switch_reward:
                for parameter, target_parameter in zip(
                    self.cost_critic.parameters(), self.cost_critic_target.parameters()
                ):
                    target_parameter.mul_(1.0 - self.tau).add_(parameter, alpha=self.tau)

        return {
            "critic_loss": float(critic_loss.detach()),
            **({} if self.switch_reward else {
                "cost_critic_loss": float(cost_critic_loss.detach()),
                "lagrange_loss": float(lagrange_loss.detach()),
                "lagrange": float(self.lagrange.detach()),
            }),
            **({"actor_loss": float(actor_loss.detach()) if actor_updated else float("nan")}
               if self.single_actor else {
                   "uav_actor_loss": float(uav_actor_loss.detach()),
                   "antenna_actor_loss": float(antenna_actor_loss.detach()),
               }),
            "alpha_uav_loss": float(alpha_uav_loss.detach()),
            "alpha_antenna_loss": float(alpha_antenna_loss.detach()),
            "batch_cost_mean": float(cost.detach().mean()),
            "alpha_uav": float(self.alpha_uav.detach()),
            "alpha_antenna": float(self.alpha_antenna.detach()),
            "actor_updated": float(actor_updated),
        }

    def save(self, path, training_step=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        policy_state = (
            {"actor": self.actor.state_dict(), "actor_optimizer": self.actor_optimizer.state_dict()}
            if self.single_actor else {
                "actor_uav": self.actor_uav.state_dict(),
                "actor_antenna": self.actor_antenna.state_dict(),
                "actor_uav_optimizer": self.actor_uav_optimizer.state_dict(),
                "actor_antenna_optimizer": self.actor_antenna_optimizer.state_dict(),
            }
        )
        torch.save({
            "single_actor": self.single_actor,
            **policy_state,
            "switch_reward": self.switch_reward,
            **({} if self.switch_reward else {
                "cost_critic": self.cost_critic.state_dict(),
                "cost_critic_target": self.cost_critic_target.state_dict(),
                "log_lagrange": self.log_lagrange.detach(),
                "cost_critic_optimizer": self.cost_critic_optimizer.state_dict(),
                "lagrange_optimizer": self.lagrange_optimizer.state_dict(),
            }),
            "state_dim": self.state_dim,
            "uav_action_dim": self.uav_action_dim,
            "antenna_action_dim": self.antenna_action_dim,
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "log_alpha_uav": self.log_alpha_uav.detach(),
            "log_alpha_antenna": self.log_alpha_antenna.detach(),
            "update_step": self.update_step,
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "alpha_uav_optimizer": self.alpha_uav_optimizer.state_dict(),
            "alpha_antenna_optimizer": self.alpha_antenna_optimizer.state_dict(),
            "training_step": training_step,
        }, path)

    def load(self, path, load_optimizers=True):
        try:
            checkpoint = torch.load(path, map_location=device, weights_only=True)
        except TypeError:
            checkpoint = torch.load(path, map_location=device)
        return self._load_state(checkpoint, load_optimizers)

    def _load_state(self, checkpoint, load_optimizers):
        if checkpoint.get("switch_reward", False) != self.switch_reward:
            raise ValueError("Checkpoint reward mode does not match the agent")
        if checkpoint.get("single_actor", False) != self.single_actor:
            raise ValueError("Checkpoint actor architecture does not match the agent")
        if checkpoint["state_dim"] != self.state_dim:
            raise ValueError("Checkpoint state dimension does not match this MASAC agent")
        if checkpoint["uav_action_dim"] != self.uav_action_dim or checkpoint[
            "antenna_action_dim"
        ] != self.antenna_action_dim:
            raise ValueError("Checkpoint action dimensions do not match this MASAC agent")

        if self.single_actor:
            self.actor.load_state_dict(checkpoint["actor"])
        else:
            self.actor_uav.load_state_dict(checkpoint["actor_uav"])
            self.actor_antenna.load_state_dict(checkpoint["actor_antenna"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.critic_target.load_state_dict(checkpoint["critic_target"])
        # Older reward-only checkpoints remain usable for evaluation. Their
        # cost critic starts untrained and must not be used to resume training.
        has_cost_critic = "cost_critic" in checkpoint
        if has_cost_critic:
            self.cost_critic.load_state_dict(checkpoint["cost_critic"])
            self.cost_critic_target.load_state_dict(checkpoint["cost_critic_target"])
        self.update_step = int(checkpoint.get("update_step", 0))
        with torch.no_grad():
            self.log_alpha_uav.copy_(checkpoint["log_alpha_uav"])
            self.log_alpha_antenna.copy_(checkpoint["log_alpha_antenna"])
            if "log_lagrange" in checkpoint:
                self.log_lagrange.copy_(checkpoint["log_lagrange"])
        if load_optimizers:
            if not has_cost_critic and not self.switch_reward:
                raise ValueError(
                    "Cannot resume training from a reward-only checkpoint: "
                    "it has no cost critic. Use it for evaluation or start a new run."
                )
            if self.single_actor:
                self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
            else:
                self.actor_uav_optimizer.load_state_dict(checkpoint["actor_uav_optimizer"])
                self.actor_antenna_optimizer.load_state_dict(
                    checkpoint["actor_antenna_optimizer"]
                )
            self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
            if not self.switch_reward:
                self.cost_critic_optimizer.load_state_dict(
                    checkpoint["cost_critic_optimizer"]
                )
            self.alpha_uav_optimizer.load_state_dict(
                checkpoint["alpha_uav_optimizer"]
            )
            self.alpha_antenna_optimizer.load_state_dict(
                checkpoint["alpha_antenna_optimizer"]
            )
            if not self.switch_reward:
                self.lagrange_optimizer.load_state_dict(checkpoint["lagrange_optimizer"])
        return checkpoint.get("training_step")

def load_evaluation_agent(checkpoint, state_dim, action_dim):
    try:
        data = torch.load(checkpoint, map_location=device, weights_only=True)
    except TypeError:
        data = torch.load(checkpoint, map_location=device)
    if data["uav_action_dim"] + data["antenna_action_dim"] != action_dim:
        raise ValueError("Checkpoint action dimensions do not match the environment")
    agent = MASAC(
        state_dim, data["uav_action_dim"], data["antenna_action_dim"],
        replay_capacity=1, replay_device="cpu", single_actor=data.get("single_actor", False),
        switch_reward=data.get("switch_reward", False),
    )
    step = agent._load_state(data, load_optimizers=False)
    actors = (agent.actor,) if agent.single_actor else (agent.actor_uav, agent.actor_antenna)
    for actor in actors:
        actor.eval()
    return agent, step
