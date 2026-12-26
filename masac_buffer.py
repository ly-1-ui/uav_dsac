"""Replay buffer for joint UAV and antenna transitions."""

from pathlib import Path

import numpy as np
import torch


class JointReplayBuffer:
    """Store explicit transitions so episode and ring-buffer boundaries are safe."""

    def __init__(self, capacity, state_dim, action_dim, device):
        self.capacity = int(capacity)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.device = torch.device(device)
        self.position = 0
        self.size = 0

        self.states = torch.empty(
            (self.capacity, self.state_dim), dtype=torch.float32, device=self.device
        )
        self.actions = torch.empty(
            (self.capacity, self.action_dim), dtype=torch.float32, device=self.device
        )
        self.rewards = torch.empty(
            (self.capacity, 1), dtype=torch.float32, device=self.device
        )
        self.costs = torch.empty(
            (self.capacity, 1), dtype=torch.float32, device=self.device
        )
        self.next_states = torch.empty_like(self.states)
        self.dones = torch.empty(
            (self.capacity, 1), dtype=torch.float32, device=self.device
        )

    def __len__(self):
        return self.size

    def add(self, state, action, reward, cost, next_state, done):
        index = self.position
        self.states[index].copy_(torch.as_tensor(state, dtype=torch.float32, device=self.device))
        self.actions[index].copy_(torch.as_tensor(action, dtype=torch.float32, device=self.device))
        self.rewards[index, 0] = float(reward)
        self.costs[index, 0] = float(cost)
        self.next_states[index].copy_(
            torch.as_tensor(next_state, dtype=torch.float32, device=self.device)
        )
        self.dones[index, 0] = float(done)

        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        if self.size < batch_size:
            raise ValueError(f"Replay buffer has {self.size} samples, need {batch_size}")
        indices = torch.randint(self.size, (batch_size,), device=self.device)
        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.costs[indices],
            self.next_states[indices],
            self.dones[indices],
        )

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.size == self.capacity:
            indices = torch.cat((
                torch.arange(self.position, self.capacity, device=self.device),
                torch.arange(0, self.position, device=self.device),
            ))
        else:
            indices = torch.arange(self.size, device=self.device)
        torch.save({
            "states": self.states[indices].cpu(),
            "actions": self.actions[indices].cpu(),
            "rewards": self.rewards[indices].cpu(),
            "costs": self.costs[indices].cpu(),
            "next_states": self.next_states[indices].cpu(),
            "dones": self.dones[indices].cpu(),
        }, path)

    def load(self, path):
        try:
            data = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            data = torch.load(path, map_location="cpu")
        size = int(data["states"].shape[0])
        if size > self.capacity:
            raise ValueError(f"Saved buffer size {size} exceeds capacity {self.capacity}")
        for destination, name in (
            (self.states, "states"),
            (self.actions, "actions"),
            (self.rewards, "rewards"),
            (self.next_states, "next_states"),
            (self.dones, "dones"),
        ):
            destination[:size].copy_(data[name].to(self.device))
        if "costs" in data:
            self.costs[:size].copy_(data["costs"].to(self.device))
        else:
            self.costs[:size].zero_()
        self.size = size
        self.position = size % self.capacity
