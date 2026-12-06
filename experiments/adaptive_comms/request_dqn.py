"""DQN request policy for the adaptive shared world model."""

from __future__ import annotations

import copy
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from agent.connected_agent import can_request
from agent.world_model import mlp
from experiments.adaptive_comms.common import NUM_REQUEST_CHOICES
from settings import (
    DQN_BATCH_SIZE,
    DQN_BUFFER_SIZE,
    DQN_EPSILON_DECAY_FRACTION,
    DQN_EPSILON_END,
    DQN_GAMMA,
    DQN_HIDDEN_SIZE,
    DQN_LEARNING_RATE,
    DQN_TARGET_UPDATE,
)


STATE_DIM = 15 * 7 + 2


def request_state(obs, info):
    """Masked kinematics plus normalized visible/true car counts on each road."""
    from environment.messages import NEIGHBOR_ROAD, cars_on_road

    counts = [
        min(len(cars_on_road(info["full_obs"], NEIGHBOR_ROAD[name])), 8) / 8.0
        for name in ("A", "B")
    ]
    return np.concatenate(
        [np.asarray(obs, dtype=np.float32).reshape(-1), np.asarray(counts, np.float32)]
    )


class AdaptiveQNetwork(nn.Module):
    def __init__(self, hidden_size=DQN_HIDDEN_SIZE):
        super().__init__()
        self.net = mlp(STATE_DIM, NUM_REQUEST_CHOICES, hidden_size)

    def forward(self, state):
        return self.net(state.reshape(state.shape[0], -1))

    @torch.no_grad()
    def best_action(self, state):
        x = torch.as_tensor(state, dtype=torch.float32).reshape(1, -1)
        return int(self.forward(x).argmax(dim=1).item())


def train_request_dqn(env, step_fn, cost_fn, seed, episodes):
    """On-policy simulator training; step_fn drives one action per sim step.

    step_fn(obs, info, request) -> (next_obs,reward,terminated,truncated,next_info)
    """
    rng = np.random.default_rng(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    policy = AdaptiveQNetwork()
    target = copy.deepcopy(policy)
    optimizer = torch.optim.Adam(policy.parameters(), lr=DQN_LEARNING_RATE)
    replay = deque(maxlen=DQN_BUFFER_SIZE)
    updates = 0
    episode_returns = []

    for episode in range(episodes):
        epsilon = max(
            DQN_EPSILON_END,
            1.0 - episode / max(DQN_EPSILON_DECAY_FRACTION * episodes, 1),
        )
        obs, info = env.reset(seed=50_000 + seed * 10_000 + episode)
        pending = None
        total_return = 0.0
        done = False
        while not done:
            decision = can_request(obs)
            state = request_state(obs, info)
            if decision:
                if pending is not None:
                    replay.append((pending[0], pending[1], pending[2], state.copy(), False))
                request = (
                    int(rng.integers(NUM_REQUEST_CHOICES))
                    if rng.random() < epsilon
                    else policy.best_action(state)
                )
                pending = [state.copy(), request, -cost_fn(request)]
                total_return -= cost_fn(request)
            else:
                request = 0

            obs, reward, terminated, truncated, info = step_fn(obs, info, request)
            done = bool(terminated or truncated)
            total_return += float(reward)
            if pending is not None:
                pending[2] += float(reward)

            if len(replay) >= DQN_BATCH_SIZE:
                batch = random.sample(replay, DQN_BATCH_SIZE)
                states = torch.as_tensor(np.asarray([x[0] for x in batch]), dtype=torch.float32)
                acts = torch.as_tensor([x[1] for x in batch], dtype=torch.long)
                rewards = torch.as_tensor([x[2] for x in batch], dtype=torch.float32)
                next_states = torch.as_tensor(np.asarray([x[3] for x in batch]), dtype=torch.float32)
                dones = torch.as_tensor([x[4] for x in batch], dtype=torch.float32)
                q = policy(states).gather(1, acts[:, None]).squeeze(1)
                with torch.no_grad():
                    next_actions = policy(next_states).argmax(dim=1)
                    next_q = target(next_states).gather(1, next_actions[:, None]).squeeze(1)
                    y = rewards + DQN_GAMMA * next_q * (1.0 - dones)
                loss = nn.functional.smooth_l1_loss(q, y)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                updates += 1
                if updates % DQN_TARGET_UPDATE == 0:
                    target.load_state_dict(policy.state_dict())

        if pending is not None:
            replay.append(
                (pending[0], pending[1], pending[2], np.zeros(STATE_DIM, np.float32), True)
            )
        episode_returns.append(total_return)

    return policy, episode_returns
