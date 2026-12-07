"""Online Double-DQN choosing both a driving action and a communication request."""

from __future__ import annotations

import copy
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from agent.connected_agent import can_request
from agent.world_model import OBS_SIZE, mlp
from environment.messages import MESSAGE_BITS
from experiments.adaptive_comms.common import (
    REQUESTABLE_LEVELS,
    decode_request,
    encode_request,
)
from settings import (
    DQN_BATCH_SIZE,
    DQN_BUFFER_SIZE,
    DQN_EPSILON_DECAY_FRACTION,
    DQN_EPSILON_END,
    DQN_GAMMA,
    DQN_HIDDEN_SIZE,
    DQN_LEARNING_RATE,
    DQN_TARGET_UPDATE,
    DQN_TRAIN_SEED_START,
)


NUM_DRIVING_ACTIONS = 3
NUM_COMMUNICATION_CHOICES = 1 + 2 * len(REQUESTABLE_LEVELS)
NUM_JOINT_ACTIONS = NUM_DRIVING_ACTIONS * NUM_COMMUNICATION_CHOICES


def encode_joint_action(driving_action: int, request: int) -> int:
    if not 0 <= driving_action < NUM_DRIVING_ACTIONS:
        raise ValueError(f"Invalid driving action: {driving_action}")
    if not 0 <= request < NUM_COMMUNICATION_CHOICES:
        raise ValueError(f"Invalid request action: {request}")
    return driving_action * NUM_COMMUNICATION_CHOICES + request


def decode_joint_action(joint_action: int) -> tuple[int, int]:
    if not 0 <= joint_action < NUM_JOINT_ACTIONS:
        raise ValueError(f"Invalid joint action: {joint_action}")
    return divmod(int(joint_action), NUM_COMMUNICATION_CHOICES)


class JointQNetwork(nn.Module):
    def __init__(self, hidden_size=DQN_HIDDEN_SIZE):
        super().__init__()
        self.net = mlp(OBS_SIZE, NUM_JOINT_ACTIONS, hidden_size)

    def forward(self, obs):
        return self.net(obs.reshape(obs.shape[0], -1))

    @torch.no_grad()
    def best_joint_action(self, obs, allow_request=True):
        x = torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1)
        q_values = self.forward(x).reshape(
            1, NUM_DRIVING_ACTIONS, NUM_COMMUNICATION_CHOICES
        )
        if not allow_request:
            q_values[:, :, 1:] = -torch.inf
        return int(q_values.reshape(1, -1).argmax(dim=1).item())


def request_cost(request: int, cost_per_request: float) -> float:
    level, _ = decode_request(request)
    if level is None:
        return 0.0
    return float(cost_per_request)


def train_joint_dqn(
    env,
    episodes: int,
    seed: int,
    cost_per_request: float,
    device: str | torch.device = "cpu",
):
    """Train from simulator interaction; communication is disabled after eligibility ends."""
    device = torch.device(device)
    torch.manual_seed(seed)
    random.seed(seed)
    rng = np.random.default_rng(seed)

    online = JointQNetwork().to(device)
    target = copy.deepcopy(online).to(device)
    optimizer = torch.optim.Adam(online.parameters(), lr=DQN_LEARNING_RATE)
    replay = deque(maxlen=DQN_BUFFER_SIZE)
    updates = 0
    episode_returns = []

    for episode in range(episodes):
        epsilon = max(
            DQN_EPSILON_END,
            1.0 - episode / max(DQN_EPSILON_DECAY_FRACTION * episodes, 1),
        )
        obs, _ = env.reset(seed=DQN_TRAIN_SEED_START + 10_000 * seed + episode)
        done = False
        total_return = 0.0

        while not done:
            allow_request = can_request(obs)
            if rng.random() < epsilon:
                driving_action = int(rng.integers(NUM_DRIVING_ACTIONS))
                request = (
                    int(rng.integers(NUM_COMMUNICATION_CHOICES))
                    if allow_request
                    else 0
                )
                joint_action = encode_joint_action(driving_action, request)
            else:
                joint_action = online.best_joint_action(obs, allow_request)
                driving_action, request = decode_joint_action(joint_action)

            next_obs, reward, terminated, truncated, info = env.step(driving_action)
            done = bool(terminated or truncated)
            reward = float(reward) - request_cost(request, cost_per_request)
            total_return += reward
            replay.append(
                (
                    np.asarray(obs, dtype=np.float32).reshape(-1).copy(),
                    joint_action,
                    reward,
                    np.asarray(next_obs, dtype=np.float32).reshape(-1).copy(),
                    float(done),
                    float(can_request(next_obs)),
                )
            )
            obs = next_obs

            if len(replay) >= DQN_BATCH_SIZE:
                batch = random.sample(replay, DQN_BATCH_SIZE)
                states = torch.as_tensor(
                    np.asarray([row[0] for row in batch]), device=device
                )
                actions = torch.as_tensor(
                    [row[1] for row in batch], dtype=torch.long, device=device
                )
                rewards = torch.as_tensor(
                    [row[2] for row in batch], dtype=torch.float32, device=device
                )
                next_states = torch.as_tensor(
                    np.asarray([row[3] for row in batch]), device=device
                )
                dones = torch.as_tensor(
                    [row[4] for row in batch], dtype=torch.float32, device=device
                )
                next_request_allowed = torch.as_tensor(
                    [row[5] for row in batch], dtype=torch.bool, device=device
                )
                q_taken = online(states).gather(1, actions[:, None]).squeeze(1)

                with torch.no_grad():
                    next_online = online(next_states).reshape(
                        -1, NUM_DRIVING_ACTIONS, NUM_COMMUNICATION_CHOICES
                    )
                    next_online[~next_request_allowed, :, 1:] = -torch.inf
                    next_actions = next_online.reshape(
                        -1, NUM_JOINT_ACTIONS
                    ).argmax(dim=1)
                    next_target = target(next_states).gather(
                        1, next_actions[:, None]
                    ).squeeze(1)
                    targets = rewards + DQN_GAMMA * next_target * (1.0 - dones)

                loss = nn.functional.smooth_l1_loss(q_taken, targets)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                updates += 1
                if updates % DQN_TARGET_UPDATE == 0:
                    target.load_state_dict(online.state_dict())

        episode_returns.append(total_return)

    return online, episode_returns
