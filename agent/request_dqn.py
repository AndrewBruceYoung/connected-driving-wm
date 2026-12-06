"""
request_dqn.py
The request policy: a DQN that decides, at each step while the ego is approaching
the intersection, whether to ask neighbor A, neighbor B, or no one.

    state:   the ego's own (blocked) observation, 15 x 7 flattened
    actions: 0 = no request, 1 = ask A, 2 = ask B
    reward:  the driving reward the driver earns, minus the cost c for each request
             (the driver is the MPC planner, or the rule-based driver for rule_* levels)

Requests only happen while the ego is approaching, so a DQN "step" goes from one
decision to the next. Rewards earned after the last decision (once the ego is in
the intersection) are added to the last decision's reward, and that transition ends
the episode.

DQN details (from the deep RL lecture): replay buffer, target network, Double DQN
targets, epsilon-greedy exploration, Huber loss.
"""
import copy
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from agent.connected_agent import NO_REQUEST, can_request, drive, num_answers
from agent.world_model import OBS_SIZE, mlp
from settings import (DQN_BATCH_SIZE, DQN_BUFFER_SIZE, DQN_EPSILON_DECAY_FRACTION, DQN_EPSILON_END,
                      DQN_GAMMA, DQN_HIDDEN_SIZE, DQN_LEARNING_RATE, DQN_TARGET_UPDATE,
                      DQN_TRAIN_SEED_START)

NUM_REQUESTS = 3  # none, ask A, ask B


class QNetwork(nn.Module):
    def __init__(self, hidden_size=DQN_HIDDEN_SIZE):
        super().__init__()
        self.net = mlp(OBS_SIZE, NUM_REQUESTS, hidden_size)

    def forward(self, obs):
        return self.net(obs.reshape(obs.shape[0], -1))

    @torch.no_grad()
    def best_action(self, obs):
        q_values = self.forward(torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1))
        return int(torch.argmax(q_values))


def train_request_dqn(env, planner, level, cost, seed, num_episodes):
    """Train one request policy for one communication level and one request cost.
    Returns the trained network and a list with the return of each training episode."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    random.seed(seed)

    q_net = QNetwork()
    target_net = copy.deepcopy(q_net)
    optimizer = torch.optim.Adam(q_net.parameters(), lr=DQN_LEARNING_RATE)
    buffer = deque(maxlen=DQN_BUFFER_SIZE)
    updates = 0
    episode_returns = []

    for episode in range(num_episodes):
        # explore a lot at first, then less and less
        epsilon = max(DQN_EPSILON_END, 1.0 - episode / (DQN_EPSILON_DECAY_FRACTION * num_episodes))
        obs, info = env.reset(seed=DQN_TRAIN_SEED_START + 10_000 * seed + episode)
        pending = None  # [state, request, reward so far] waiting for the next decision
        episode_return = 0.0
        done = False

        while not done:
            request = NO_REQUEST
            if can_request(obs):
                state = obs.reshape(-1).astype(np.float32)
                if pending is not None:  # previous decision is complete: store it
                    buffer.append((pending[0], pending[1], pending[2], state, False))
                if rng.random() < epsilon:
                    request = int(rng.integers(0, NUM_REQUESTS))
                else:
                    request = q_net.best_action(obs)
                pending = [state, request, -cost * num_answers(request)]

            action = drive(planner, level, obs, info["full_obs"], request)
            obs, reward, terminated, truncated, info = env.step(action)
            if pending is not None:
                pending[2] += reward
            episode_return += reward - cost * num_answers(request)
            done = terminated or truncated

            if len(buffer) >= DQN_BATCH_SIZE:
                train_step(q_net, target_net, optimizer, random.sample(buffer, DQN_BATCH_SIZE))
                updates += 1
                if updates % DQN_TARGET_UPDATE == 0:
                    target_net.load_state_dict(q_net.state_dict())

        if pending is not None:  # last decision of the episode
            buffer.append((pending[0], pending[1], pending[2], np.zeros(OBS_SIZE, dtype=np.float32), True))
        episode_returns.append(episode_return)

    return q_net, episode_returns


def train_step(q_net, target_net, optimizer, batch):
    states = torch.tensor(np.array([b[0] for b in batch]))
    requests = torch.tensor([b[1] for b in batch])
    rewards = torch.tensor([b[2] for b in batch], dtype=torch.float32)
    next_states = torch.tensor(np.array([b[3] for b in batch]))
    dones = torch.tensor([b[4] for b in batch], dtype=torch.float32)

    q_taken = q_net(states).gather(1, requests.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        # Double DQN: the online network picks the next request, the target network scores it
        next_best = torch.argmax(q_net(next_states), dim=1, keepdim=True)
        next_value = target_net(next_states).gather(1, next_best).squeeze(1)
        target = rewards + DQN_GAMMA * next_value * (1 - dones)

    loss = nn.functional.smooth_l1_loss(q_taken, target)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
