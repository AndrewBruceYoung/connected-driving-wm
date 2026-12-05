"""
mpc.py
Driving planner: model predictive control with the learned world model.

At every decision step:
    1. encode the current observation into a latent state
    2. imagine every possible action sequence of length MPC_HORIZON
       (3 actions, 5 steps -> 3^5 = 243 sequences) with the world model
    3. score each sequence by its predicted reward, counting the crash penalty
       weighted by the predicted chance of crashing (made more pessimistic by
       risk_aversion; see below)
    4. take the first action of the best sequence, then repeat next step

This is random-shooting MPC where we simply try every sequence instead of a random
sample, since there are only 243 of them.
"""
import itertools
import math

import torch

from environment.blocked_view import COLLISION_PENALTY
from settings import WM_CRASH_WEIGHT


class MPCPlanner:
    def __init__(self, world_model, horizon=5, risk_aversion=1.0):
        """risk_aversion: multiplies the predicted odds of crashing. A planner that picks the best
        of many imagined plans tends to pick the ones where the model is too optimistic, so a bit
        of pessimism (risk_aversion > 1) is a common fix. Tuned on separate seeds, never the
        evaluation seeds (see scripts/tune_planner.py)."""
        self.model = world_model
        self.model.eval()
        self.horizon = horizon
        self.risk_aversion = risk_aversion
        # every possible action sequence, shape (243, horizon)
        self.sequences = torch.tensor(list(itertools.product([0, 1, 2], repeat=horizon)))

    @torch.no_grad()
    def score_sequences(self, obs, message):
        """Predicted return of every action sequence, given the observation and the message."""
        n = len(self.sequences)
        obs_t = torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1)
        z = self.model.encode(obs_t).repeat(n, 1)
        m = torch.as_tensor(message, dtype=torch.float32).reshape(1, -1).repeat(n, 1)
        no_message = torch.zeros_like(m)

        total = torch.zeros(n)
        survive = torch.ones(n)  # chance we haven't crashed yet
        for k in range(self.horizon):
            z, reward, crash_logit = self.model.step(z, self.sequences[:, k], m if k == 0 else no_message)
            # The crash head was trained with crashes counted WM_CRASH_WEIGHT times, which makes its
            # raw odds too high by that factor, so we divide it back out (subtract log(weight)).
            # Then we multiply the odds by risk_aversion (add log(risk_aversion)).
            crash_prob = torch.sigmoid(crash_logit - math.log(WM_CRASH_WEIGHT) + math.log(self.risk_aversion))
            # this step's expected reward, only counted if we're still alive
            total += survive * (reward + crash_prob * COLLISION_PENALTY)
            survive = survive * (1 - crash_prob)
        return total

    def plan(self, obs, message):
        """Returns (best first action, predicted return of the best sequence)."""
        scores = self.score_sequences(obs, message)
        best = torch.argmax(scores)
        return int(self.sequences[best, 0]), float(scores[best])
