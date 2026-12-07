"""Shared clean-model first-step MPC helpers.

This module provides the common adaptive-model MPC used by the standalone
clean-model evaluator and request-trace runner. It intentionally contains no
fixed-model loading or fixed-level comparisons.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.connected_agent import can_request
from environment.blocked_view import COLLISION_PENALTY
from environment.messages import MESSAGE_BITS
from experiments.adaptive_comms.common import (
    COMM_LEVELS,
    REQUESTABLE_LEVELS,
    SharedAdaptiveWorldModel,
    make_request_message,
)
from settings import MPC_RISK_AVERSION, NUM_EVAL_EPISODES, EVAL_SEED_START


class SharedModelMPC:
    """Exhaustive action MPC with one current request, then no future messages."""

    def __init__(
        self,
        model,
        kind="shared",
        horizon=3,
        risk_aversion=MPC_RISK_AVERSION,
        cost_per_32_bits=0.1,
        level="none",
        crash_weight=1.0,
    ):
        if kind != "shared":
            raise ValueError("This clean-model helper supports shared models only.")
        if not 1 <= horizon <= 5:
            raise ValueError("MPC horizon must be from 1 to 5.")
        if risk_aversion <= 0 or crash_weight <= 0:
            raise ValueError("risk_aversion and crash_weight must be positive.")
        self.model = model.eval()
        self.kind = kind
        self.horizon = int(horizon)
        self.risk_aversion = float(risk_aversion)
        self.cost_per_32_bits = float(cost_per_32_bits)
        self.level = level
        self.crash_weight = float(crash_weight)
        self.actions = list(itertools.product(range(3), repeat=self.horizon))
        self.request_options = [0] + [
            1 + 2 * level_index + neighbor_index
            for level_index in range(len(REQUESTABLE_LEVELS))
            for neighbor_index in range(2)
        ]

    @torch.no_grad()
    def choose(self, obs, full_obs, allow_request=True, forced_request=None):
        device = next(self.model.parameters()).device
        model_obs = torch.as_tensor(
            np.asarray(obs, dtype=np.float32).reshape(1, -1), device=device
        )
        z0 = self.model.encode(model_obs)

        if forced_request is not None:
            requests = [int(forced_request)]
        else:
            requests = self.request_options if allow_request else [0]
        best_score = -float("inf")
        best_decision = (1, 0, "none", best_score)

        for request in requests:
            message_np, level, _ = make_request_message(obs, full_obs, request)
            message = torch.as_tensor(
                message_np.reshape(1, -1), dtype=torch.float32, device=device
            )
            level_id = torch.tensor(
                [COMM_LEVELS.index(level)], dtype=torch.long, device=device
            )
            request_flag = torch.tensor(
                [float(request != 0)], dtype=torch.float32, device=device
            )

            for sequence in self.actions:
                z = z0.clone()
                survival = 1.0
                score = 0.0
                for depth, action in enumerate(sequence):
                    if depth == 0:
                        step_message, step_level, step_request = (
                            message,
                            level_id,
                            request_flag,
                        )
                    else:
                        step_message = torch.zeros_like(message)
                        step_level = torch.zeros_like(level_id)
                        step_request = torch.zeros_like(request_flag)
                    z, reward, crash_logit = self.model.step(
                        z,
                        torch.tensor([action], dtype=torch.long, device=device),
                        step_level,
                        step_message,
                        step_request,
                    )
                    crash_probability = float(
                        torch.sigmoid(
                            crash_logit
                            - math.log(self.crash_weight)
                            + math.log(self.risk_aversion)
                        ).item()
                    )
                    score += survival * (
                        float(reward.item())
                        + crash_probability * COLLISION_PENALTY
                    )
                    survival *= 1.0 - crash_probability

                if request:
                    score -= (
                        self.cost_per_32_bits * MESSAGE_BITS[level] / 32.0
                    )
                if score > best_score:
                    best_score = score
                    best_decision = (
                        int(sequence[0]),
                        int(request),
                        level,
                        float(score),
                    )
        return best_decision

    @torch.no_grad()
    def choose_action(self, obs, full_obs, request):
        action, _, level, value = self.choose(
            obs, full_obs, allow_request=False, forced_request=request
        )
        return action, level


def load_shared(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = SharedAdaptiveWorldModel(
        latent_dim=checkpoint["latent_dim"],
        hidden_dim=checkpoint["hidden_dim"],
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def run_episode(env, planner, label, seed):
    obs, info = env.reset(seed=seed)
    raw_return = cost_return = 0.0
    requests = bits = steps = 0
    done = False
    while not done:
        allowed = bool(can_request(obs))
        action, request, level, _ = planner.choose(
            obs, info["full_obs"], allow_request=allowed
        )
        obs, reward, terminated, truncated, info = env.step(action)
        raw_return += float(reward)
        if allowed and request:
            requests += 1
            bits += MESSAGE_BITS[level]
            cost_return += float(reward) - (
                planner.cost_per_32_bits * MESSAGE_BITS[level] / 32.0
            )
        else:
            cost_return += float(reward)
        steps += 1
        done = bool(terminated or truncated)

    crashed = bool(info.get("crashed", False))
    arrived = bool(env.unwrapped.has_arrived(env.unwrapped.vehicle))
    return {
        "seed": seed,
        "variant": label,
        "return": raw_return,
        "return_minus_comm_cost": cost_return,
        "crashed": crashed,
        "arrived": arrived,
        "timeout": not crashed and not arrived,
        "steps": steps,
        "travel_time": float(steps) if arrived else np.nan,
        "requests": requests,
        "bits": bits,
    }


def summarize(results):
    metrics = [
        "return",
        "return_minus_comm_cost",
        "crashed",
        "arrived",
        "timeout",
        "travel_time",
        "requests",
        "bits",
    ]
    print(
        results.groupby("variant")[metrics].mean().to_string(
            float_format=lambda value: f"{value:.3f}"
        )
    )
    paired = results.pivot(index="seed", columns="variant", values="return").dropna()
    if "throughout" in paired and "first_step" in paired and len(paired) > 1:
        delta = paired["throughout"] - paired["first_step"]
        half = 1.96 * delta.std(ddof=1) / np.sqrt(len(delta))
        print(
            f"\nPaired return delta (throughout-first_step): "
            f"{delta.mean():.3f} ± {half:.3f} (95% normal CI), n={len(delta)}"
        )


__all__ = ["SharedModelMPC", "load_shared", "run_episode", "summarize"]
