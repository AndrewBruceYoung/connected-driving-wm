"""MPC planners for adaptive-communication world-model experiments."""

from __future__ import annotations

import itertools

import numpy as np
import torch

from environment.blocked_view import COLLISION_PENALTY
from environment.messages import MESSAGE_BITS
from experiments.adaptive_comms.common import (
    COMM_LEVELS,
    REQUESTABLE_LEVELS,
    build_training_message,
    decode_request,
    encode_request,
)
from settings import MPC_RISK_AVERSION, WM_CRASH_WEIGHT


def _crash_probability(logit):
    return torch.sigmoid(
        logit - np.log(WM_CRASH_WEIGHT) + np.log(MPC_RISK_AVERSION)
    )


def _message(obs, full_obs, request):
    payload, level, _ = build_training_message(
        {"obs": obs[None, ...], "full_obs": full_obs[None, ...]}, 0, request
    )
    return (
        torch.as_tensor(payload[None, :], dtype=torch.float32),
        torch.tensor([COMM_LEVELS.index(level)], dtype=torch.long),
        torch.tensor([float(request != 0)], dtype=torch.float32),
        level,
    )


class FirstStepAdaptiveMPC:
    """Choose one request by adaptive value, then drive with that level's MPC."""

    def __init__(self, adaptive_model, fixed_level_planners, cost_per_32_bits=0.1):
        self.adaptive_model = adaptive_model.eval()
        self.fixed_planners = fixed_level_planners
        self.cost = float(cost_per_32_bits)

    @torch.no_grad()
    def choose(self, obs, full_obs, allow_request=True):
        device = next(self.adaptive_model.parameters()).device
        z = self.adaptive_model.encode(
            torch.as_tensor(np.asarray(obs, np.float32).reshape(1, -1), device=device)
        )
        requests = ([0] + [
            encode_request(level, neighbor)
            for level in REQUESTABLE_LEVELS
            for neighbor in ("A", "B")
        ]) if allow_request else [0]
        best_score, best_request, best_level = -float("inf"), 0, "none"
        # Compare request options using the same representative action (IDLE);
        # then let the selected fixed-level MPC optimize the driving sequence.
        for request in requests:
            payload, level_id, request_flag, level = _message(obs, full_obs, request)
            payload, level_id, request_flag = (
                payload.to(device), level_id.to(device), request_flag.to(device)
            )
            _, reward, crash_logit = self.adaptive_model.step(
                z,
                torch.tensor([1], dtype=torch.long, device=device),
                level_id,
                payload,
                request_flag,
            )
            crash_prob = float(_crash_probability(crash_logit).item())
            nbits = 0 if request == 0 else MESSAGE_BITS[level]
            score = (
                float(reward.item())
                + crash_prob * COLLISION_PENALTY
                - self.cost * nbits / 32.0
            )
            if score > best_score:
                best_score, best_request, best_level = score, request, level

        neighbor = decode_request(best_request)[1]
        from environment.messages import model_inputs

        model_obs, message = model_inputs(
            best_level,
            obs,
            full_obs,
            ask_a=(neighbor == "A"),
            ask_b=(neighbor == "B"),
        )
        action, predicted_return = self.fixed_planners[best_level].plan(
            model_obs, message
        )
        return int(action), best_request, best_level, float(predicted_return)


class RolloutAdaptiveMPC:
    """Search driving sequences plus sparse future request choices.

    To keep computation manageable, candidate schedules are: no requests, or
    exactly one request at one imagined step. Horizon is deliberately limited
    to 1--3 for this exhaustive prototype.
    """

    def __init__(
        self,
        model,
        horizon=2,
        cost_per_32_bits=0.1,
        allow_future_requests=True,
    ):
        if not 1 <= horizon <= 3:
            raise ValueError("Adaptive exhaustive MPC supports horizon 1 through 3.")
        self.model = model.eval()
        self.horizon = int(horizon)
        self.cost = float(cost_per_32_bits)
        self.allow_future_requests = bool(allow_future_requests)
        self.actions = list(itertools.product(range(3), repeat=self.horizon))
        requests = [0] + [
            encode_request(level, neighbor)
            for level in REQUESTABLE_LEVELS
            for neighbor in ("A", "B")
        ]
        self.schedules = [(0,) * self.horizon]
        depths = (
            range(self.horizon)
            if self.allow_future_requests
            else range(min(1, self.horizon))
        )
        for depth in depths:
            for request in requests[1:]:
                schedule = [0] * self.horizon
                schedule[depth] = request
                self.schedules.append(tuple(schedule))

    @torch.no_grad()
    def choose(self, obs, full_obs, allow_requests=True):
        device = next(self.model.parameters()).device
        z0 = self.model.encode(
            torch.as_tensor(np.asarray(obs, np.float32).reshape(1, -1), device=device)
        )
        schedules = self.schedules if allow_requests else [(0,) * self.horizon]
        best = (-float("inf"), 1, (0,) * self.horizon, "none")

        for action_seq in self.actions:
            for request_seq in schedules:
                z = z0.clone()
                survival = 1.0
                total = 0.0
                first_level = "none"
                for t, (action, request) in enumerate(zip(action_seq, request_seq)):
                    payload, level_ids, request_flags, level = _message(
                        obs, full_obs, request
                    )
                    if t == 0:
                        first_level = level
                    z, reward, crash_logit = self.model.step(
                        z,
                        torch.tensor([action], dtype=torch.long, device=device),
                        level_ids.to(device),
                        payload.to(device),
                        request_flags.to(device),
                    )
                    crash_prob = float(_crash_probability(crash_logit).item())
                    bits = 0 if request == 0 else MESSAGE_BITS[level]
                    total += survival * (
                        float(reward.item())
                        + crash_prob * COLLISION_PENALTY
                        - self.cost * bits / 32.0
                    )
                    survival *= 1.0 - crash_prob
                if total > best[0]:
                    best = (total, int(action_seq[0]), request_seq, first_level)
        return best[1], int(best[2][0]), best[3], float(best[0])
