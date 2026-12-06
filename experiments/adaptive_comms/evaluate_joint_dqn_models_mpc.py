"""Paired-seed MPC task evaluation for DQN-trained adaptive world models.

Both checkpoints use the same first-step request MPC: it jointly searches a
driving-action sequence and one current request, executes the first decision,
then replans next simulator step. This evaluates model-plus-planner outcomes,
not isolated predictive accuracy.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.connected_agent import can_request
from environment.blocked_view import COLLISION_PENALTY, make_env
from environment.messages import MESSAGE_BITS
from experiments.adaptive_comms.common import (
    COMM_LEVELS,
    REQUESTABLE_LEVELS,
    SharedAdaptiveWorldModel,
    decode_request,
    make_request_message,
)
from settings import (
    EVAL_SEED_START,
    MPC_RISK_AVERSION,
    NUM_EVAL_EPISODES,
    WM_CRASH_WEIGHT,
)


class FirstStepModelMPC:
    """Exhaustive short-horizon MPC with one request decision at rollout start."""

    def __init__(
        self,
        model,
        horizon=3,
        cost_per_32_bits=0.1,
        risk_aversion=MPC_RISK_AVERSION,
    ):
        if not 1 <= horizon <= 5:
            raise ValueError("MPC horizon must be from 1 to 5.")
        self.model = model.eval()
        self.horizon = int(horizon)
        self.cost_per_32_bits = float(cost_per_32_bits)
        if risk_aversion <= 0:
            raise ValueError("risk_aversion must be positive.")
        self.risk_aversion = float(risk_aversion)
        self.actions = list(itertools.product(range(3), repeat=self.horizon))
        self.requests = [0] + [
            1 + 2 * level_index + neighbor_index
            for level_index, _ in enumerate(REQUESTABLE_LEVELS)
            for neighbor_index in range(2)
        ]
        self.level_names = COMM_LEVELS

    @torch.no_grad()
    def choose(self, obs, full_obs, allow_request):
        device = next(self.model.parameters()).device
        model_obs = torch.as_tensor(
            np.asarray(obs, dtype=np.float32).reshape(1, -1), device=device
        )
        z0 = self.model.encode(model_obs)
        candidates = self.requests if allow_request else [0]
        best_score = -float("inf")
        best = (1, 0, "none", best_score)

        for request in candidates:
            payload_np, level, _ = make_request_message(obs, full_obs, request)
            payload = torch.as_tensor(
                payload_np.reshape(1, -1), dtype=torch.float32, device=device
            )
            level_ids = torch.tensor(
                [COMM_LEVELS.index(level)], dtype=torch.long, device=device
            )
            request_flags = torch.tensor(
                [float(request != 0)], dtype=torch.float32, device=device
            )
            for actions in self.actions:
                z = z0.clone()
                survival = 1.0
                score = 0.0
                for t, action in enumerate(actions):
                    if t == 0:
                        step_payload = payload
                        step_level_ids = level_ids
                        step_request_flags = request_flags
                    else:
                        step_payload = torch.zeros_like(payload)
                        step_level_ids = torch.zeros_like(level_ids)
                        step_request_flags = torch.zeros_like(request_flags)

                    z, reward, crash_logit = self.model.step(
                        z,
                        torch.tensor([action], dtype=torch.long, device=device),
                        step_level_ids,
                        step_payload,
                        step_request_flags,
                    )
                    crash_probability = torch.sigmoid(
                        crash_logit
                        - np.log(WM_CRASH_WEIGHT)
                        + np.log(self.risk_aversion)
                    ).item()
                    score += survival * (
                        float(reward.item())
                        + float(crash_probability) * COLLISION_PENALTY
                    )
                    survival *= 1.0 - float(crash_probability)

                if request:
                    score -= self.cost_per_32_bits * MESSAGE_BITS[level] / 32.0
                if score > best_score:
                    best_score = score
                    best = (int(actions[0]), int(request), level, float(score))
        return best


def load_model(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = SharedAdaptiveWorldModel(
        latent_dim=ckpt["latent_dim"], hidden_dim=ckpt["hidden_dim"]
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def run_episode(env, planner, variant, seed):
    obs, info = env.reset(seed=seed)
    raw_return = cost_adjusted_return = 0.0
    requests = bits = steps = 0
    done = False
    request_trace = []
    while not done:
        allowed = bool(can_request(obs))
        action, request, level, predicted_value = planner.choose(
            obs, info["full_obs"], allowed
        )
        obs, reward, terminated, truncated, info = env.step(action)
        raw_return += float(reward)
        cost_adjusted_return += float(reward) - (
            planner.cost_per_32_bits * MESSAGE_BITS[level] / 32.0
            if allowed and request
            else 0.0
        )
        if allowed and request:
            requests += 1
            bits += MESSAGE_BITS[level]
        request_trace.append(level if allowed and request else "none")
        steps += 1
        done = bool(terminated or truncated)

    crashed = bool(info.get("crashed", False))
    arrived = bool(env.unwrapped.has_arrived(env.unwrapped.vehicle))
    return {
        "seed": seed,
        "variant": variant,
        "return": raw_return,
        "return_minus_comm_cost": cost_adjusted_return,
        "crashed": crashed,
        "arrived": arrived,
        "timeout": not crashed and not arrived,
        "steps": steps,
        "travel_time": float(steps) if arrived else np.nan,
        "requests": requests,
        "bits": bits,
        "request_trace": ";".join(request_trace),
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
            float_format=lambda x: f"{x:.3f}"
        )
    )
    wide = results.pivot(index="seed", columns="variant", values="return").dropna()
    if len(wide) > 1:
        delta = wide["throughout"] - wide["first_step"]
        half = 1.96 * delta.std(ddof=1) / np.sqrt(len(delta))
        print(
            f"\nPaired return difference (throughout - first-step): "
            f"{delta.mean():.3f} ± {half:.3f} (95% normal CI), n={len(delta)}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=NUM_EVAL_EPISODES)
    parser.add_argument("--seed-start", type=int, default=EVAL_SEED_START)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--cost-per-32-bits", type=float, default=0.1)
    parser.add_argument("--risk-aversion", type=float, default=MPC_RISK_AVERSION)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--first-step-model",
        type=Path,
        default=Path("models/adaptive_world_model_joint_dqn_first_step_crash5.pt"),
    )
    parser.add_argument(
        "--throughout-model",
        type=Path,
        default=Path("models/adaptive_world_model_joint_dqn_throughout_crash5.pt"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/adaptive_joint_dqn_models_mpc_evaluation.csv"),
    )
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")

    device = torch.device(args.device)
    first_path = args.first_step_model
    throughout_path = args.throughout_model
    if not first_path.is_absolute():
        first_path = ROOT / first_path
    if not throughout_path.is_absolute():
        throughout_path = ROOT / throughout_path

    first = FirstStepModelMPC(
        load_model(first_path, device),
        horizon=args.horizon,
        cost_per_32_bits=args.cost_per_32_bits,
        risk_aversion=args.risk_aversion,
    )
    throughout = FirstStepModelMPC(
        load_model(throughout_path, device),
        horizon=args.horizon,
        cost_per_32_bits=args.cost_per_32_bits,
        risk_aversion=args.risk_aversion,
    )
    env = make_env()
    rows = []
    try:
        for i in range(args.episodes):
            seed = args.seed_start + i
            rows.append(run_episode(env, first, "first_step", seed))
            rows.append(run_episode(env, throughout, "throughout", seed))
            if (i + 1) % 25 == 0:
                print(f"Completed {i + 1}/{args.episodes} paired seeds")
    finally:
        env.close()

    result = pd.DataFrame(rows)
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    summarize(result)
    print(f"\nSaved paired-seed MPC outcomes to {output}")


if __name__ == "__main__":
    main()
