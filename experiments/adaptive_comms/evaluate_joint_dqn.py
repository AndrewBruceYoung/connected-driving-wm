"""Evaluate a trained joint driving/communication DQN on fixed seeds."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.connected_agent import can_request
from environment.blocked_view import make_env
from environment.messages import MESSAGE_BITS
from experiments.adaptive_comms.common import decode_request
from experiments.adaptive_comms.joint_dqn import (
    JointQNetwork,
    decode_joint_action,
    request_cost,
)
from settings import EVAL_SEED_START, NUM_EVAL_EPISODES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/adaptive_joint_dqn.pt"),
    )
    parser.add_argument("--episodes", type=int, default=NUM_EVAL_EPISODES)
    parser.add_argument("--seed-start", type=int, default=EVAL_SEED_START)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/adaptive_joint_dqn_evaluation.csv"),
    )
    args = parser.parse_args()

    checkpoint_path = args.checkpoint
    if not checkpoint_path.is_absolute():
        checkpoint_path = ROOT / checkpoint_path
    device = torch.device(args.device)
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    policy = JointQNetwork().to(device)
    policy.load_state_dict(checkpoint["state_dict"])
    policy.eval()
    cost = float(checkpoint["cost_per_request"])

    env = make_env()
    rows = []
    try:
        for offset in range(args.episodes):
            seed = args.seed_start + offset
            obs, info = env.reset(seed=seed)
            raw_return = cost_adjusted_return = 0.0
            requests = bits = steps = 0
            request_levels = []
            done = False

            while not done:
                allowed = can_request(obs)
                joint_action = policy.best_joint_action(obs, allow_request=allowed)
                driving_action, request = decode_joint_action(joint_action)
                level, neighbor = decode_request(request)
                obs, reward, terminated, truncated, info = env.step(driving_action)
                raw_return += float(reward)
                cost_adjusted_return += float(reward) - request_cost(request, cost)
                if allowed and request:
                    requests += 1
                    bits += MESSAGE_BITS[level]
                request_levels.append(level or "none")
                steps += 1
                done = bool(terminated or truncated)

            crashed = bool(info["crashed"])
            arrived = bool(env.unwrapped.has_arrived(env.unwrapped.vehicle))
            rows.append(
                {
                    "seed": seed,
                    "return": raw_return,
                    "return_minus_comm_cost": cost_adjusted_return,
                    "crashed": crashed,
                    "arrived": arrived,
                    "timeout": not crashed and not arrived,
                    "steps": steps,
                    "travel_time": float(steps) if arrived else np.nan,
                    "requests": requests,
                    "bits": bits,
                    "request_levels": ";".join(request_levels),
                }
            )
    finally:
        env.close()

    result = pd.DataFrame(rows)
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(
        result[
            [
                "return",
                "return_minus_comm_cost",
                "crashed",
                "arrived",
                "timeout",
                "travel_time",
                "requests",
                "bits",
            ]
        ]
        .mean()
        .to_string(float_format=lambda value: f"{value:.3f}")
    )
    print(f"\nSaved per-episode evaluation to {output}")


if __name__ == "__main__":
    main()
