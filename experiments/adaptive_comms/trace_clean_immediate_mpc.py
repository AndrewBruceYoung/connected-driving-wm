"""Re-run clean immediate-model MPC and record each request's level/bits."""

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
from experiments.adaptive_comms.evaluate_clean_model_vs_fixed_mpc import load_shared
from experiments.adaptive_comms.evaluate_clean_model_vs_fixed_mpc import SharedModelMPC
from settings import EVAL_SEED_START, MPC_RISK_AVERSION, NUM_EVAL_EPISODES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=NUM_EVAL_EPISODES)
    parser.add_argument("--seed-start", type=int, default=EVAL_SEED_START)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--risk-aversion", type=float, default=MPC_RISK_AVERSION)
    parser.add_argument("--cost-per-32-bits", type=float, default=0.1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--checkpoint", type=Path,
        default=Path("models/adaptive_world_model_clean_dqn_first_step_immediate_crash.pt"),
    )
    parser.add_argument(
        "--episode-output", type=Path,
        default=Path("data/clean_immediate_model_mpc_traced_episodes.csv"),
    )
    parser.add_argument(
        "--step-output", type=Path,
        default=Path("data/clean_immediate_model_mpc_request_trace.csv"),
    )
    args = parser.parse_args()
    checkpoint = args.checkpoint if args.checkpoint.is_absolute() else ROOT / args.checkpoint
    device = torch.device(args.device)
    model = load_shared(checkpoint, device)
    planner = SharedModelMPC(
        model=model,
        kind="shared",
        horizon=args.horizon,
        risk_aversion=args.risk_aversion,
        cost_per_32_bits=args.cost_per_32_bits,
        crash_weight=1.0,
    )

    env = make_env()
    episode_rows, step_rows = [], []
    try:
        for i in range(args.episodes):
            seed = args.seed_start + i
            obs, info = env.reset(seed=seed)
            raw_return = adjusted_return = 0.0
            total_requests = total_bits = steps = 0
            done = False
            while not done:
                allowed = bool(can_request(obs))
                action, request, level, predicted_value = planner.choose(
                    obs, info["full_obs"], allowed
                )
                bits = MESSAGE_BITS[level] if allowed and request else 0
                cost = args.cost_per_32_bits * bits / 32.0
                obs_next, reward, terminated, truncated, info_next = env.step(action)
                raw_return += float(reward)
                adjusted_return += float(reward) - cost
                total_requests += int(bool(allowed and request))
                total_bits += bits
                step_rows.append(
                    {
                        "seed": seed,
                        "step": steps,
                        "action": action,
                        "request": request if allowed else 0,
                        "level": level if allowed and request else "none",
                        "bits": bits,
                        "bit_cost": cost,
                        "predicted_value": predicted_value,
                        "reward": float(reward),
                        "crashed": bool(info_next.get("crashed", False)),
                        "arrived": bool(env.unwrapped.has_arrived(env.unwrapped.vehicle)),
                        "request_allowed": allowed,
                    }
                )
                obs, info = obs_next, info_next
                steps += 1
                done = bool(terminated or truncated)
            crashed = bool(info.get("crashed", False))
            arrived = bool(env.unwrapped.has_arrived(env.unwrapped.vehicle))
            episode_rows.append(
                {
                    "seed": seed,
                    "return": raw_return,
                    "return_minus_comm_cost": adjusted_return,
                    "crashed": crashed,
                    "arrived": arrived,
                    "timeout": not crashed and not arrived,
                    "steps": steps,
                    "travel_time": float(steps) if arrived else np.nan,
                    "requests": total_requests,
                    "bits": total_bits,
                }
            )
            if (i + 1) % 25 == 0:
                print(f"Completed {i+1}/{args.episodes} episodes")
    finally:
        env.close()

    episodes = pd.DataFrame(episode_rows)
    steps = pd.DataFrame(step_rows)
    ep_out = args.episode_output if args.episode_output.is_absolute() else ROOT / args.episode_output
    st_out = args.step_output if args.step_output.is_absolute() else ROOT / args.step_output
    ep_out.parent.mkdir(parents=True, exist_ok=True)
    st_out.parent.mkdir(parents=True, exist_ok=True)
    episodes.to_csv(ep_out, index=False)
    steps.to_csv(st_out, index=False)
    print("\nEpisode summary:")
    print(episodes.mean(numeric_only=True).to_string(float_format=lambda x: f"{x:.3f}"))
    print("\nRequests by level:")
    print(steps.groupby("level").agg(requests=("bits", "count"), bits=("bits", "sum")).to_string())
    print(f"\nSaved {ep_out} and {st_out}")


if __name__ == "__main__":
    main()
