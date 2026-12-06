"""Compare adaptive request-DQN + fixed-level MPC against rollout adaptive MPC.

Run:
    uv run python -m experiments.adaptive_comms.evaluate_mpc --episodes 200
"""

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
from agent.mpc import MPCPlanner
from agent.world_model import WorldModel
from environment.blocked_view import make_env
from environment.messages import MESSAGE_BITS, model_inputs, model_message_size
from experiments.adaptive_comms.common import (
    COMM_LEVELS,
    SharedAdaptiveWorldModel,
    decode_request,
)
from experiments.adaptive_comms.mpc import RolloutAdaptiveMPC
from experiments.adaptive_comms.request_dqn import (
    AdaptiveQNetwork,
    request_state,
    train_request_dqn,
)
from settings import (
    DQN_TRAIN_EPISODES,
    EVAL_SEED_START,
    MPC_HORIZON,
    MPC_RISK_AVERSION,
    NUM_EVAL_EPISODES,
    WM_HIDDEN_SIZE,
    WM_LATENT_SIZE,
)


def load_fixed_planners(device):
    planners = {}
    for level in COMM_LEVELS:
        model = WorldModel(
            model_message_size(level), WM_LATENT_SIZE, WM_HIDDEN_SIZE
        ).to(device)
        model.load_state_dict(
            torch.load(
                ROOT / f"models/world_model_{level}.pt",
                map_location=device,
                weights_only=True,
            )
        )
        planners[level] = MPCPlanner(model, MPC_HORIZON, MPC_RISK_AVERSION)
    return planners


def load_shared_model(path, device):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = SharedAdaptiveWorldModel(ckpt["latent_dim"], ckpt["hidden_dim"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


class FirstStepDQNDriver:
    def __init__(self, fixed_planners, cost_per_32_bits):
        self.fixed_planners = fixed_planners
        self.cost = float(cost_per_32_bits)
        self.env = None

    @staticmethod
    def request_state(obs, info):
        return request_state(obs, info)

    def cost_for(self, request):
        level, _ = decode_request(request)
        if level is None:
            return 0.0
        return self.cost * MESSAGE_BITS[level] / 32.0

    def step(self, obs, info, request):
        level, neighbor = decode_request(request)
        level = level or "none"
        model_obs, message = model_inputs(
            level,
            obs,
            info["full_obs"],
            ask_a=(neighbor == "A"),
            ask_b=(neighbor == "B"),
        )
        action, _ = self.fixed_planners[level].plan(model_obs, message)
        return self.env.step(action)


def run_episode_first(env, policy, driver, seed):
    obs, info = env.reset(seed=seed)
    total = default_total = 0.0
    requests = bits = steps = 0
    done = False
    levels = []
    while not done:
        request = policy.best_action(request_state(obs, info)) if can_request(obs) else 0
        level, _ = decode_request(request)
        level = level or "none"
        obs, reward, terminated, truncated, info = driver.step(env, obs, info, request)
        total += float(reward)
        default_total += float(info.get("reward_default_penalty", reward))
        if can_request(obs) and request:
            requests += 1
            bits += MESSAGE_BITS[level]
        levels.append(level if request else "none")
        steps += 1
        done = bool(terminated or truncated)
    return make_record(env, seed, "adaptive_first_step_dqn", total, default_total, steps, requests, bits, levels)


def run_episode_rollout(env, planner, seed):
    obs, info = env.reset(seed=seed)
    total = default_total = 0.0
    requests = bits = steps = 0
    done = False
    levels = []
    while not done:
        action, request, level, _ = planner.choose(
            obs, info["full_obs"], allow_requests=can_request(obs)
        )
        obs, reward, terminated, truncated, info = env.step(action)
        total += float(reward)
        default_total += float(info.get("reward_default_penalty", reward))
        if can_request(obs) and request:
            requests += 1
            bits += MESSAGE_BITS[level]
        levels.append(level if request else "none")
        steps += 1
        done = bool(terminated or truncated)
    return make_record(env, seed, "adaptive_rollout_mpc", total, default_total, steps, requests, bits, levels)


def make_record(env, seed, variant, total, default_total, steps, requests, bits, levels):
    crashed = bool(env.unwrapped.vehicle.crashed)
    arrived = bool(env.unwrapped.has_arrived(env.unwrapped.vehicle))
    return {
        "seed": seed,
        "variant": variant,
        "return": total,
        "return_default": default_total,
        "crashed": crashed,
        "arrived": arrived,
        "timeout": not crashed and not arrived,
        "steps": steps,
        "travel_time": float(steps) if arrived else np.nan,
        "requests": requests,
        "bits": bits,
        "levels": ";".join(levels),
    }


def print_results(results):
    metrics = ["return", "return_default", "crashed", "arrived", "timeout",
               "travel_time", "requests", "bits"]
    print(results.groupby("variant")[metrics].mean().to_string(float_format=lambda x: f"{x:.3f}"))
    paired = results.pivot(index="seed", columns="variant", values="return").dropna()
    if len(paired) > 1:
        delta = paired["adaptive_rollout_mpc"] - paired["adaptive_first_step_dqn"]
        half = 1.96 * delta.std(ddof=1) / np.sqrt(len(delta))
        print(f"\nPaired return delta (rollout MPC - request DQN): {delta.mean():.3f} ± {half:.3f} (95% CI)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=NUM_EVAL_EPISODES)
    parser.add_argument("--seed-start", type=int, default=EVAL_SEED_START)
    parser.add_argument("--cost", type=float, default=0.1)
    parser.add_argument("--horizon", type=int, default=2)
    parser.add_argument("--train-episodes", type=int, default=DQN_TRAIN_EPISODES)
    parser.add_argument("--dqn-seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--rollout-model",
        type=Path,
        default=Path("models/adaptive_world_model_messages_throughout_ordinary_reward_crash5.pt"),
    )
    parser.add_argument("--output", type=Path, default=Path("data/adaptive_mpc_dqn_comparison.csv"))
    args = parser.parse_args()
    device = torch.device(args.device)
    fixed_planners = load_fixed_planners(device)
    env = make_env()
    dqn_driver = FirstStepDQNDriver(fixed_planners, args.cost)
    dqn_driver.env = env
    try:
        policy, train_returns = train_request_dqn(
            env, dqn_driver.step, dqn_driver.cost_for, args.dqn_seed, args.train_episodes
        )
    finally:
        env.close()

    rollout_planner = RolloutAdaptiveMPC(
        load_shared_model(args.rollout_model, device),
        args.horizon,
        args.cost,
        allow_future_requests=True,
    )
    env = make_env()
    rows = []
    try:
        for i in range(args.episodes):
            seed = args.seed_start + i
            rows.append(run_episode_first(env, policy, dqn_driver, seed))
            rows.append(run_episode_rollout(env, rollout_planner, seed))
    finally:
        env.close()

    results = pd.DataFrame(rows)
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False)
    training_path = output.with_name(output.stem + "_dqn_training.csv")
    pd.DataFrame({"episode": np.arange(len(train_returns)), "return": train_returns}).to_csv(training_path, index=False)
    print_results(results)
    print(f"\nSaved evaluation rows: {output}")
    print(f"Saved request-DQN training returns: {training_path}")


if __name__ == "__main__":
    main()
