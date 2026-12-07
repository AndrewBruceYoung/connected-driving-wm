"""Train the adaptive request DQN for the first-step adaptive world model.

Run from the repository root:
    uv run python -m experiments.adaptive_comms.train_request_dqn --cost 0.1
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
    build_training_message,
    decode_request,
)
from experiments.adaptive_comms.request_dqn import AdaptiveQNetwork, request_state, train_request_dqn
from settings import MPC_HORIZON, MPC_RISK_AVERSION, WM_HIDDEN_SIZE, WM_LATENT_SIZE


def load_models(device):
    models = {}
    for level in COMM_LEVELS:
        model = WorldModel(
            model_message_size(level), WM_LATENT_SIZE, WM_HIDDEN_SIZE
        ).to(device)
        model.load_state_dict(
            torch.load(ROOT / f"models/world_model_{level}.pt",
                       map_location=device, weights_only=True)
        )
        models[level] = MPCPlanner(model, MPC_HORIZON, MPC_RISK_AVERSION)
    adaptive_ckpt = torch.load(
        ROOT / "models/adaptive_world_model_first_step_ordinary_reward_crash5.pt",
        map_location=device,
        weights_only=False,
    )
    adaptive = SharedAdaptiveWorldModel(
        adaptive_ckpt["latent_dim"], adaptive_ckpt["hidden_dim"]
    ).to(device)
    adaptive.load_state_dict(adaptive_ckpt["state_dict"])
    adaptive.eval()
    return models, adaptive


class FirstStepModelDriver:
    def __init__(self, models, adaptive_model, request_cost, device):
        self.models = models
        self.adaptive_model = adaptive_model
        self.request_cost = float(request_cost)
        self.device = torch.device(device)

    def cost_for(self, request):
        level, _ = decode_request(request)
        return 0.0 if level is None else self.request_cost * MESSAGE_BITS[level] / 32.0

    @torch.no_grad()
    def choose_level(self, obs, full_obs, request):
        level, neighbor = decode_request(request)
        level = level or "none"
        payload, _, _ = build_training_message(
            {"obs": obs[None], "full_obs": full_obs[None]}, 0, request
        )
        z = self.adaptive_model.encode(
            torch.as_tensor(np.asarray(obs, np.float32).reshape(1, -1), device=self.device)
        )
        _, reward, crash_logit = self.adaptive_model.step(
            z,
            torch.tensor([1], dtype=torch.long, device=self.device),
            torch.tensor([COMM_LEVELS.index(level)], dtype=torch.long, device=self.device),
            torch.as_tensor(payload[None], dtype=torch.float32, device=self.device),
            torch.tensor([float(request != 0)], dtype=torch.float32, device=self.device),
        )
        # DQN selects the request; this estimate can be used as auxiliary metadata,
        # while the fixed-level planner below chooses the actual driving action.
        return level, neighbor

    def step(self, env, obs, info, request):
        level, neighbor = self.choose_level(obs, info["full_obs"], request)
        model_obs, message = model_inputs(
            level,
            obs,
            info["full_obs"],
            ask_a=(neighbor == "A"),
            ask_b=(neighbor == "B"),
        )
        action, _ = self.models[level].plan(model_obs, message)
        return env.step(action)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cost", type=float, default=0.1)
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, default=Path("models/adaptive_request_dqn.pt"))
    args = p.parse_args()
    device = torch.device(args.device)
    fixed_models, adaptive_model = load_models(device)
    env = make_env()
    driver = FirstStepModelDriver(fixed_models, adaptive_model, args.cost, device)
    try:
        policy, returns = train_request_dqn(
            env, driver.step, driver.cost_for, args.seed, args.episodes
        )
    finally:
        env.close()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": policy.state_dict(),
            "state_size": 15 * 7 + 2,
            "actions": ["none"] + [
                f"{level}_{neighbor}"
                for level in ("semantic", "kinematic", "lidar", "grid")
                for neighbor in ("A", "B")
            ],
            "cost": args.cost,
            "seed": args.seed,
            "train_returns": returns,
        },
        output,
    )
    print(f"Saved request policy to {output}")
    print(f"Mean training return: {float(np.mean(returns)):.3f}")


if __name__ == "__main__":
    main()
