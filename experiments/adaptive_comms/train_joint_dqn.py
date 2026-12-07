"""Train a DQN that jointly chooses the driving action and communication request.

Example:
    uv run python -m experiments.adaptive_comms.train_joint_dqn \
        --episodes 300 --cost 0.1 --seed 0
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

from environment.blocked_view import make_env
from experiments.adaptive_comms.common import (
    REQUESTABLE_LEVELS,
    REQUEST_NAMES,
)
from experiments.adaptive_comms.joint_dqn import (
    NUM_COMMUNICATION_CHOICES,
    NUM_DRIVING_ACTIONS,
    NUM_JOINT_ACTIONS,
    JointQNetwork,
    train_joint_dqn,
)
from settings import DQN_TRAIN_EPISODES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=DQN_TRAIN_EPISODES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cost", type=float, default=0.1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/adaptive_joint_dqn.pt"),
    )
    parser.add_argument(
        "--training-csv",
        type=Path,
        default=Path("data/adaptive_joint_dqn_training.csv"),
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    env = make_env()
    try:
        policy, returns = train_joint_dqn(
            env=env,
            episodes=args.episodes,
            seed=args.seed,
            cost_per_request=args.cost,
            device=device,
        )
    finally:
        env.close()

    checkpoint = args.checkpoint
    if not checkpoint.is_absolute():
        checkpoint = ROOT / checkpoint
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": policy.state_dict(),
            "observation_shape": (15, 7),
            "driving_actions": ["slower", "idle", "faster"],
            "communication_choices": REQUEST_NAMES,
            "num_driving_actions": NUM_DRIVING_ACTIONS,
            "num_communication_choices": NUM_COMMUNICATION_CHOICES,
            "num_joint_actions": NUM_JOINT_ACTIONS,
            "cost_per_request": args.cost,
            "seed": args.seed,
            "episodes": args.episodes,
        },
        checkpoint,
    )

    training_csv = args.training_csv
    if not training_csv.is_absolute():
        training_csv = ROOT / training_csv
    training_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "episode": np.arange(len(returns)),
            "return_after_communication_cost": returns,
        }
    ).to_csv(training_csv, index=False)

    print(f"Saved joint-action DQN checkpoint: {checkpoint}")
    print(f"Saved episode returns: {training_csv}")
    print(f"Mean return, final 50 episodes: {np.mean(returns[-50:]):.3f}")


if __name__ == "__main__":
    main()
