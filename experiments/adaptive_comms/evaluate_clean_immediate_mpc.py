"""Evaluate only the clean immediate-crash model with first-step request MPC."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from environment.blocked_view import make_env
from experiments.adaptive_comms.evaluate_clean_model_vs_fixed_mpc import (
    SharedModelMPC,
    load_shared,
    run_episode,
)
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
        "--checkpoint",
        type=Path,
        default=Path("models/adaptive_world_model_clean_dqn_first_step_immediate_crash.pt"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/clean_immediate_model_mpc_evaluation.csv"),
    )
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if not 1 <= args.horizon <= 5:
        parser.error("--horizon must be between 1 and 5")

    checkpoint = args.checkpoint
    if not checkpoint.is_absolute():
        checkpoint = ROOT / checkpoint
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
    results = []
    try:
        for i in range(args.episodes):
            seed = args.seed_start + i
            results.append(run_episode(env, planner, "clean_immediate_model_mpc", seed))
            if (i + 1) % 25 == 0:
                print(f"Completed {i + 1}/{args.episodes} episodes")
    finally:
        env.close()

    frame = pd.DataFrame(results)
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    columns = [
        "return",
        "return_minus_comm_cost",
        "crashed",
        "arrived",
        "timeout",
        "travel_time",
        "requests",
        "bits",
    ]
    print(frame[columns].mean().to_string(float_format=lambda value: f"{value:.3f}"))
    print(f"\nSaved per-episode outcomes to {output}")


if __name__ == "__main__":
    main()
