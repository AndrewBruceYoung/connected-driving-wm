"""Train the shared adaptive world model with communication at rollout start only.

Run:
    uv run python -m experiments.adaptive_comms.train_first_step_only
"""

from __future__ import annotations

from experiments.adaptive_comms.train_helpers import build_parser, train


def main():
    parser = build_parser(
        "Train a shared world model with only the first imagined step receiving a message.",
        "adaptive_world_model_first_step_ordinary_reward_crash5",
    )
    args = parser.parse_args()
    train(args, schedule_mode="first_step", experiment_name="first-step-only")


if __name__ == "__main__":
    main()
