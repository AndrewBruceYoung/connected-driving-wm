"""Train the shared adaptive world model with messages throughout imagined rollouts.

Run:
    uv run python -m experiments.adaptive_comms.train_messages_throughout_rollout
"""

from __future__ import annotations

from experiments.adaptive_comms.train_helpers import build_parser, train


def main():
    parser = build_parser(
        "Train a shared world model with fresh request/message inputs at every imagined step.",
        "adaptive_world_model_messages_throughout_ordinary_reward_crash5",
    )
    args = parser.parse_args()
    train(args, schedule_mode="every_step", experiment_name="messages-throughout")


if __name__ == "__main__":
    main()
