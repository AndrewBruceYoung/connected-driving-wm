"""Collect world-model training episodes using a frozen joint-action DQN.

Run from the repository root:
    uv run python -m experiments.adaptive_comms.collect_joint_dqn_episodes \
        --episodes 500 --seed-start 70000

The NPZ stores the masked and full observations, the executed joint policy
decisions, and the simulator outcomes. ``crashed`` is the per-transition event
label; a later model trainer can construct episode-bounded crash-within-five
targets from it.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.connected_agent import can_request
from environment.blocked_view import make_env
from environment.messages import (
    MESSAGE_BITS,
    model_message_size,
    model_inputs,
)
from experiments.adaptive_comms.common import (
    COMM_LEVELS,
    decode_request,
)
from experiments.adaptive_comms.joint_dqn import (
    JointQNetwork,
    decode_joint_action,
    request_cost,
)
from settings import COLLECT_SEED_START


def load_policy(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    policy = JointQNetwork().to(device)
    policy.load_state_dict(checkpoint["state_dict"])
    policy.eval()
    return policy, checkpoint


def _payload_width():
    """Largest model message vector, including the per-neighbor answer flags."""
    return max(model_message_size(level) for level in COMM_LEVELS)


def collect(args):
    checkpoint_path = args.checkpoint
    if not checkpoint_path.is_absolute():
        checkpoint_path = ROOT / checkpoint_path
    output_path = args.output
    if not output_path.is_absolute():
        output_path = ROOT / output_path

    device = torch.device(args.device)
    policy, checkpoint = load_policy(checkpoint_path, device)
    cost = float(checkpoint.get("cost_per_request", 0.0))
    payload_width = _payload_width()
    rows = []
    episode_returns = []
    episode_requests = []

    env = make_env()
    try:
        for episode_index in range(args.episodes):
            seed = args.seed_start + episode_index
            obs, info = env.reset(seed=seed)
            done = False
            step_index = 0
            episode_return = 0.0
            num_requests = 0

            while not done:
                decision_obs = np.asarray(obs, dtype=np.float32).copy()
                decision_full_obs = np.asarray(info["full_obs"], dtype=np.float32).copy()
                allowed = bool(can_request(obs))
                joint_action = policy.best_joint_action(obs, allow_request=allowed)
                driving_action, request = decode_joint_action(joint_action)
                level, neighbor = decode_request(request)
                level = level or "none"

                if level == "none":
                    message = np.zeros(2, dtype=np.float32)
                    model_obs = decision_obs.copy()
                else:
                    ask_a, ask_b = neighbor == "A", neighbor == "B"
                    model_obs, message = model_inputs(
                        level,
                        decision_obs,
                        decision_full_obs,
                        ask_a=ask_a,
                        ask_b=ask_b,
                    )
                    model_obs = np.asarray(model_obs, dtype=np.float32)
                    message = np.asarray(message, dtype=np.float32)

                next_obs, reward, terminated, truncated, next_info = env.step(
                    driving_action
                )
                done = bool(terminated or truncated)
                crashed = bool(next_info.get("crashed", False))
                arrived = bool(env.unwrapped.has_arrived(env.unwrapped.vehicle))
                allowed_cost = allowed and request != 0
                cost_paid = request_cost(request, cost) if allowed_cost else 0.0
                episode_return += float(reward) - cost_paid
                if allowed_cost:
                    num_requests += 1

                padded_message = np.zeros(payload_width, dtype=np.float32)
                message_flat = message.reshape(-1)
                padded_message[: min(payload_width, len(message_flat))] = (
                    message_flat[:payload_width]
                )

                rows.append(
                    {
                        "episode": episode_index,
                        "seed": seed,
                        "step": step_index,
                        "obs": decision_obs,
                        "full_obs": decision_full_obs,
                        "model_obs": model_obs,
                        "message": padded_message,
                        "action": int(driving_action),
                        "joint_action": int(joint_action),
                        "request": int(request if allowed else 0),
                        "request_allowed": allowed,
                        "communication_level": level,
                        "neighbor": neighbor or "none",
                        "message_bits": int(
                            MESSAGE_BITS[level] if allowed_cost else 0
                        ),
                        "reward": float(reward),
                        "reward_minus_comm_cost": float(reward) - cost_paid,
                        "crashed": crashed,
                        "arrived": arrived,
                        "terminated": bool(terminated),
                        "truncated": bool(truncated),
                        "done": done,
                        "next_obs": np.asarray(next_obs, dtype=np.float32).copy(),
                        "next_full_obs": np.asarray(
                            next_info["full_obs"], dtype=np.float32
                        ).copy(),
                        "num_hidden": int(info.get("num_hidden", 0)),
                        "next_num_hidden": int(next_info.get("num_hidden", 0)),
                    }
                )
                obs, info = next_obs, next_info
                step_index += 1

            episode_returns.append(episode_return)
            episode_requests.append(num_requests)
            if (episode_index + 1) % args.log_every == 0:
                recent = episode_returns[-args.log_every :]
                print(
                    f"episodes {episode_index + 1}/{args.episodes}; "
                    f"recent mean cost-adjusted return={np.mean(recent):.3f}; "
                    f"requests/episode={np.mean(episode_requests[-args.log_every :]):.2f}"
                )
    finally:
        env.close()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        episode=np.asarray([row["episode"] for row in rows], dtype=np.int32),
        seed=np.asarray([row["seed"] for row in rows], dtype=np.int64),
        step=np.asarray([row["step"] for row in rows], dtype=np.int16),
        obs=np.stack([row["obs"] for row in rows]).astype(np.float32),
        full_obs=np.stack([row["full_obs"] for row in rows]).astype(np.float32),
        model_obs=np.stack([row["model_obs"] for row in rows]).astype(np.float32),
        message=np.stack([row["message"] for row in rows]).astype(np.float32),
        action=np.asarray([row["action"] for row in rows], dtype=np.int64),
        joint_action=np.asarray([row["joint_action"] for row in rows], dtype=np.int64),
        request=np.asarray([row["request"] for row in rows], dtype=np.int64),
        request_allowed=np.asarray(
            [row["request_allowed"] for row in rows], dtype=bool
        ),
        communication_level=np.asarray(
            [row["communication_level"] for row in rows], dtype="U10"
        ),
        neighbor=np.asarray([row["neighbor"] for row in rows], dtype="U4"),
        message_bits=np.asarray([row["message_bits"] for row in rows], dtype=np.int32),
        reward=np.asarray([row["reward"] for row in rows], dtype=np.float32),
        reward_minus_comm_cost=np.asarray(
            [row["reward_minus_comm_cost"] for row in rows], dtype=np.float32
        ),
        crashed=np.asarray([row["crashed"] for row in rows], dtype=bool),
        arrived=np.asarray([row["arrived"] for row in rows], dtype=bool),
        terminated=np.asarray([row["terminated"] for row in rows], dtype=bool),
        truncated=np.asarray([row["truncated"] for row in rows], dtype=bool),
        done=np.asarray([row["done"] for row in rows], dtype=bool),
        next_obs=np.stack([row["next_obs"] for row in rows]).astype(np.float32),
        next_full_obs=np.stack([row["next_full_obs"] for row in rows]).astype(np.float32),
        num_hidden=np.asarray([row["num_hidden"] for row in rows], dtype=np.int16),
        next_num_hidden=np.asarray(
            [row["next_num_hidden"] for row in rows], dtype=np.int16
        ),
        episode_return=np.asarray(episode_returns, dtype=np.float32),
        episode_requests=np.asarray(episode_requests, dtype=np.int16),
        communication_levels=np.asarray(COMM_LEVELS, dtype="U10"),
    )
    print(
        f"Saved {len(rows)} transitions from {args.episodes} episodes to {output_path}"
    )
    print(
        f"Mean return after communication cost={np.mean(episode_returns):.3f}; "
        f"mean requests/episode={np.mean(episode_requests):.2f}; "
        f"crash transitions={sum(row['crashed'] for row in rows)}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed-start", type=int, default=COLLECT_SEED_START + 50_000)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("models/adaptive_joint_dqn.pt")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/adaptive_joint_dqn_world_model_data.npz"),
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--log-every", type=int, default=25)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.log_every < 1:
        parser.error("--log-every must be positive")
    collect(args)


if __name__ == "__main__":
    main()
