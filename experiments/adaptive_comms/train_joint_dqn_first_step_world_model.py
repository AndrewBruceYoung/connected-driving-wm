"""Train a first-step-message world model on joint-DQN-collected episodes.

Run from the repository root:
    uv run python -m experiments.adaptive_comms.train_joint_dqn_first_step_world_model \
        --epochs 30

Only the first transition in each five-step imagined window receives its
recorded DQN message. The crash target is any crash within the next five valid
transitions, never crossing an episode boundary.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from environment.blocked_view import COLLISION_PENALTY
from environment.messages import (
    model_inputs,
    model_message_size,
)
from experiments.adaptive_comms.common import (
    COMM_LEVELS,
    SharedAdaptiveWorldModel,
)
from settings import WM_CRASH_WEIGHT


def load_and_prepare(path: Path):
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    needed = {
        "episode", "step", "obs", "full_obs", "message", "action", "request",
        "communication_level", "neighbor", "reward", "crashed", "done",
        "next_obs", "next_full_obs",
    }
    missing = needed - data.keys()
    if missing:
        raise ValueError(f"{path} lacks required keys: {sorted(missing)}")

    n = len(data["action"])
    model_obs = np.empty_like(data["obs"], dtype=np.float32)
    next_model_obs = np.empty_like(data["next_obs"], dtype=np.float32)
    level_ids = np.empty(n, dtype=np.int64)
    request_flags = data["request"].astype(np.float32)
    for i in range(n):
        level = str(data["communication_level"][i])
        neighbor = str(data["neighbor"][i])
        ask_a, ask_b = neighbor == "A", neighbor == "B"
        model_obs[i], _ = model_inputs(
            level, data["obs"][i], data["full_obs"][i], ask_a, ask_b
        )
        # A step's reply is not carried into the next environment observation.
        # The next model input is formed using the next transition's recorded
        # request, matching how the policy actually interacted with the env.
        next_level = str(data["communication_level"][i])
        next_model_obs[i], _ = model_inputs(
            next_level,
            data["next_obs"][i],
            data["next_full_obs"][i],
            ask_a,
            ask_b,
        )
        level_ids[i] = COMM_LEVELS.index(level)

    # Validate that recordings and reconstructed current model inputs agree,
    # allowing small float-format differences.
    if "model_obs" in data and not np.allclose(
        model_obs, data["model_obs"], atol=1e-6
    ):
        raise ValueError("Reconstructed current model observations differ from saved model_obs")
    data["model_obs"] = model_obs
    data["next_model_obs"] = next_model_obs
    data["level_ids"] = level_ids
    data["request_flags"] = request_flags

    # Sort explicitly by (episode, step); dataset generation currently emits
    # that order, but training must not silently depend on file ordering.
    order = np.lexsort((data["step"], data["episode"]))
    data = {
        key: (value[order] if value.ndim > 0 and len(value) == n else value)
        for key, value in data.items()
    }
    if len(np.unique(data["episode"])) < 2:
        raise ValueError("Need at least two episodes for an episode-level split")
    for episode in np.unique(data["episode"]):
        idx = np.flatnonzero(data["episode"] == episode)
        expected = np.arange(len(idx))
        if not np.array_equal(data["step"][idx], expected):
            raise ValueError(f"Episode {episode} has missing or unordered step indices")
        if not bool(data["done"][idx[-1]]) or np.any(data["done"][idx[:-1]]):
            raise ValueError(f"Episode {episode} has invalid done flags")
    return data


def episode_split(episodes, val_fraction, seed):
    unique = np.unique(episodes)
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique)
    n_val = max(1, min(len(unique) - 1, round(len(unique) * val_fraction)))
    val_episodes = set(shuffled[:n_val].tolist())
    train_starts, val_starts = [], []
    for episode in unique:
        starts = np.flatnonzero(episodes == episode)
        (val_starts if episode in val_episodes else train_starts).extend(starts.tolist())
    return np.asarray(train_starts), np.asarray(val_starts)


def make_windows(data, starts, horizon):
    windows, masks = [], []
    for start in starts:
        episode = data["episode"][start]
        rows = []
        for offset in range(horizon):
            row = start + offset
            if row >= len(data["episode"]) or data["episode"][row] != episode:
                break
            rows.append(row)
        windows.append(rows + [rows[-1]] * (horizon - len(rows)))
        masks.append([1.0] * len(rows) + [0.0] * (horizon - len(rows)))
    return np.asarray(windows, dtype=np.int64), np.asarray(masks, dtype=np.float32)


class WindowDataset(Dataset):
    def __init__(self, data, windows, valid):
        self.data, self.windows, self.valid = data, windows, valid

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        rows = self.windows[index]
        return {
            "obs": torch.from_numpy(self.data["model_obs"][rows[0]].reshape(-1)),
            "actions": torch.from_numpy(self.data["action"][rows]),
            "rewards": torch.from_numpy(self.data["reward"][rows].astype(np.float32)),
            "crashed": torch.from_numpy(self.data["crashed"][rows].astype(np.float32)),
            "next_obs": torch.from_numpy(
                self.data["next_model_obs"][rows].reshape(len(rows), -1)
            ),
            "messages": torch.from_numpy(self.data["message"][rows].astype(np.float32)),
            "level_ids": torch.from_numpy(self.data["level_ids"][rows]),
            "requests": torch.from_numpy(self.data["request_flags"][rows]),
            "valid": torch.from_numpy(self.valid[index]),
        }


def run_epoch(model, loader, device, horizon, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = {"total": 0.0, "obs": 0.0, "reward": 0.0, "crash": 0.0}
    count = 0
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        z = model.encode(batch["obs"])
        obs_loss = reward_loss = crash_loss = torch.zeros((), device=device)
        valid = batch["valid"]

        for t in range(horizon):
            if t == 0:
                message = batch["messages"][:, 0]
                level_ids = batch["level_ids"][:, 0]
                request_flag = batch["requests"][:, 0]
            else:
                message = torch.zeros_like(batch["messages"][:, t])
                level_ids = torch.zeros_like(batch["level_ids"][:, t])
                request_flag = torch.zeros_like(batch["requests"][:, t])

            z, predicted_reward, crash_logit = model.step(
                z, batch["actions"][:, t], level_ids, message, request_flag
            )
            mask = valid[:, t]
            denom = mask.sum().clamp_min(1.0)
            predicted_obs = model.decode(z)
            step_obs_loss = ((predicted_obs - batch["next_obs"][:, t]) ** 2).mean(-1)
            ordinary_reward = (
                batch["rewards"][:, t]
                - COLLISION_PENALTY * batch["crashed"][:, t]
            )
            step_reward_loss = (predicted_reward - ordinary_reward) ** 2

            # Label crash within the next five actual transitions, but only
            # transitions valid in this same episode window count.
            future_crash = torch.zeros_like(batch["crashed"][:, t])
            for k in range(t, min(t + 5, horizon)):
                future_crash = torch.maximum(
                    future_crash, batch["crashed"][:, k] * valid[:, k]
                )
            step_crash_loss = F.binary_cross_entropy_with_logits(
                crash_logit,
                future_crash,
                pos_weight=torch.tensor(WM_CRASH_WEIGHT, device=device),
                reduction="none",
            )
            obs_loss = obs_loss + (step_obs_loss * mask).sum() / denom
            reward_loss = reward_loss + (step_reward_loss * mask).sum() / denom
            crash_loss = crash_loss + (step_crash_loss * mask).sum() / denom

        obs_loss = obs_loss / horizon
        reward_loss = reward_loss / horizon
        crash_loss = crash_loss / horizon
        total_loss = obs_loss + reward_loss + crash_loss
        if training:
            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        batch_size = len(batch["obs"])
        count += batch_size
        totals["obs"] += float(obs_loss.detach()) * batch_size
        totals["reward"] += float(reward_loss.detach()) * batch_size
        totals["crash"] += float(crash_loss.detach()) * batch_size
        totals["total"] += float(total_loss.detach()) * batch_size
    return {key: value / max(count, 1) for key, value in totals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/adaptive_joint_dqn_world_model_data.npz"),
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/adaptive_world_model_joint_dqn_first_step_crash5.pt"),
    )
    args = parser.parse_args()
    if args.horizon != 5:
        parser.error("Crash target is fixed at five transitions; use --horizon 5.")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data_path = args.data if args.data.is_absolute() else ROOT / args.data
    checkpoint_path = args.checkpoint if args.checkpoint.is_absolute() else ROOT / args.checkpoint
    data = load_and_prepare(data_path)
    train_starts, val_starts = episode_split(
        data["episode"], args.val_fraction, args.seed
    )
    train_windows, train_valid = make_windows(data, train_starts, args.horizon)
    val_windows, val_valid = make_windows(data, val_starts, args.horizon)
    train_loader = DataLoader(
        WindowDataset(data, train_windows, train_valid),
        batch_size=args.batch_size, shuffle=True,
    )
    val_loader = DataLoader(
        WindowDataset(data, val_windows, val_valid),
        batch_size=args.batch_size, shuffle=False,
    )

    device = torch.device(args.device)
    model = SharedAdaptiveWorldModel(args.latent_dim, args.hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best = float("inf")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    train_episode_ids = np.unique(data["episode"][train_starts])
    val_episode_ids = np.unique(data["episode"][val_starts])
    print(
        f"Loaded {len(data['action'])} transitions / {len(np.unique(data['episode']))} episodes; "
        f"train episodes={len(train_episode_ids)}, val episodes={len(val_episode_ids)}; "
        f"first-step recorded messages; crash-within-5 target."
    )

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model, train_loader, device, args.horizon, optimizer
        )
        val_metrics = run_epoch(model, val_loader, device, args.horizon)
        print(
            f"epoch {epoch:02d}/{args.epochs}: "
            f"train total={train_metrics['total']:.4f} "
            f"(obs={train_metrics['obs']:.4f}, reward={train_metrics['reward']:.4f}, "
            f"crash={train_metrics['crash']:.4f}); "
            f"val total={val_metrics['total']:.4f} "
            f"(obs={val_metrics['obs']:.4f}, reward={val_metrics['reward']:.4f}, "
            f"crash={val_metrics['crash']:.4f})"
        )
        if val_metrics["total"] < best:
            best = val_metrics["total"]
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "latent_dim": args.latent_dim,
                    "hidden_dim": args.hidden_dim,
                    "message_schema": {
                        "levels": list(COMM_LEVELS),
                        "payload_size": model.message_dim,
                    },
                    "schedule_mode": "first_step",
                    "crash_target": "any crash in current-and-next-four valid transitions",
                    "data_file": str(data_path),
                    "train_episode_ids": train_episode_ids,
                    "validation_episode_ids": val_episode_ids,
                    "best_val_loss": best,
                    "epoch": epoch,
                    "args": vars(args),
                },
                checkpoint_path,
            )
    print(f"Saved best validation checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
