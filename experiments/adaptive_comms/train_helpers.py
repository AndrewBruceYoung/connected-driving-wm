"""Shared sequence training and validation utilities for adaptive world models."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from environment.blocked_view import COLLISION_PENALTY
from experiments.adaptive_comms.common import (
    COMM_LEVELS,
    ROOT,
    SequenceDataset,
    SharedAdaptiveWorldModel,
    build_training_message,
    load_saved_experience,
    make_sequences,
    split_episode_indices,
)
from settings import WM_CRASH_WEIGHT


def build_parser(description, default_name):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--latent-dim", type=int, default=32)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--device", default="cpu")
    p.add_argument("--checkpoint", type=Path, default=ROOT / f"models/{default_name}.pt")
    return p


def construct_episode_schedule(data, mode, seed):
    """Assign one synthetic communication choice to each recorded transition."""
    rng = np.random.default_rng(seed)
    n = len(data["action"])
    if mode not in ("first_step", "every_step"):
        raise ValueError(f"Unknown communication schedule: {mode}")
    # Keep one fifth of examples as no-request; distribute the rest uniformly
    # across four modalities and two neighbors.
    requests = np.zeros(n, dtype=np.int64)
    chosen = rng.random(n) >= 0.2
    requests[chosen] = rng.integers(1, 9, size=int(chosen.sum()), dtype=np.int64)

    messages = np.zeros((n, max_message_size()), dtype=np.float32)
    level_ids = np.zeros(n, dtype=np.int64)
    for row in range(n):
        payload, level, _ = build_training_message(data, row, int(requests[row]))
        messages[row] = payload
        level_ids[row] = COMM_LEVELS.index(level)
    return requests, messages, level_ids


def max_message_size():
    from environment.messages import model_message_size

    return max(model_message_size(level) for level in ("none", "semantic", "kinematic", "lidar", "grid"))


class AdaptiveSequenceDataset(SequenceDataset):
    def __init__(self, data, seq, valid, starts, requests, messages, level_ids):
        super().__init__(data, seq, valid, starts)
        self.requests = requests
        self.messages = messages
        self.level_ids = level_ids

    def __getitem__(self, i):
        item = super().__getitem__(i)
        start = int(self.starts[i])
        rows = self.seq[start]
        item["requests"] = torch.from_numpy(self.requests[rows])
        item["messages"] = torch.from_numpy(self.messages[rows])
        item["level_ids"] = torch.from_numpy(self.level_ids[rows])
        return item


def build_loaders(args, schedule_mode):
    paths, data = load_saved_experience(args.data_dir)
    seq, valid = make_sequences(data["episode_key"], args.horizon)
    train_starts, val_starts = split_episode_indices(
        data["episode_key"], args.val_fraction, args.seed
    )
    requests, messages, level_ids = construct_episode_schedule(
        data, schedule_mode, args.seed
    )
    train_loader = DataLoader(
        AdaptiveSequenceDataset(
            data, seq, valid, train_starts, requests, messages, level_ids
        ),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        AdaptiveSequenceDataset(
            data, seq, valid, val_starts, requests, messages, level_ids
        ),
        batch_size=args.batch_size,
        shuffle=False,
    )
    print(
        "Training caveat: actions come from recorded behavior policies; message "
        "choices are synthesized from full observations (off-policy communication)."
    )
    return paths, data, train_loader, val_loader


def run_epoch(model, loader, device, optimizer=None, schedule_mode="first_step"):
    training = optimizer is not None
    model.train(training)
    sums = {}
    seen = 0
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        z = model.encode(batch["obs"])
        horizon = batch["actions"].shape[1]
        losses = {
            "obs": 0.0, "reward": 0.0, "crash": 0.0,
            "obs_first": 0.0, "reward_first": 0.0, "crash_first": 0.0,
            "obs_later": 0.0, "reward_later": 0.0, "crash_later": 0.0,
        }
        alive = batch["valid"]

        for t in range(horizon):
            # One request per starting transition in first-step-only mode;
            # every-step mode draws a synthetic request at each imagined step.
            msg = batch["messages"][:, t]
            level_id = batch["level_ids"][:, t]
            if schedule_mode == "first_step" and t > 0:
                msg = torch.zeros_like(msg)
                level_id = torch.zeros_like(level_id)
            request_flag = batch["requests"][:, t]
            if schedule_mode == "first_step" and t > 0:
                request_flag = torch.zeros_like(request_flag)
            z, reward_pred, crash_logit = model.step(
                z, batch["actions"][:, t], level_id, msg, request_flag
            )
            mask = alive[:, t]
            obs_error = ((model.decode(z) - batch["next_obs"][:, t]) ** 2).mean(-1)
            # Match the fixed-level teammate models: predict ordinary reward
            # separately from the crash penalty, which is handled by crash head.
            ordinary_reward = (
                batch["rewards"][:, t]
                - COLLISION_PENALTY * batch["crashed"][:, t]
            )
            reward_error = (reward_pred - ordinary_reward) ** 2
            # The crash head target is the event "a crash occurs within the
            # next H transitions", matching the teammate's world-model target.
            future_crash = torch.zeros_like(batch["crashed"][:, t])
            for future_t in range(t, horizon):
                future_valid = batch["valid"][:, future_t] > 0.5
                future_crash = torch.maximum(
                    future_crash,
                    batch["crashed"][:, future_t] * future_valid.float(),
                )
            crash_error = F.binary_cross_entropy_with_logits(
                crash_logit,
                future_crash,
                pos_weight=torch.tensor(WM_CRASH_WEIGHT, device=device),
                reduction="none",
            )
            denom = mask.sum().clamp_min(1.0)
            obs_step = (obs_error * mask).sum() / denom
            reward_step = (reward_error * mask).sum() / denom
            crash_step = (crash_error * mask).sum() / denom
            losses["obs"] = losses["obs"] + obs_step
            losses["reward"] = losses["reward"] + reward_step
            losses["crash"] = losses["crash"] + crash_step
            group = "first" if t == 0 else "later"
            losses[f"obs_{group}"] = losses[f"obs_{group}"] + obs_step
            losses[f"reward_{group}"] = losses[f"reward_{group}"] + reward_step
            losses[f"crash_{group}"] = losses[f"crash_{group}"] + crash_step

        losses["obs"] = losses["obs"] / horizon
        losses["reward"] = losses["reward"] / horizon
        losses["crash"] = losses["crash"] / horizon
        losses["obs_first"] = losses["obs_first"]
        losses["reward_first"] = losses["reward_first"]
        losses["crash_first"] = losses["crash_first"]
        if horizon > 1:
            for name in ("obs_later", "reward_later", "crash_later"):
                losses[name] = losses[name] / (horizon - 1)
        loss = losses["obs"] + losses["reward"] + losses["crash"]
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        n = len(batch["obs"])
        seen += n
        for name, value in losses.items():
            sums[name] = sums.get(name, 0.0) + float(value.detach()) * n
        sums["total"] = sums.get("total", 0.0) + float(loss.detach()) * n
    return {key: value / max(seen, 1) for key, value in sums.items()}


def train(args, schedule_mode, experiment_name):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    paths, data, train_loader, val_loader = build_loaders(args, schedule_mode)
    model = SharedAdaptiveWorldModel(args.latent_dim, args.hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    checkpoint = args.checkpoint
    if not checkpoint.is_absolute():
        checkpoint = ROOT / checkpoint
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    history = []
    print(f"Dataset files: {', '.join(str(p) for p in paths)}")
    print(f"Transitions: {len(data['action'])}; schedule={schedule_mode}; device={device}")
    print(
        "Training caveat: movement actions are from recorded policies; "
        "communication schedules are synthesized from each stored full_obs."
    )

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model, train_loader, device, optimizer, schedule_mode
        )
        val_metrics = run_epoch(model, val_loader, device, None, schedule_mode)
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        print(
            f"{experiment_name} epoch {epoch:02d}/{args.epochs}: "
            f"train obs={train_metrics['obs']:.4f} reward={train_metrics['reward']:.4f} "
            f"crash={train_metrics['crash']:.4f}; "
            f"val obs={val_metrics['obs']:.4f} reward={val_metrics['reward']:.4f} "
            f"crash={val_metrics['crash']:.4f}; "
            f"val first obs/reward/crash="
            f"{val_metrics['obs_first']:.4f}/{val_metrics['reward_first']:.4f}/"
            f"{val_metrics['crash_first']:.4f}"
            + (
                f"; later obs/reward/crash="
                f"{val_metrics['obs_later']:.4f}/{val_metrics['reward_later']:.4f}/"
                f"{val_metrics['crash_later']:.4f}"
                if args.horizon > 1
                else ""
            )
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
                    "schedule_mode": schedule_mode,
                    "crash_target": "any crash in current-and-future valid steps through horizon",
                    "train_config": vars(args),
                    "data_files": [str(path) for path in paths],
                    "best_val_loss": best,
                    "history": history,
                },
                checkpoint,
            )
    print(f"Saved separate adaptive world model to {checkpoint}")
    return history
