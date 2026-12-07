"""Held-out prediction metrics for the two adaptive world-model checkpoints.

Run from the repository root:
    uv run python -m experiments.adaptive_comms.evaluate_heldout

The split is by complete episode. Synthetic communication choices are generated
after the split using independent RNG streams for train and validation. Outputs
are printed to the terminal only (no plots/files).
"""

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
from experiments.adaptive_comms.train_helpers import (
    AdaptiveSequenceDataset,
    construct_episode_schedule,
    max_message_size,
)
from settings import WM_CRASH_WEIGHT


def binary_auc(labels, scores):
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    positives, negatives = scores[labels], scores[~labels]
    if not len(positives) or not len(negatives):
        return float("nan")
    return float(
        (positives[:, None] > negatives[None, :]).mean()
        + 0.5 * (positives[:, None] == negatives[None, :]).mean()
    )


def heldout_schedule(data, rows, mode, seed):
    """Create a fresh request schedule on held-out transition rows."""
    rng = np.random.default_rng(seed)
    requests = np.zeros(len(data["action"]), dtype=np.int64)
    chosen = rng.random(len(rows)) >= 0.2
    requests[rows[chosen]] = rng.integers(1, 9, size=int(chosen.sum()))

    messages = np.zeros((len(data["action"]), max_message_size()), dtype=np.float32)
    level_ids = np.zeros(len(data["action"]), dtype=np.int64)
    for row in rows:
        payload, level, _ = build_training_message(data, int(row), int(requests[row]))
        messages[row] = payload
        level_ids[row] = COMM_LEVELS.index(level)
    return requests, messages, level_ids


def make_loader(data, seq, valid, rows, horizon, schedule, batch_size):
    requests, messages, level_ids = schedule
    return DataLoader(
        AdaptiveSequenceDataset(
            data,
            seq,
            valid,
            rows,
            requests,
            messages,
            level_ids,
        ),
        batch_size=batch_size,
        shuffle=False,
    )


@torch.no_grad()
def evaluate_checkpoint(path, data, seq, valid, val_rows, args, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = SharedAdaptiveWorldModel(
        latent_dim=int(ckpt["latent_dim"]),
        hidden_dim=int(ckpt["hidden_dim"]),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    mode = ckpt["schedule_mode"]
    if args.eval_mode == "fresh":
        schedule_seed = args.seed + (0 if mode == "first_step" else 1) + 100_003
        schedule_rows = val_rows
    else:
        # Training used a fixed request schedule sampled once over all rows
        # before the split. Recreate it for checkpoint-aligned diagnostics.
        schedule_seed = args.seed
        schedule_rows = np.arange(len(data["action"]))
    schedule = heldout_schedule(data, schedule_rows, mode, schedule_seed)
    loader = make_loader(
        data, seq, valid, val_rows, args.horizon, schedule, args.batch_size
    )

    # Accumulate squared prediction errors by rollout depth and message modality.
    metrics = {
        level: {
            step: {"obs_sse": 0.0, "obs_n": 0, "reward_sse": 0.0, "reward_n": 0,
                   "crash5_logits": [], "crash5_labels": []}
            for step in range(args.horizon)
        }
        for level in COMM_LEVELS
    }
    overall = {
        step: {
            "obs_sse": 0.0, "obs_n": 0,
            "reward_sse": 0.0, "reward_n": 0,
            "crash5_logits": [], "crash5_labels": [],
        }
        for step in range(args.horizon)
    }

    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        z = model.encode(batch["obs"])
        for t in range(args.horizon):
            level_ids = batch["level_ids"][:, t]
            messages = batch["messages"][:, t]
            request = batch["requests"][:, t]
            if mode == "first_step" and t > 0:
                level_ids = torch.zeros_like(level_ids)
                messages = torch.zeros_like(messages)
                request = torch.zeros_like(request)

            z, reward_pred, crash_logit = model.step(
                z, batch["actions"][:, t], level_ids, messages, request
            )
            mask = batch["valid"][:, t] > 0.5
            obs_pred = model.decode(z)
            obs_true = batch["next_obs"][:, t]
            obs_err = ((obs_pred - obs_true) ** 2).mean(dim=1)
            reward_err = (reward_pred - batch["rewards"][:, t]) ** 2
            remaining_valid = batch["valid"][:, t:]
            crash_ahead_label = (
                (batch["crashed"][:, t:] * remaining_valid).max(dim=1).values > 0
            ).float()
            valid_count = int(mask.sum().item())
            overall[t]["obs_sse"] += float(obs_err[mask].sum().item())
            overall[t]["obs_n"] += valid_count
            overall[t]["reward_sse"] += float(reward_err[mask].sum().item())
            overall[t]["reward_n"] += valid_count
            if t == 0:
                overall[t]["crash5_logits"].extend(crash_logit[mask].cpu().tolist())
                overall[t]["crash5_labels"].extend(crash_ahead_label[mask].cpu().tolist())

            for level_index, level in enumerate(COMM_LEVELS):
                group_mask = mask & (level_ids == level_index)
                count = int(group_mask.sum().item())
                if not count:
                    continue
                entry = metrics[level][t]
                entry["obs_sse"] += float(obs_err[group_mask].sum().item())
                entry["obs_n"] += count
                entry["reward_sse"] += float(reward_err[group_mask].sum().item())
                entry["reward_n"] += count
                if t == 0:
                    entry["crash5_logits"].extend(crash_logit[group_mask].cpu().tolist())
                    entry["crash5_labels"].extend(
                        crash_ahead_label[group_mask].cpu().tolist()
                    )

    return metrics, overall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--first-step", type=Path, default=ROOT / "models/adaptive_world_model_first_step_ordinary_reward_crash5.pt")
    parser.add_argument("--throughout", type=Path, default=ROOT / "models/adaptive_world_model_messages_throughout_ordinary_reward_crash5.pt")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--eval-mode",
        choices=["fresh", "training-seed-reproduction"],
        default="fresh",
        help="fresh uses an independent held-out schedule; reproduction uses the training seed.",
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)

    files, data = load_saved_experience(args.data_dir)
    seq, valid = make_sequences(data["episode_key"], args.horizon)
    train_rows, val_rows = split_episode_indices(
        data["episode_key"], args.val_fraction, args.seed
    )
    print(f"Dataset files: {', '.join(map(str, files))}")
    print(
        f"Episode-held-out split: train starts={len(train_rows)}, "
        f"validation starts={len(val_rows)}, horizon={args.horizon}"
    )
    print(
        "Note: communication messages are synthesized independently after the "
        "episode split; recorded movement actions remain off-policy."
    )

    for label, checkpoint_path in (
        ("first_step", args.first_step),
        ("messages_throughout", args.throughout),
    ):
        checkpoint_path = (
            checkpoint_path
            if checkpoint_path.is_absolute()
            else ROOT / checkpoint_path
        )
        if not checkpoint_path.exists():
            print(f"\n{label}: checkpoint missing: {checkpoint_path}")
            continue
        metrics, overall = evaluate_checkpoint(
            checkpoint_path, data, seq, valid, val_rows, args, device
        )
        print(f"\n{label} held-out metrics by level")
        print("level       step  obs-MSE    reward-MSE  n")
        for level in COMM_LEVELS:
            item = metrics[level][0]
            if item["obs_n"] == 0:
                continue
            print(
                f"{level:12s} {1:>3d} "
                f"{item['obs_sse'] / item['obs_n']:.6f} "
                f"{item['reward_sse'] / item['reward_n']:.4f} "
                f"{item['obs_n']}"
            )
            auc = binary_auc(
                np.asarray(item["crash5_labels"], dtype=bool),
                item["crash5_logits"],
            )
            print(f"  crash-within-{args.horizon} AUC={auc:.4f}")
        print("all-levels  step  obs-MSE    reward-MSE  n")
        for t in range(args.horizon):
            item = overall[t]
            if not item["obs_n"]:
                continue
            print(
                f"all          {t + 1:>3d} "
                f"{item['obs_sse'] / item['obs_n']:.6f} "
                f"{item['reward_sse'] / item['reward_n']:.4f} "
                f"{item['obs_n']}"
            )
        item = overall[0]
        auc = binary_auc(
            np.asarray(item["crash5_labels"], dtype=bool),
            item["crash5_logits"],
        )
        print(f"all-levels crash-within-{args.horizon} AUC={auc:.4f}")


if __name__ == "__main__":
    main()
