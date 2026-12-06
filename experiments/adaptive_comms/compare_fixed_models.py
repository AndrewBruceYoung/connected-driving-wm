"""Compare adaptive checkpoints to existing fixed-level checkpoints.

All models are evaluated on the same held-out episode starts and communication
schedule. Observation/reward errors are per-step; crash AUC is explicitly the
probability of any crash within the next H valid transitions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from agent.world_model import WorldModel
from environment.blocked_view import COLLISION_PENALTY
from environment.messages import model_inputs, model_message_size
from experiments.adaptive_comms.common import (
    COMM_LEVELS,
    ROOT,
    SharedAdaptiveWorldModel,
    load_saved_experience,
    make_sequences,
    split_episode_indices,
)
from experiments.adaptive_comms.evaluate_heldout import binary_auc, heldout_schedule
from experiments.adaptive_comms.evaluate_heldout import AdaptiveSequenceDataset
from experiments.adaptive_comms.train_helpers import max_message_size
from settings import WM_HIDDEN_SIZE, WM_LATENT_SIZE


FIXED_LEVELS = ("none", "semantic", "kinematic", "lidar", "grid")


def load_fixed_model(level, device):
    model = WorldModel(
        model_message_size(level),
        latent_size=WM_LATENT_SIZE,
        hidden_size=WM_HIDDEN_SIZE,
    ).to(device)
    path = ROOT / f"models/world_model_{level}.pt"
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    return model


@torch.no_grad()
def evaluate_fixed_model(model, level, data, seq, valid, rows, schedule, horizon, batch_size, device):
    requests, _, _ = schedule
    # Rebuild messages specifically for this fixed model's level, using one
    # consistent randomized request assignment for all models.
    fixed_messages = np.zeros(
        (len(data["action"]), model_message_size(level)), dtype=np.float32
    )
    model_obs = data["obs"].astype(np.float32).copy()
    for row in rows:
        request = int(requests[row])
        ask_a = request in (1, 3)
        ask_b = request in (2, 3)
        model_obs[row], fixed_messages[row] = model_inputs(
            level, data["obs"][row], data["full_obs"][row], ask_a, ask_b
        )
    levels = np.full(len(data["action"]), FIXED_LEVELS.index(level), dtype=np.int64)
    schedule_fixed = (requests, fixed_messages, levels)
    loader = DataLoader(
        AdaptiveSequenceDataset(
            data, seq, valid, rows, *schedule_fixed
        ),
        batch_size=batch_size,
        shuffle=False,
    )

    obs_sse = np.zeros(horizon)
    reward_sse = np.zeros(horizon)
    counts = np.zeros(horizon)
    crash_logits, crash_labels = [], []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        z = model.encode(batch["obs"])
        survival_logit = torch.zeros(len(z), device=device)
        crash_step_probs = []
        for t in range(horizon):
            message = batch["messages"][:, t]
            if level == "kinematic" and t > 0:
                # Existing fixed-level training gives a cooperative observation
                # only at the first imagined step; future query flags are zero.
                message = torch.zeros_like(message)
            action = batch["actions"][:, t]
            z, pred_reward, crash_logit = model.step(z, action, message)
            valid_t = batch["valid"][:, t] > 0.5
            obs_error = ((model.decode(z) - batch["next_obs"][:, t]) ** 2).mean(-1)
            reward_target = (
                batch["rewards"][:, t]
                - COLLISION_PENALTY * batch["crashed"][:, t]
            )
            reward_error = (pred_reward - reward_target) ** 2
            n = int(valid_t.sum())
            if n:
                obs_sse[t] += float(obs_error[valid_t].sum())
                reward_sse[t] += float(reward_error[valid_t].sum())
                counts[t] += n
            crash_step_probs.append(torch.sigmoid(crash_logit))
        # AUC target and score for crash within the H-step episode-valid window.
        valid = batch["valid"]
        labels = (batch["crashed"] * valid).max(dim=1).values > 0
        survival = torch.ones(len(z), device=device)
        for t, probability in enumerate(crash_step_probs):
            survival *= 1.0 - probability * valid[:, t]
        crash_logits.extend((1.0 - survival).cpu().tolist())
        crash_labels.extend(labels.cpu().tolist())
    return {
        "obs_mse": obs_sse / np.maximum(counts, 1),
        "reward_mse": reward_sse / np.maximum(counts, 1),
        "counts": counts.astype(int),
        "crash_auc": binary_auc(crash_labels, crash_logits),
    }


@torch.no_grad()
def evaluate_adaptive(path, data, seq, valid, rows, schedule, horizon, batch_size, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = SharedAdaptiveWorldModel(
        latent_dim=ckpt["latent_dim"], hidden_dim=ckpt["hidden_dim"]
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    loader = DataLoader(
        AdaptiveSequenceDataset(data, seq, valid, rows, *schedule),
        batch_size=batch_size,
        shuffle=False,
    )
    observation_errors = np.zeros(horizon)
    reward_errors = np.zeros(horizon)
    counts = np.zeros(horizon)
    crash_logits, crash_labels = [], []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        z = model.encode(batch["obs"])
        step_probabilities = []
        for t in range(horizon):
            level_ids = batch["level_ids"][:, t]
            messages = batch["messages"][:, t]
            requests = batch["requests"][:, t]
            if ckpt["schedule_mode"] == "first_step" and t > 0:
                level_ids = torch.zeros_like(level_ids)
                messages = torch.zeros_like(messages)
                requests = torch.zeros_like(requests)
            z, reward, crash_logit = model.step(
                z, batch["actions"][:, t], level_ids, messages, requests
            )
            mask = batch["valid"][:, t] > 0.5
            oerr = ((model.decode(z) - batch["next_obs"][:, t]) ** 2).mean(-1)
            ordinary_reward = (
                batch["rewards"][:, t]
                - COLLISION_PENALTY * batch["crashed"][:, t]
            )
            rerr = (reward - ordinary_reward) ** 2
            counts[t] += int(mask.sum())
            observation_errors[t] += float(oerr[mask].sum())
            reward_errors[t] += float(rerr[mask].sum())
            step_probabilities.append(torch.sigmoid(crash_logit))
        valid_t = batch["valid"]
        labels = (batch["crashed"][:, :horizon] * valid_t[:, :horizon]).max(dim=1).values > 0
        survival = torch.ones(len(z), device=device)
        for t, prob in enumerate(step_probabilities):
            survival *= 1.0 - prob * valid_t[:, t]
        crash_logits.extend((1.0 - survival).cpu().tolist())
        crash_labels.extend(labels.cpu().tolist())
    return {
        "obs_mse": observation_errors / np.maximum(counts, 1),
        "reward_mse": reward_errors / np.maximum(counts, 1),
        "counts": counts.astype(int),
        "crash_auc": binary_auc(crash_labels, crash_logits),
    }


def print_result(name, result):
    print(f"\n{name}: crash-within-5 AUC={result['crash_auc']:.4f}")
    print("step  observation-MSE  ordinary-reward-MSE  valid-starts")
    for i, (obs, reward, count) in enumerate(
        zip(result["obs_mse"], result["reward_mse"], result["counts"]), start=1
    ):
        print(f"{i:>4d}  {obs:>15.6f}  {reward:>10.4f}  {count:>12d}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data")
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    device = torch.device(args.device)
    files, data = load_saved_experience(args.data_dir)
    seq, valid = make_sequences(data["episode_key"], args.horizon)
    _, val_rows = split_episode_indices(data["episode_key"], args.val_fraction, args.seed)
    # Use one common per-transition synthetic schedule to compare architectures.
    schedule = heldout_schedule(data, val_rows, "every_step", args.seed + 100_003)
    print(f"Dataset files: {', '.join(map(str, files))}")
    print(f"Shared held-out starts={len(val_rows)}, horizon={args.horizon}")

    for level in FIXED_LEVELS:
        result = evaluate_fixed_model(
            load_fixed_model(level, device), level, data, seq, valid, val_rows,
            schedule, args.horizon, args.batch_size, device,
        )
        print_result(f"fixed-{level}", result)

    for name in (
        "adaptive_world_model_first_step_ordinary_reward_crash5.pt",
        "adaptive_world_model_messages_throughout_ordinary_reward_crash5.pt",
    ):
        path = ROOT / "models" / name
        if not path.exists():
            print(f"\nMissing adaptive checkpoint: {path}")
            continue
        result = evaluate_adaptive(
            path, data, seq, valid, val_rows, schedule, args.horizon,
            args.batch_size, device,
        )
        print_result(path.stem, result)


if __name__ == "__main__":
    main()
