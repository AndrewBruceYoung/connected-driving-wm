"""Evaluate DQN-trained adaptive world models on held-out episodes.

Reports one-step decoded observation MSE, ordinary reward MSE, and crash-within-
five ROC AUC. The checkpoint's saved validation episode IDs define the held-out
set, keeping the evaluation split identical to training.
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

from environment.blocked_view import COLLISION_PENALTY
from experiments.adaptive_comms.common import COMM_LEVELS, SharedAdaptiveWorldModel


def binary_auc(labels, scores):
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not positives or not negatives:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    positive_rank_sum = ranks[labels].sum()
    return float(
        (positive_rank_sum - positives * (positives + 1) / 2)
        / (positives * negatives)
    )


@torch.no_grad()
def evaluate_checkpoint(checkpoint_path, data, device, horizon=5, batch_size=256):
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    val_episodes = set(np.asarray(checkpoint["validation_episode_ids"]).tolist())
    val_rows = np.flatnonzero(np.isin(data["episode"], list(val_episodes)))
    if not len(val_rows):
        raise ValueError(f"No validation rows matched for {checkpoint_path}")

    model = SharedAdaptiveWorldModel(
        checkpoint["latent_dim"], checkpoint["hidden_dim"]
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    # One-step estimates are evaluated on each held-out transition using the
    # actual DQN-recorded current observation/message/action. Crash labels are
    # explicitly built over the next 5 actual transitions within that episode.
    obs_sse, reward_sse, count = 0.0, 0.0, 0
    crash_logits, crash_labels = [], []
    by_level = {
        level: {"obs_sse": 0.0, "reward_sse": 0.0, "n": 0, "logits": [], "labels": []}
        for level in COMM_LEVELS
    }

    for start in range(0, len(val_rows), batch_size):
        rows = val_rows[start : start + batch_size]
        obs = torch.as_tensor(data["model_obs"][rows].reshape(len(rows), -1), device=device)
        actions = torch.as_tensor(data["action"][rows], dtype=torch.long, device=device)
        level_ids = torch.as_tensor(
            [COMM_LEVELS.index(str(x)) for x in data["communication_level"][rows]],
            dtype=torch.long,
            device=device,
        )
        messages = torch.as_tensor(data["message"][rows], dtype=torch.float32, device=device)
        requests = torch.as_tensor(
            data["request"][rows].astype(np.float32), device=device
        )
        z = model.encode(obs)
        z_next, reward_pred, crash_logit = model.step(
            z, actions, level_ids, messages, requests
        )
        obs_pred = model.decode(z_next)
        obs_true = torch.as_tensor(
            data["next_obs"][rows].reshape(len(rows), -1), device=device
        )
        ordinary_reward = (
            torch.as_tensor(data["reward"][rows], dtype=torch.float32, device=device)
            - COLLISION_PENALTY
            * torch.as_tensor(data["crashed"][rows].astype(np.float32), device=device)
        )
        obs_error = ((obs_pred - obs_true) ** 2).mean(dim=1)
        reward_error = (reward_pred - ordinary_reward) ** 2
        logits_np = crash_logit.cpu().numpy()

        labels = []
        for row in rows:
            episode = data["episode"][row]
            start_index = data["step"][row]
            future = np.flatnonzero(
                (data["episode"] == episode)
                & (data["step"] >= start_index)
                & (data["step"] < start_index + horizon)
            )
            labels.append(bool(data["crashed"][future].any()))
        labels_np = np.asarray(labels, dtype=bool)

        obs_error_np = obs_error.cpu().numpy()
        reward_error_np = reward_error.cpu().numpy()
        obs_sse += float(obs_error_np.sum())
        reward_sse += float(reward_error_np.sum())
        count += len(rows)
        crash_logits.extend(logits_np.tolist())
        crash_labels.extend(labels_np.tolist())

        for i, row in enumerate(rows):
            level = str(data["communication_level"][row])
            entry = by_level[level]
            entry["obs_sse"] += float(obs_error_np[i])
            entry["reward_sse"] += float(reward_error_np[i])
            entry["n"] += 1
            entry["logits"].append(float(logits_np[i]))
            entry["labels"].append(bool(labels_np[i]))

    labels = np.asarray(crash_labels, dtype=bool)
    scores = np.asarray(crash_logits, dtype=float)
    auc = binary_auc(labels, scores)
    metrics = {
        "validation_episodes": len(val_episodes),
        "transitions": count,
        "obs_mse": obs_sse / count,
        "ordinary_reward_mse": reward_sse / count,
        "crash5_auc": auc,
        "crash5_prevalence": float(labels.mean()),
    }
    return metrics, by_level


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/adaptive_joint_dqn_world_model_data.npz"),
    )
    parser.add_argument(
        "--first-step",
        type=Path,
        default=Path("models/adaptive_world_model_joint_dqn_first_step_crash5.pt"),
    )
    parser.add_argument(
        "--throughout",
        type=Path,
        default=Path("models/adaptive_world_model_joint_dqn_throughout_crash5.pt"),
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    data_path = args.data if args.data.is_absolute() else ROOT / args.data
    with np.load(data_path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    order = np.lexsort((data["step"], data["episode"]))
    n = len(data["action"])
    data = {
        key: (value[order] if value.ndim > 0 and len(value) == n else value)
        for key, value in data.items()
    }
    device = torch.device(args.device)

    all_results = {}
    for label, path in (("first_step", args.first_step), ("throughout", args.throughout)):
        checkpoint_path = path if path.is_absolute() else ROOT / path
        metrics, by_level = evaluate_checkpoint(
            checkpoint_path, data, device, batch_size=args.batch_size
        )
        all_results[label] = metrics
        print(f"\n{label} held-out metrics")
        for key, value in metrics.items():
            print(f"  {key}: {value:.6f}" if isinstance(value, float) else f"  {key}: {value}")
        print("  by communication level:")
        for level, entry in by_level.items():
            if not entry["n"]:
                continue
            level_labels = np.asarray(entry["labels"], dtype=bool)
            level_auc = (
                binary_auc(level_labels, np.asarray(entry["logits"]))
            )
            print(
                f"    {level:10s} n={entry['n']:4d} "
                f"obs_mse={entry['obs_sse']/entry['n']:.6f} "
                f"reward_mse={entry['reward_sse']/entry['n']:.6f} "
                f"crash5_auc={level_auc:.4f}"
            )

    print("\nComparison (throughout minus first-step):")
    for key in ("obs_mse", "ordinary_reward_mse", "crash5_auc"):
        print(
            f"  {key}: "
            f"{all_results['throughout'][key] - all_results['first_step'][key]:+.6f}"
        )


if __name__ == "__main__":
    main()
