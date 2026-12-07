"""Run held-out validations for the clean immediate-crash world model.

Checks:
  * next-observation and ordinary-reward prediction errors;
  * immediate-crash discrimination, Brier score, and calibration;
  * exact crash-within-five discrimination/calibration where five transitions
    are available in the same episode;
  * safety-relevant vs distant states;
  * predicted five-step reward/progress versus realized logged outcomes.

Uses the validation episode IDs saved in the checkpoint. No training occurs.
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

from agent.connected_agent import can_request
from environment.blocked_view import COLLISION_PENALTY
from experiments.adaptive_comms.common import (
    COMM_LEVELS,
    SharedAdaptiveWorldModel,
)


def auc(labels, scores):
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=float)
    i = 0
    while i < len(scores):
        j = i + 1
        while j < len(scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def calibration_table(labels, probabilities, bins=10):
    labels = np.asarray(labels, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    for i in range(bins):
        mask = (probabilities >= edges[i]) & (
            probabilities <= edges[i + 1]
            if i == bins - 1
            else probabilities < edges[i + 1]
        )
        if mask.any():
            rows.append(
                {
                    "bin_low": edges[i],
                    "bin_high": edges[i + 1],
                    "n": int(mask.sum()),
                    "mean_predicted": float(probabilities[mask].mean()),
                    "observed_rate": float(labels[mask].mean()),
                }
            )
    return pd.DataFrame(rows)


def load_data(path):
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    n = len(data["action"])
    data["episode_key"] = np.asarray(
        [f"0:unknown:{episode}" for episode in data["episode"]]
    )
    order = np.lexsort((data["step"], data["episode"]))
    data = {
        key: (value[order] if value.ndim > 0 and len(value) == n else value)
        for key, value in data.items()
    }
    return data


@torch.no_grad()
def evaluate(checkpoint_path, data, device, batch_size):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    validation_keys = checkpoint.get(
        "validation_episode_keys", checkpoint.get("validation_episode_ids")
    )
    if validation_keys is None:
        raise ValueError("Checkpoint does not contain held-out episode identifiers.")
    val_episodes = set(np.asarray(validation_keys).tolist())
    if "episode_key" in data:
        episode_keys = data["episode_key"]
    else:
        episode_keys = data["episode"].astype(str)
    val_rows = np.flatnonzero(np.isin(episode_keys, list(val_episodes)))
    if not len(val_rows):
        raise ValueError("No matching validation transitions in provided dataset.")

    model = SharedAdaptiveWorldModel(
        checkpoint["latent_dim"], checkpoint["hidden_dim"]
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    records = []
    for start in range(0, len(val_rows), batch_size):
        rows = val_rows[start : start + batch_size]
        model_obs = torch.as_tensor(
            data["model_obs"][rows].reshape(len(rows), -1),
            dtype=torch.float32,
            device=device,
        )
        actions = torch.as_tensor(
            data["action"][rows], dtype=torch.long, device=device
        )
        levels = torch.as_tensor(
            [COMM_LEVELS.index(str(level)) for level in data["communication_level"][rows]],
            dtype=torch.long,
            device=device,
        )
        messages = torch.as_tensor(
            data["message"][rows], dtype=torch.float32, device=device
        )
        requests = torch.as_tensor(
            data["request"][rows].astype(np.float32), device=device
        )
        latent = model.encode(model_obs)
        next_latent, reward_pred, crash_logit = model.step(
            latent, actions, levels, messages, requests
        )
        obs_pred = model.decode(next_latent).cpu().numpy()
        obs_true = data["next_obs"][rows].reshape(len(rows), -1)
        ordinary_reward = (
            data["reward"][rows].astype(np.float32)
            - COLLISION_PENALTY * data["crashed"][rows].astype(np.float32)
        )
        raw_reward = data["reward"][rows].astype(np.float32)
        immediate_probability = torch.sigmoid(crash_logit).cpu().numpy()
        for j, row in enumerate(rows):
            ep_rows = np.flatnonzero(data["episode"] == data["episode"][row])
            ep_last_step = int(data["step"][ep_rows[-1]])
            start_step = int(data["step"][row])
            future_rows = ep_rows[
                (data["step"][ep_rows] >= start_step)
                & (data["step"][ep_rows] < start_step + 5)
            ]
            crash5_valid = len(future_rows) == 5
            crash5_label = bool(data["crashed"][future_rows].any()) if crash5_valid else np.nan
            future_end = min(start_step + 5, ep_last_step + 1)
            realized_rows = ep_rows[
                (data["step"][ep_rows] >= start_step)
                & (data["step"][ep_rows] < future_end)
            ]
            realized_ordinary_return = float(
                np.sum(
                    data["reward"][realized_rows]
                    - COLLISION_PENALTY * data["crashed"][realized_rows]
                )
            )
            records.append(
                {
                    "row": int(row),
                    "episode": int(data["episode"][row]),
                    "step": start_step,
                    "immediate_crash_label": bool(data["crashed"][row]),
                    "immediate_crash_probability": float(immediate_probability[j]),
                    "crash5_valid": crash5_valid,
                    "crash5_label": crash5_label,
                    "obs_mse": float(np.mean((obs_pred[j] - obs_true[j]) ** 2)),
                    "ordinary_reward_squared_error": float(
                        (float(reward_pred[j].item()) - float(ordinary_reward[j])) ** 2
                    ),
                    "raw_reward_squared_error": float(
                        (float(reward_pred[j].item()) - float(raw_reward[j])) ** 2
                    ),
                    "predicted_ordinary_reward": float(reward_pred[j].item()),
                    "true_ordinary_reward": float(ordinary_reward[j]),
                    "true_raw_reward": float(raw_reward[j]),
                    "realized_ordinary_return_next5": realized_ordinary_return,
                    "ego_y_m": float(data["obs"][row][0][2] * 100.0),
                    "request_allowed": bool(can_request(data["obs"][row])),
                    "near_intersection": abs(float(data["obs"][row][0][2])) < 0.25,
                    "communication_level": str(data["communication_level"][row]),
                }
            )
    return pd.DataFrame(records), checkpoint


def summarize(frame):
    print(f"Held-out rows: {len(frame)}; episodes: {frame['episode'].nunique()}")
    immediate_labels = frame["immediate_crash_label"].to_numpy(dtype=bool)
    immediate_probs = frame["immediate_crash_probability"].to_numpy(dtype=float)
    print(
        f"Immediate crash: prevalence={immediate_labels.mean():.4f}, "
        f"AUC={auc(immediate_labels, immediate_probs):.4f}, "
        f"Brier={np.mean((immediate_probs-immediate_labels)**2):.5f}"
    )
    crash5 = frame[frame["crash5_valid"]].copy()
    if not crash5.empty:
        y5 = crash5["crash5_label"].to_numpy(dtype=bool)
        p5 = crash5["immediate_crash_probability"].to_numpy(dtype=float)
        print(
            f"Crash within 5 (fully observed only): n={len(crash5)}, "
            f"prevalence={y5.mean():.4f}, AUC={auc(y5, p5):.4f}, "
            f"Brier={np.mean((p5-y5)**2):.5f}"
        )
    print(
        f"Next-observation MSE={frame['obs_mse'].mean():.6f}; "
        f"ordinary reward MSE={frame['ordinary_reward_squared_error'].mean():.5f}; "
        f"raw reward MSE={frame['raw_reward_squared_error'].mean():.5f}"
    )
    print("\nReward-error split by realized immediate crash:")
    print(
        frame.groupby("immediate_crash_label")[
            [
                "ordinary_reward_squared_error",
                "raw_reward_squared_error",
                "predicted_ordinary_reward",
                "true_ordinary_reward",
                "true_raw_reward",
            ]
        ]
        .agg(["count", "mean"])
        .to_string(float_format=lambda value: f"{value:.4f}")
    )

    print("\nCalibration by immediate crash probability:")
    print(calibration_table(immediate_labels, immediate_probs).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    for name, mask in (
        ("near_intersection", frame["near_intersection"]),
        ("approach/request-eligible", frame["request_allowed"]),
    ):
        subset = frame[mask]
        if len(subset):
            y = subset["immediate_crash_label"].to_numpy(dtype=bool)
            p = subset["immediate_crash_probability"].to_numpy(dtype=float)
            print(
                f"\n{name}: n={len(subset)}, crash prevalence={y.mean():.4f}, "
                f"AUC={auc(y,p):.4f}, Brier={np.mean((p-y)**2):.5f}, "
                f"obs_MSE={subset['obs_mse'].mean():.6f}, "
                f"reward_MSE={subset['ordinary_reward_squared_error'].mean():.5f}"
            )

    frame = frame.copy()
    frame["distance_band"] = pd.cut(
        frame["ego_y_m"].abs(),
        bins=[0, 11, 16, 25, 40, 100, np.inf],
        labels=["inside_box", "11-16m", "16-25m", "25-40m", "40-100m", ">100m"],
        include_lowest=True,
    )
    print("\nOrdinary reward errors by ego distance from intersection:")
    print(
        frame.groupby("distance_band", observed=False)[
            ["ordinary_reward_squared_error", "obs_mse", "immediate_crash_label"]
        ]
        .agg(["count", "mean"])
        .to_string(float_format=lambda value: f"{value:.4f}")
    )

    # This is descriptive only: reward prediction uses one-step output while
    # realized return accumulates up to five logged transitions.
    corr = frame[
        ["predicted_ordinary_reward", "realized_ordinary_return_next5"]
    ].corr().iloc[0, 1]
    print(f"\nPredicted one-step reward vs realized next-5 ordinary return correlation: {corr:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/adaptive_joint_dqn_world_model_data.npz"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/adaptive_world_model_clean_dqn_first_step_immediate_crash.pt"),
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/clean_world_model_validation_rows.csv"),
    )
    args = parser.parse_args()
    data_path = args.data if args.data.is_absolute() else ROOT / args.data
    checkpoint = args.checkpoint if args.checkpoint.is_absolute() else ROOT / args.checkpoint
    output = args.output if args.output.is_absolute() else ROOT / args.output
    data = load_data(data_path)
    frame, _ = evaluate(checkpoint, data, torch.device(args.device), args.batch_size)
    summarize(frame)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(f"\nSaved per-transition validation rows to {output}")


if __name__ == "__main__":
    main()
