"""Train a clean adaptive world model from saved transition datasets.

The model predicts the immediate next observation, ordinary reward, and
immediate crash probability. A crash-within-five metric is reported separately;
it is never used as the per-step crash probability in MPC.

By default this uses the original behavior-policy datasets and the DQN-collected
dataset, splitting whole episodes across train/validation. DQN rows use the
recorded first-step message schedule. Original datasets have no recorded requests,
so they use no-message inputs unless ``--synthetic-original-messages`` is given.

Run:
    uv run python -m experiments.adaptive_comms.train_clean_world_model \
        --epochs 30 --schedule first_step
    uv run python -m experiments.adaptive_comms.train_clean_world_model \
        --epochs 30 --schedule throughout --checkpoint models/clean_throughout.pt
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

from experiments.adaptive_comms.common import (
    COMM_LEVELS,
    SharedAdaptiveWorldModel,
    decode_request,
    make_request_message,
)
from environment.blocked_view import COLLISION_PENALTY


def _episode_arrays(path: Path, source_index: int):
    with np.load(path, allow_pickle=False) as archive:
        raw = {key: archive[key] for key in archive.files}
    n = len(raw["action"])
    required = {
        "obs", "full_obs", "next_obs", "next_full_obs", "action", "reward",
        "crashed", "episode",
    }
    missing = required - raw.keys()
    if missing:
        raise ValueError(f"{path} missing fields: {sorted(missing)}")

    driver = raw.get("driver", np.full(n, "unknown", dtype="U16")).astype(str)
    done = raw.get(
        "done",
        np.logical_or(raw.get("terminated", np.zeros(n, dtype=bool)), raw["crashed"]),
    ).astype(bool)
    done = done | raw.get("truncated", np.zeros(n, dtype=bool)).astype(bool)

    if "step" in raw:
        step = raw["step"].astype(np.int64)
        keys = np.asarray(
            [f"{source_index}:{d}:{e}" for d, e in zip(driver, raw["episode"])]
        )
    else:
        # Older collector files lack explicit steps and can repeat episode IDs
        # across chunks. Reconstruct contiguous episode runs using terminal
        # flags; each end flag closes a run even when adjacent IDs repeat.
        step = np.zeros(n, dtype=np.int64)
        keys = np.empty(n, dtype="U64")
        episode_run = -1
        current_step = 0
        previous_driver = None
        for i in range(n):
            if i == 0 or driver[i] != previous_driver or (i > 0 and done[i - 1]):
                episode_run += 1
                current_step = 0
            keys[i] = f"{source_index}:{driver[i]}:run{episode_run}"
            step[i] = current_step
            current_step += 1
            previous_driver = driver[i]
    # Normalize policy metadata and create a common communication schema.
    if "request" in raw:
        request = raw["request"].astype(np.int64).copy()
        allowed = raw.get("request_allowed", np.ones(n, dtype=bool)).astype(bool)
        request[~allowed] = 0
        levels = raw.get("communication_level", None)
        neighbors = raw.get("neighbor", None)
        if levels is None or neighbors is None:
            raise ValueError(f"{path} has requests but no level/neighbor metadata")
    else:
        request = np.zeros(n, dtype=np.int64)
        levels = np.full(n, "none", dtype="U10")
        neighbors = np.full(n, "none", dtype="U4")

    result = {
        "obs": raw["obs"].astype(np.float32),
        "full_obs": raw["full_obs"].astype(np.float32),
        "next_obs": raw["next_obs"].astype(np.float32),
        "next_full_obs": raw["next_full_obs"].astype(np.float32),
        "action": raw["action"].astype(np.int64),
        "reward": raw["reward"].astype(np.float32),
        "crashed": raw["crashed"].astype(bool),
        "episode_key": keys,
        "step": step,
        "done": done,
        "request": request,
        "level": np.asarray(levels).astype("U10"),
        "neighbor": np.asarray(neighbors).astype("U4"),
        "has_recorded_messages": np.full(
            n, "request" in raw, dtype=bool
        ),
        "source_name": np.full(n, path.stem, dtype="U64"),
    }
    if "message" in raw:
        result["recorded_message"] = raw["message"].astype(np.float32)
    return result


def load_data(data_paths):
    parts = [_episode_arrays(path, i) for i, path in enumerate(data_paths)]
    all_keys = set.intersection(*(set(part) for part in parts))
    data = {
        key: np.concatenate([part[key] for part in parts], axis=0)
        for key in all_keys
    }
    order = np.lexsort((data["step"], data["episode_key"]))
    data = {key: value[order] for key, value in data.items()}

    for episode_key in np.unique(data["episode_key"]):
        rows = np.flatnonzero(data["episode_key"] == episode_key)
        if not np.array_equal(data["step"][rows], np.arange(len(rows))):
            raise ValueError(
                f"Episode ordering/step reconstruction invalid for {episode_key}"
            )
        if data["done"][rows[:-1]].any():
            raise ValueError(f"Episode {episode_key} has an early terminal flag")
    return data


def make_episode_split(episode_keys, val_fraction, seed):
    unique = np.unique(episode_keys)
    if len(unique) < 2:
        raise ValueError("At least two episodes are required for held-out validation.")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique)
    n_val = max(1, min(len(unique) - 1, round(len(unique) * val_fraction)))
    val_keys = set(shuffled[:n_val].tolist())
    train_starts, val_starts = [], []
    for key in unique:
        rows = np.flatnonzero(episode_keys == key)
        (val_starts if key in val_keys else train_starts).extend(rows.tolist())
    return np.asarray(train_starts), np.asarray(val_starts)


def make_windows(data, starts, horizon):
    windows, valid = [], []
    n = len(data["action"])
    for start in starts:
        key = data["episode_key"][start]
        rows = []
        for offset in range(horizon):
            row = start + offset
            if row >= n or data["episode_key"][row] != key:
                break
            rows.append(row)
        if not rows:
            raise AssertionError("Every window must contain its starting transition.")
        windows.append(rows + [rows[-1]] * (horizon - len(rows)))
        valid.append([1.0] * len(rows) + [0.0] * (horizon - len(rows)))
    return np.asarray(windows, dtype=np.int64), np.asarray(valid, dtype=np.float32)


def build_next_model_obs(data, level_ids, requests):
    """Reconstruct next input representation for cooperative kinematic messages.

    The world model decoder target is always the environment's next blocked
    observation. Kinematic messages are fused into the *current* input only;
    they are not retained as part of the next observation.
    """
    # Current inputs are constructed at the requesting state. The decoder
    # predicts the raw next blocked observation (data["next_obs"]), so no
    # request-dependent target is needed.
    return data["next_obs"].reshape(len(data["action"]), -1).astype(np.float32)


def build_message_inputs(data, synthetic_original_messages, seed):
    n = len(data["action"])
    recorded = data.get("recorded_message")
    width = max(
        make_request_message(data["obs"][0], data["full_obs"][0], 0)[0].size,
        recorded.shape[-1] if recorded is not None else 0,
    )
    # The shared model schema uses the max model-message dimension, 362 here.
    from environment.messages import model_message_size

    width = max(width, max(model_message_size(level) for level in COMM_LEVELS))
    messages = np.zeros((n, width), dtype=np.float32)
    levels = np.zeros(n, dtype=np.int64)
    requests = np.zeros(n, dtype=np.float32)

    rng = np.random.default_rng(seed)
    synthetic_requests = np.zeros(n, dtype=np.int64)
    original_rows = ~data["has_recorded_messages"]
    if synthetic_original_messages:
        draw = rng.random(n) >= 0.2
        synthetic_requests[original_rows & draw] = rng.integers(
            1, 9, size=int((original_rows & draw).sum())
        )

    for i in range(n):
        if data["has_recorded_messages"][i]:
            request = int(data["request"][i])
            level = str(data["level"][i])
            neighbor = str(data["neighbor"][i])
            if request == 0:
                level, neighbor = "none", "none"
            payload = data.get("recorded_message")
            if payload is None:
                message, level, _ = make_request_message(
                    data["obs"][i], data["full_obs"][i], request
                )
            else:
                message = payload[i]
            if level not in COMM_LEVELS:
                raise ValueError(f"Unknown recorded communication level {level!r}")
        else:
            request = int(synthetic_requests[i])
            if request:
                level, _ = decode_request(request)
            else:
                level = "none"
            message, level, _ = make_request_message(
                data["obs"][i], data["full_obs"][i], request
            )
        message = np.asarray(message, dtype=np.float32).reshape(-1)
        messages[i, : min(width, len(message))] = message[:width]
        levels[i] = COMM_LEVELS.index(level)
        requests[i] = float(request != 0)
    return messages, levels, requests


def build_crash5_targets(data, horizon=5):
    """Crash-within-H labels plus eligibility (only fully observed futures)."""
    labels = np.zeros(len(data["action"]), dtype=np.float32)
    eligible = np.zeros(len(data["action"]), dtype=np.float32)
    for key in np.unique(data["episode_key"]):
        rows = np.flatnonzero(data["episode_key"] == key)
        crash = data["crashed"][rows]
        for i in range(max(0, len(rows) - horizon + 1)):
            labels[rows[i]] = float(crash[i : i + horizon].any())
            eligible[rows[i]] = 1.0
    return labels, eligible


class SequenceDataset(Dataset):
    def __init__(
        self, data, windows, valid, messages, level_ids, requests,
        crash5_labels, crash5_eligible, schedule,
    ):
        self.data = data
        self.windows = windows
        self.valid = valid
        self.messages = messages
        self.level_ids = level_ids
        self.requests = requests
        self.crash5_labels = crash5_labels
        self.crash5_eligible = crash5_eligible
        self.schedule = schedule
    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        rows = self.windows[index]
        return {
            "obs": torch.from_numpy(self.data["obs"][rows[0]].reshape(-1)),
            "actions": torch.from_numpy(self.data["action"][rows]),
            "rewards": torch.from_numpy(self.data["reward"][rows]),
            "crashed": torch.from_numpy(self.data["crashed"][rows].astype(np.float32)),
            "next_obs": torch.from_numpy(
                self.data["next_obs"][rows].reshape(len(rows), -1)
            ),
            "messages": torch.from_numpy(self.messages[rows]),
            "level_ids": torch.from_numpy(self.level_ids[rows]),
            "requests": torch.from_numpy(self.requests[rows]),
            "valid": torch.from_numpy(self.valid[index]),
            "crash5_labels": torch.from_numpy(self.crash5_labels[rows]),
            "crash5_valid": torch.from_numpy(self.crash5_eligible[rows]),
            "start_rows": torch.tensor(rows[0], dtype=torch.long),
        }


def move_batch(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


def run_epoch(
    model, loader, device, horizon, schedule, optimizer=None, crash5_targets=None
):
    training = optimizer is not None
    model.train(training)
    sums = {"total": 0.0, "obs": 0.0, "reward": 0.0, "crash1": 0.0, "crash5": 0.0}
    count = 0
    all_crash1_labels, all_crash1_scores = [], []
    all_crash5_labels, all_crash5_scores = [], []

    for batch in loader:
        batch = move_batch(batch, device)
        z = model.encode(batch["obs"])
        obs_sum = reward_sum = crash1_sum = crash5_sum = torch.zeros((), device=device)
        crash5_count = torch.zeros((), device=device)
        valid = batch["valid"]

        for t in range(horizon):
            message = batch["messages"][:, t]
            level_ids = batch["level_ids"][:, t]
            requests = batch["requests"][:, t]
            if schedule == "first_step" and t > 0:
                message = torch.zeros_like(message)
                level_ids = torch.zeros_like(level_ids)
                requests = torch.zeros_like(requests)

            z, reward_pred, crash_logit = model.step(
                z, batch["actions"][:, t], level_ids, message, requests
            )
            mask = valid[:, t]
            denom = mask.sum().clamp_min(1.0)
            obs_error = ((model.decode(z) - batch["next_obs"][:, t]) ** 2).mean(-1)
            ordinary_reward = batch["rewards"][:, t] - (
                COLLISION_PENALTY * batch["crashed"][:, t]
            )
            reward_error = (reward_pred - ordinary_reward) ** 2
            immediate_loss = F.binary_cross_entropy_with_logits(
                crash_logit,
                batch["crashed"][:, t],
                reduction="none",
            )
            crash5_mask = batch["crash5_valid"][:, t] * mask
            crash5_label = batch["crash5_labels"][:, t]
            crash5_loss = F.binary_cross_entropy_with_logits(
                crash_logit, crash5_label, reduction="none"
            )

            obs_sum = obs_sum + (obs_error * mask).sum() / denom
            reward_sum = reward_sum + (reward_error * mask).sum() / denom
            crash1_sum = crash1_sum + (immediate_loss * mask).sum() / denom
            crash5_sum = crash5_sum + (crash5_loss * crash5_mask).sum()
            crash5_count = crash5_count + crash5_mask.sum()

            if not training and t == 0:
                all_crash1_labels.extend(
                    batch["crashed"][:, t][mask.bool()].detach().cpu().tolist()
                )
                all_crash1_scores.extend(
                    torch.sigmoid(crash_logit)[mask.bool()].detach().cpu().tolist()
                )
                eligible = crash5_mask.bool()
                if eligible.any():
                    if crash5_targets is None:
                        raise ValueError("Full-episode crash5 targets are required for validation.")
                    all_crash5_labels.extend(
                        crash5_targets[batch["start_rows"][eligible]].detach().cpu().tolist()
                    )
                    all_crash5_scores.extend(
                        torch.sigmoid(crash_logit)[eligible].detach().cpu().tolist()
                    )

        obs_loss = obs_sum / horizon
        reward_loss = reward_sum / horizon
        crash1_loss = crash1_sum / horizon
        crash5_loss = crash5_sum / crash5_count.clamp_min(1.0)
        total_loss = obs_loss + reward_loss + crash1_loss
        if training:
            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        batch_size = len(batch["obs"])
        count += batch_size
        for name, value in (
            ("obs", obs_loss),
            ("reward", reward_loss),
            ("crash1", crash1_loss),
            ("crash5", crash5_loss),
            ("total", total_loss),
        ):
            sums[name] += float(value.detach()) * batch_size

    metrics = {key: value / max(count, 1) for key, value in sums.items()}
    if not training:
        metrics["crash1_brier"] = float(
            np.mean(
                (np.asarray(all_crash1_scores) - np.asarray(all_crash1_labels)) ** 2
            )
        )
        metrics["crash5_brier"] = float(
            np.mean(
                (np.asarray(all_crash5_scores) - np.asarray(all_crash5_labels)) ** 2
            )
        ) if all_crash5_labels else float("nan")
        metrics["crash5_samples"] = len(all_crash5_labels)
        metrics["crash1_auc"] = binary_auc(all_crash1_labels, all_crash1_scores)
        metrics["crash5_auc"] = binary_auc(all_crash5_labels, all_crash5_scores)
    return metrics


def binary_auc(labels, scores):
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i + 1
        while j < len(scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--data",
        type=Path,
        nargs="*",
        help="Explicit NPZs; default uses original world_model_data*.npz and the DQN-collected file.",
    )
    parser.add_argument("--schedule", choices=("first_step", "throughout"), default="first_step")
    parser.add_argument("--synthetic-original-messages", action="store_true")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()
    if args.horizon != 5:
        parser.error("This trainer uses five-step sequences and a fixed crash5 diagnostic.")

    if args.data:
        paths = [path if path.is_absolute() else ROOT / path for path in args.data]
    else:
        paths = sorted(args.data_dir.glob("world_model_data*.npz"))
        dqn_data = args.data_dir / "adaptive_joint_dqn_world_model_data.npz"
        if dqn_data.exists():
            paths.append(dqn_data)
    if not paths:
        parser.error("No dataset NPZs found.")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data = load_data(paths)
    messages, level_ids, requests = build_message_inputs(
        data, args.synthetic_original_messages, args.seed + 1
    )
    crash5_labels, crash5_eligible = build_crash5_targets(data, horizon=5)
    train_starts, val_starts = make_episode_split(
        data["episode_key"], args.val_fraction, args.seed
    )
    train_windows, train_valid = make_windows(data, train_starts, args.horizon)
    val_windows, val_valid = make_windows(data, val_starts, args.horizon)
    train_loader = DataLoader(
        SequenceDataset(
            data, train_windows, train_valid, messages, level_ids, requests,
            crash5_labels, crash5_eligible, args.schedule
        ),
        batch_size=args.batch_size, shuffle=True,
    )
    val_loader = DataLoader(
        SequenceDataset(
            data, val_windows, val_valid, messages, level_ids, requests,
            crash5_labels, crash5_eligible, args.schedule
        ),
        batch_size=args.batch_size, shuffle=False,
    )

    device = torch.device(args.device)
    model = SharedAdaptiveWorldModel(args.latent_dim, args.hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    if args.checkpoint is None:
        checkpoint = ROOT / f"models/adaptive_world_model_clean_{args.schedule}_crash1.pt"
    else:
        checkpoint = args.checkpoint if args.checkpoint.is_absolute() else ROOT / args.checkpoint
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    print(
        f"Datasets: {', '.join(path.name for path in paths)}\n"
        f"Transitions={len(data['action'])}, episodes={len(np.unique(data['episode_key']))}, "
        f"train episodes={len(np.unique(data['episode_key'][train_starts]))}, "
        f"validation episodes={len(np.unique(data['episode_key'][val_starts]))}\n"
        f"schedule={args.schedule}; immediate-crash training; exact crash5 diagnostics masked "
        "when fewer than five transitions remain."
    )

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model, train_loader, device, args.horizon, args.schedule, optimizer
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            device,
            args.horizon,
            args.schedule,
            crash5_targets=torch.from_numpy(crash5_labels).to(device),
        )
        print(
            f"epoch {epoch:02d}/{args.epochs}: "
            f"train obs={train_metrics['obs']:.5f} reward={train_metrics['reward']:.5f} "
            f"crash1={train_metrics['crash1']:.5f}; "
            f"val obs={val_metrics['obs']:.5f} reward={val_metrics['reward']:.5f} "
            f"crash1={val_metrics['crash1']:.5f} Brier1={val_metrics['crash1_brier']:.5f} "
            f"AUC1={val_metrics['crash1_auc']:.4f}; "
            f"crash5-Brier={val_metrics['crash5_brier']:.5f} "
            f"AUC5={val_metrics['crash5_auc']:.4f} "
            f"(n={val_metrics['crash5_samples']})"
        )
        if val_metrics["total"] < best_val:
            best_val = val_metrics["total"]
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "latent_dim": args.latent_dim,
                    "hidden_dim": args.hidden_dim,
                    "message_schema": {
                        "levels": list(COMM_LEVELS),
                        "payload_size": model.message_dim,
                    },
                    "schedule_mode": args.schedule,
                    "crash_target": "immediate next-transition crash",
                    "data_files": [str(path) for path in paths],
                    "train_episode_keys": np.unique(data["episode_key"][train_starts]),
                    "validation_episode_keys": np.unique(data["episode_key"][val_starts]),
                    "best_val_loss": best_val,
                    "epoch": epoch,
                    "args": vars(args),
                },
                checkpoint,
            )
    print(f"Saved best-validation immediate-crash model to {checkpoint}")


if __name__ == "__main__":
    main()
