"""
Evaluate a trained kinematics-only world model.

Reports:
  - 1-step next-observation errors (overall and split by ego / present / hidden rows)
  - reward errors: MSE, RMSE, MAE, median AE, and simple baselines
  - collision precision / recall / F1 / accuracy / AUROC (decomposition checkpoints)
  - autoregressive rollout error vs horizon for state and reward
  - per-horizon collision precision / recall / F1

Works with both the new decomposition checkpoints and older checkpoints that
only predicted next state + scalar reward.

Run from the repo root:
    uv run python scripts/evaluate_world_model_kinematics.py \\
        --checkpoint models/world_model_kinematics_decomp_mixed_10000.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

import wm_core as wm


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a kinematics-only world model.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Checkpoint path. Defaults to the newest models/world_model_kinematics*.pt.",
    )
    parser.add_argument("--data", type=Path, default=None, help="Path to transitions .npz file.")
    parser.add_argument("--mode", choices=["masked", "full", "mixed"], default="mixed")
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--num-rollout-segments", type=int, default=128)
    parser.add_argument("--hide-distance", type=float, default=11.0)
    parser.add_argument(
        "--collision-threshold",
        type=float,
        default=None,
        help=(
            "Probability threshold for collision precision/recall/F1. "
            "Defaults to the best 1-step F1 threshold on the validation split, "
            "because the collision head is trained with a class weight."
        ),
    )
    parser.add_argument("--out-dir", type=Path, default=wm.REPO_ROOT / "models/eval_kinematics")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Model loading (legacy + decomposition)
# ---------------------------------------------------------------------------
def load_model(ckpt: dict, device: torch.device) -> tuple[torch.nn.Module, bool]:
    cfg = ckpt["model_config"]
    state = ckpt["model_state_dict"]
    has_decomposition = bool(cfg.get("has_decomposition")) or any(
        key.startswith("collision_head") for key in state
    )

    if has_decomposition:
        model = wm.WorldModelDecomp(
            obs_dim=int(cfg["obs_dim"]),
            num_actions=int(cfg.get("num_actions", wm.NUM_ACTIONS)),
            hidden_dim=int(cfg["hidden_dim"]),
            hidden_layers=int(cfg["hidden_layers"]),
            reward_hidden_dim=cfg.get("reward_hidden_dim"),
            reward_hidden_layers=cfg.get("reward_hidden_layers"),
        ).to(device)
    else:
        model = wm.LegacyWorldModel(
            obs_dim=int(cfg["obs_dim"]),
            num_actions=int(cfg.get("num_actions", wm.NUM_ACTIONS)),
            hidden_dim=int(cfg["hidden_dim"]),
            hidden_layers=int(cfg["hidden_layers"]),
        ).to(device)

    model.load_state_dict(state)
    model.eval()
    return model, has_decomposition


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------
def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b) ** 2))


def binary_metrics(prob: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, float]:
    prob = np.asarray(prob, dtype=np.float64)
    labels = np.asarray(labels) > 0.5
    pred = prob >= threshold
    tp = np.sum(pred & labels)
    fp = np.sum(pred & ~labels)
    fn = np.sum(~pred & labels)
    tn = np.sum(~pred & ~labels)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / max(len(labels), 1)
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
    }


def roc_auc(prob: np.ndarray, labels: np.ndarray) -> float:
    labels = np.asarray(labels) > 0.5
    pos = np.asarray(prob)[labels]
    neg = np.asarray(prob)[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    greater = float(np.mean(pos[:, None] > neg[None, :]))
    ties = float(np.mean(pos[:, None] == neg[None, :]))
    return greater + 0.5 * ties


def best_f1_threshold(prob: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.02, 0.98, 49):
        f1 = binary_metrics(prob, labels, float(t))["f1"]
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t, best_f1


def unweight_collision_prob(prob: np.ndarray, pos_weight: float) -> np.ndarray:
    """Undo the BCE class weighting so probabilities are calibrated again.

    Training the collision head with `pos_weight` makes the network over-predict
    rare collisions. The weighted optimum approximates
    ``p_w = w*p / (w*p + (1-p))``; inverting that recovers an unweighted ``p``
    which is what belongs in a reward reconstruction.
    """
    w = max(float(pos_weight), 1.0)
    p = np.clip(np.asarray(prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return (p / (w * (1.0 - p) + p)).astype(np.float32)


def state_breakdown(pred: np.ndarray, true: np.ndarray, current: np.ndarray) -> dict[str, dict]:
    """Split next-state MSE by ego / present non-ego / hidden rows."""
    presence = true[:, :, 0] > 0
    ego = np.zeros_like(presence)
    ego[:, 0] = True
    hidden = presence & (current[:, :, 0] == 0)
    groups = {
        "ego": ego,
        "present_non_ego": presence & ~ego,
        "hidden": hidden,
    }
    out: dict[str, dict] = {}
    for name, mask in groups.items():
        if mask.sum() == 0:
            continue
        out[name] = {
            "n": int(mask.sum()),
            "model_mse": float(np.mean((pred[mask] - true[mask]) ** 2)),
            "persistence_mse": float(np.mean((current[mask] - true[mask]) ** 2)),
        }
    return out


def sample_segments(
    episodes: np.ndarray,
    val_idx: np.ndarray,
    num_segments: int,
    seed: int,
) -> list[int]:
    """Sample rollout start rows from the validation transitions.

    We do *not* require the whole horizon to fit inside an episode. The rollout
    stops when it reaches an episode boundary, which lets rollouts that start
    near the end of an episode include its terminal collision transition. If we
    required fully contiguous segments, collisions (which always end an episode)
    could never appear in a rollout and per-horizon collision recall would be
    identically zero.
    """
    rng = np.random.default_rng(seed)
    starts = np.asarray(val_idx, dtype=np.int64)
    starts = starts[starts < len(episodes)]
    if len(starts) == 0:
        raise ValueError("No validation transitions available for rollouts.")
    picks = rng.choice(starts, size=min(num_segments, len(starts)), replace=False)
    return [int(i) for i in picks]


# ---------------------------------------------------------------------------
# Rollout
# ---------------------------------------------------------------------------
@torch.no_grad()
def rollout(
    model: torch.nn.Module,
    obs_seen: np.ndarray,
    next_full: np.ndarray,
    rewards: np.ndarray,
    actions: np.ndarray,
    collision_labels: np.ndarray,
    episodes: np.ndarray,
    starts: list[int],
    horizon: int,
    device: torch.device,
    has_decomposition: bool,
    reward_mean_baseline: float,
) -> dict[str, np.ndarray]:
    state_model = np.zeros(horizon)
    state_persist = np.zeros(horizon)
    reward_model = np.zeros(horizon)
    reward_mae = np.zeros(horizon)
    reward_const_mean = np.zeros(horizon)
    reward_const_one = np.zeros(horizon)
    counts = np.zeros(horizon)
    coll_probs: list[list[float]] = [[] for _ in range(horizon)]
    coll_true: list[list[float]] = [[] for _ in range(horizon)]

    for start in starts:
        pred = obs_seen[start].reshape(-1).astype(np.float32)
        persist = obs_seen[start].astype(np.float32)
        ep = episodes[start]

        for k in range(horizon):
            t = start + k  # transition row: state t -> state t+1
            # Stop at the episode boundary so we never recurse through a reset
            # state, but still allow the terminal (collision/arrival) transition.
            if t >= len(episodes) or episodes[t] != ep:
                break
            ob = torch.from_numpy(pred[None, :]).to(device)
            ac = torch.from_numpy(np.array([actions[t]], dtype=np.int64)).to(device)
            out = wm.forward_model(model, ob, ac, has_decomposition)

            next_pred_flat = out["next_obs"].cpu().numpy()[0].astype(np.float32)
            next_pred = next_pred_flat.reshape(next_full.shape[1:])
            target = next_full[t]

            state_model[k] += mse(next_pred, target)
            state_persist[k] += mse(persist, target)

            r = float(out["reward"].item())
            reward_model[k] += (r - float(rewards[t])) ** 2
            reward_mae[k] += abs(r - float(rewards[t]))
            reward_const_mean[k] += (reward_mean_baseline - float(rewards[t])) ** 2
            reward_const_one[k] += (1.0 - float(rewards[t])) ** 2

            if has_decomposition:
                coll_probs[k].append(float(torch.sigmoid(out["collision_logit"]).item()))
                coll_true[k].append(float(collision_labels[t]))

            counts[k] += 1.0
            pred = next_pred_flat

    counts = np.maximum(counts, 1.0)
    result = {
        "state_model": state_model / counts,
        "state_persistence": state_persist / counts,
        "reward_model": reward_model / counts,
        "reward_mae": reward_mae / counts,
        "reward_const_mean": reward_const_mean / counts,
        "reward_const_one": reward_const_one / counts,
    }
    if has_decomposition:
        result["collision_probs"] = coll_probs  # type: ignore[assignment]
        result["collision_true"] = coll_true  # type: ignore[assignment]
    return result


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_loss_curves(history: list[dict], out_path: Path) -> None:
    keys = ["loss", "next_mse", "reward_mse", "reward_huber", "collision_bce", "high_speed_mse", "arrived_bce"]
    keys = [k for k in keys if k in history[0]["train"]]
    epochs = [h["epoch"] for h in history]
    cols = min(3, len(keys))
    rows = int(np.ceil(len(keys) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.2 * rows), squeeze=False)
    titles = {
        "loss": "Total loss",
        "next_mse": "Next-state MSE",
        "reward_mse": "Reward MSE",
        "reward_huber": "Reward Huber",
        "collision_bce": "Collision BCE",
        "high_speed_mse": "High-speed MSE",
        "arrived_bce": "Arrival BCE",
    }
    for ax, key in zip(axes.ravel(), keys):
        ax.plot(epochs, [h["train"][key] for h in history], label="train")
        ax.plot(epochs, [h["val"][key] for h in history], label="val")
        ax.set_xlabel("epoch")
        ax.set_ylabel(titles.get(key, key))
        ax.set_title(titles.get(key, key))
        ax.legend()
    for ax in axes.ravel()[len(keys):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_state_rollout(model_mse: np.ndarray, persist_mse: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    steps = np.arange(1, len(model_mse) + 1)
    ax.plot(steps, model_mse, marker="o", label="world model")
    ax.plot(steps, persist_mse, marker="x", label="persistence baseline")
    ax.set_xlabel("rollout step")
    ax.set_ylabel("mean MSE vs true full kinematics")
    ax.set_title("Autoregressive state rollout error")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_reward_rollout(result: dict[str, np.ndarray], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    steps = np.arange(1, len(result["reward_model"]) + 1)
    ax.plot(steps, result["reward_model"], marker="o", label="world model")
    ax.plot(steps, result["reward_const_mean"], marker="x", label="constant train-mean")
    ax.set_xlabel("rollout step")
    ax.set_ylabel("mean MSE vs true reward")
    ax.set_title("Autoregressive reward rollout error")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_reward_scatter(true: np.ndarray, pred: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(true, pred, s=5, alpha=0.3)
    lims = [float(min(true.min(), pred.min())), float(max(true.max(), pred.max()))]
    ax.plot(lims, lims, "r--", linewidth=1, label="perfect")
    ax.set_xlabel("true reward")
    ax.set_ylabel("predicted reward")
    ax.set_title("Scalar reward prediction")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_collision_metrics(
    prob: np.ndarray,
    labels: np.ndarray,
    per_horizon_f1: np.ndarray,
    threshold: float,
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    thresholds = np.linspace(0.02, 0.98, 49)
    curve = [binary_metrics(prob, labels, float(t)) for t in thresholds]
    ax1.plot(thresholds, [c["precision"] for c in curve], label="precision")
    ax1.plot(thresholds, [c["recall"] for c in curve], label="recall")
    ax1.plot(thresholds, [c["f1"] for c in curve], label="F1")
    ax1.axvline(threshold, color="k", linestyle=":", label=f"threshold={threshold:.2f}")
    ax1.set_xlabel("collision probability threshold")
    ax1.set_ylabel("score")
    ax1.set_title("1-step collision precision / recall / F1")
    ax1.legend()

    steps = np.arange(1, len(per_horizon_f1) + 1)
    ax2.bar(steps, per_horizon_f1)
    ax2.set_xlabel("rollout step")
    ax2.set_ylabel("F1")
    ax2.set_ylim(0, 1)
    ax2.set_title("Collision F1 by rollout horizon")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    wm.set_seed(args.seed)
    device = wm.resolve_device(args.device)

    ckpt_path = (
        args.checkpoint
        if args.checkpoint is not None
        else wm.find_latest_checkpoint(wm.REPO_ROOT / "models", "world_model_kinematics*.pt")
    )
    ckpt_path = ckpt_path if ckpt_path.is_absolute() else (wm.REPO_ROOT / ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    data_path = (
        args.data
        if args.data is not None
        else wm.find_latest_npz(wm.REPO_ROOT / "training_data")
    )
    data_path = data_path if data_path.is_absolute() else (wm.REPO_ROOT / data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    data = dict(np.load(data_path, allow_pickle=False))
    episodes = data["episode"]
    actions = data["action"].astype(np.int64)
    rewards = data["reward"].astype(np.float32)
    next_full = data["next_full_obs_kin"].astype(np.float32)
    reward_targets = wm.extract_reward_targets(data)
    collision_labels = reward_targets["collision"]

    rng = np.random.default_rng(args.seed)
    obs_seen = wm.build_observed_kinematics(data, args.mode, args.hide_distance, rng)
    train_idx, val_idx = wm.split_by_episode(episodes, args.val_frac, args.seed)

    model, has_decomposition = load_model(ckpt, device)
    print(f"Loaded checkpoint: {ckpt_path}")
    print(f"  type: {ckpt['model_config'].get('type', 'unknown')} | decomposition={has_decomposition}")
    print(f"Loaded data: {data_path} ({len(actions)} transitions)")
    print(f"Device: {device}")
    print(f"Mode: {args.mode} | train={len(train_idx)} val={len(val_idx)}")
    print(
        "Reward decomposition: "
        + ("loaded from data" if "collision" in data else "derived from reward/terminated (old dataset)")
    )

    # ---- 1-step -----------------------------------------------------------
    preds = wm.predict(model, obs_seen[val_idx], actions[val_idx], device, has_decomposition)
    kin_shape = next_full.shape[1:]
    next_pred = preds["next_obs"].reshape(-1, *kin_shape)
    next_true = next_full[val_idx]
    current_obs = obs_seen[val_idx]

    model_next_mse = mse(next_pred, next_true)
    persist_next_mse = mse(current_obs, next_true)
    breakdown = state_breakdown(next_pred, next_true, current_obs)

    target_reward = rewards[val_idx]
    pred_reward = preds["reward"]
    train_mean = float(rewards[train_idx].mean())
    reward_err = pred_reward - target_reward

    print("\n1-step validation metrics (lower is better):")
    print(f"  next MSE: model={model_next_mse:.6f}  persistence={persist_next_mse:.6f}")
    print(f"  next RMSE: model={np.sqrt(model_next_mse):.6f}  persistence={np.sqrt(persist_next_mse):.6f}")
    print(f"  reward MSE:  model={mse(pred_reward, target_reward):.4f}  train-mean={mse(np.full_like(target_reward, train_mean), target_reward):.4f}")
    print(f"  reward RMSE: model={np.sqrt(mse(pred_reward, target_reward)):.4f}  train-mean={np.sqrt(mse(np.full_like(target_reward, train_mean), target_reward)):.4f}")
    print(f"  reward MAE:  model={np.mean(np.abs(reward_err)):.4f}  median AE={np.median(np.abs(reward_err)):.4f}")
    print("  next-state breakdown (model vs persistence MSE):")
    for name, group in breakdown.items():
        print(
            f"    {name:16s} n={group['n']:6d} "
            f"model={group['model_mse']:.5f} persistence={group['persistence_mse']:.5f}"
        )

    collision_1step = None
    collision_threshold = 0.5
    if has_decomposition:
        coll_prob = preds["collision_prob"]
        auc = roc_auc(coll_prob, collision_labels[val_idx])
        best_t, best_f1 = best_f1_threshold(coll_prob, collision_labels[val_idx])
        if args.collision_threshold is not None:
            collision_threshold = float(args.collision_threshold)
        else:
            collision_threshold = best_t
        collision_1step = binary_metrics(
            coll_prob, collision_labels[val_idx], collision_threshold
        )
        print("\nCollision prediction (1-step, val):")
        print(f"  threshold used: {collision_threshold:.2f}")
        print(
            f"  at threshold {collision_threshold:.2f}: "
            f"precision={collision_1step['precision']:.3f} recall={collision_1step['recall']:.3f} "
            f"F1={collision_1step['f1']:.3f} acc={collision_1step['accuracy']:.3f}"
        )
        print(f"  AUROC={auc:.3f} | best F1={best_f1:.3f} at threshold={best_t:.2f}")
        print(
            f"  tp={int(collision_1step['tp'])} fp={int(collision_1step['fp'])} "
            f"fn={int(collision_1step['fn'])} tn={int(collision_1step['tn'])}"
        )
        # Arrival overrides the dense speed reward in IntersectionEnv, so don't
        # add speed on steps predicted to arrive. The collision head was trained
        # with a class weight, so undo that before reconstructing the reward.
        coll_recon = unweight_collision_prob(
            preds["collision_prob"],
            float(ckpt["model_config"].get("collision_pos_weight", 1.0)),
        )
        recon = (
            wm.COLLISION_REWARD * coll_recon
            + wm.ARRIVED_REWARD * preds["arrived_prob"]
            + wm.HIGH_SPEED_REWARD * preds["high_speed"] * (1.0 - preds["arrived_prob"])
        )
        print(
            f"  reconstructed reward MSE={mse(recon, target_reward):.4f} "
            f"(components: collision/high_speed/arrived, collision prob de-weighted)"
        )
        print(f"  high-speed MAE={float(np.mean(np.abs(preds['high_speed'] - reward_targets['high_speed'][val_idx]))):.4f}")
    else:
        print("\nCollision metrics: skipped (checkpoint has no collision head)")

    out_dir = wm.resolve_path(args.out_dir, wm.REPO_ROOT / "models/eval_kinematics")
    out_dir.mkdir(parents=True, exist_ok=True)

    history = ckpt.get("history", [])
    if history:
        plot_loss_curves(history, out_dir / "loss_curves.png")
        print(f"\nSaved loss curves to {out_dir / 'loss_curves.png'}")
    else:
        print("\nNo history found in checkpoint; skipping loss_curves.png")

    plot_reward_scatter(target_reward, pred_reward, out_dir / "reward_scatter.png")
    print(f"Saved reward plot to {out_dir / 'reward_scatter.png'}")

    # ---- rollout ----------------------------------------------------------
    starts = sample_segments(episodes, val_idx, args.num_rollout_segments, args.seed)
    result = rollout(
        model=model,
        obs_seen=obs_seen,
        next_full=next_full,
        rewards=rewards,
        actions=actions,
        collision_labels=collision_labels,
        episodes=episodes,
        starts=starts,
        horizon=args.horizon,
        device=device,
        has_decomposition=has_decomposition,
        reward_mean_baseline=train_mean,
    )

    print("\nAutoregressive state rollout MSE by horizon (lower is better):")
    for k in range(args.horizon):
        print(
            f"  step {k + 1:2d}: model={result['state_model'][k]:.6f}  "
            f"persistence={result['state_persistence'][k]:.6f}"
        )

    print("\nAutoregressive reward rollout MSE by horizon (lower is better):")
    for k in range(args.horizon):
        print(
            f"  step {k + 1:2d}: model={result['reward_model'][k]:.4f}  "
            f"const-mean={result['reward_const_mean'][k]:.4f}  "
            f"MAE={result['reward_mae'][k]:.4f}"
        )

    per_horizon_f1 = np.full(args.horizon, np.nan)
    if has_decomposition:
        print("\nCollision metrics by rollout horizon:")
        all_probs: list[float] = []
        all_true: list[float] = []
        for k in range(args.horizon):
            probs = np.array(result["collision_probs"][k])  # type: ignore[index]
            labels = np.array(result["collision_true"][k])  # type: ignore[index]
            all_probs.extend(probs.tolist())
            all_true.extend(labels.tolist())
            if labels.sum() == 0:
                print(f"  step {k + 1:2d}: n/a (no collisions in these rollouts)")
                continue
            metrics = binary_metrics(probs, labels, collision_threshold)
            per_horizon_f1[k] = metrics["f1"]
            print(
                f"  step {k + 1:2d}: precision={metrics['precision']:.3f} "
                f"recall={metrics['recall']:.3f} F1={metrics['f1']:.3f} "
                f"(pos={int(labels.sum())})"
            )
        overall = binary_metrics(
            np.array(all_probs), np.array(all_true), collision_threshold
        )
        print(
            f"  overall: precision={overall['precision']:.3f} recall={overall['recall']:.3f} "
            f"F1={overall['f1']:.3f} AUROC={roc_auc(np.array(all_probs), np.array(all_true)):.3f}"
        )

    plot_state_rollout(result["state_model"], result["state_persistence"], out_dir / "rollout_error.png")
    plot_reward_rollout(result, out_dir / "reward_rollout.png")
    print(f"Saved state rollout plot to {out_dir / 'rollout_error.png'}")
    print(f"Saved reward rollout plot to {out_dir / 'reward_rollout.png'}")

    if has_decomposition:
        plot_collision_metrics(
            preds["collision_prob"],
            collision_labels[val_idx],
            per_horizon_f1,
            collision_threshold,
            out_dir / "collision_metrics.png",
        )
        print(f"Saved collision metrics plot to {out_dir / 'collision_metrics.png'}")

    # ---- numeric summary --------------------------------------------------
    summary = {
        "model_next_mse": np.array(model_next_mse),
        "persistence_next_mse": np.array(persist_next_mse),
        "model_reward_mse": np.array(mse(pred_reward, target_reward)),
        "reward_baseline_mse": np.array(mse(np.full_like(target_reward, train_mean), target_reward)),
        "model_reward_mae": np.array(float(np.mean(np.abs(reward_err)))),
        "model_reward_median_ae": np.array(float(np.median(np.abs(reward_err)))),
        "rollout_model_mse": result["state_model"],
        "rollout_persistence_mse": result["state_persistence"],
        "rollout_reward_model_mse": result["reward_model"],
        "rollout_reward_const_mean_mse": result["reward_const_mean"],
        "rollout_reward_mae": result["reward_mae"],
    }
    if has_decomposition:
        summary.update(
            {
                "collision_1step_precision": np.array(collision_1step["precision"]),  # type: ignore[index]
                "collision_1step_recall": np.array(collision_1step["recall"]),  # type: ignore[index]
                "collision_1step_f1": np.array(collision_1step["f1"]),  # type: ignore[index]
                "collision_auroc": np.array(roc_auc(preds["collision_prob"], collision_labels[val_idx])),
                "collision_threshold": np.array(collision_threshold),
                "collision_rollout_f1": per_horizon_f1,
            }
        )
    np.savez(out_dir / "eval_summary.npz", **summary)
    print(f"Saved numeric summary to {out_dir / 'eval_summary.npz'}")


if __name__ == "__main__":
    main()
