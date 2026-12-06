from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import wm_core as wm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train kinematics model using scheduled-sampling rollouts."
    )
    wm.add_common_train_args(parser)
    parser.add_argument("--mode", choices=["masked", "full", "mixed"], default="mixed")
    parser.add_argument("--rollout-horizon", type=int, default=5)
    parser.add_argument(
        "--sampling-start", type=float, default=0.1,
        help="Probability of feeding a predicted state at the start of training.",
    )
    parser.add_argument(
        "--sampling-end", type=float, default=0.6,
        help="Probability of feeding a predicted state at the end of training.",
    )
    parser.add_argument(
        "--rollout-loss-weight", type=float, default=0.5,
        help="Weight on average losses after the first rollout step.",
    )
    return parser.parse_args()


def make_episode_windows(
    episodes: np.ndarray,
    steps: np.ndarray,
    indices: np.ndarray,
    horizon: int,
) -> np.ndarray:
    """Return starts whose full rollout window stays within one episode."""
    allowed = np.zeros(len(episodes), dtype=bool)
    allowed[indices] = True
    starts = []
    for start in indices:
        end = int(start) + horizon
        if end > len(episodes):
            continue
        sl = slice(int(start), end)
        if (
            np.all(allowed[sl])
            and np.all(episodes[sl] == episodes[start])
            and np.all(np.diff(steps[sl]) == 1)
        ):
            starts.append(int(start))
    return np.asarray(starts, dtype=np.int64)


def choose_inputs(
    observed: np.ndarray,
    full: np.ndarray,
    mode: str,
    hide_distance: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create the same visibility-regime inputs as the standard trainer."""
    result = np.empty_like(observed, dtype=np.float32)
    for i in range(len(observed)):
        regime = wm.pick_regime(mode, rng)
        result[i] = wm.apply_regime(observed[i], full[i], regime, hide_distance)
    return result


def to_device_batch(arrays: dict[str, np.ndarray], rows: np.ndarray, device):
    return {
        key: torch.as_tensor(value[rows], dtype=torch.float32, device=device)
        for key, value in arrays.items()
    }


def rollout_loss(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    feed_predicted: torch.Tensor,
    loss_cfg: dict,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Unroll one batch and average each objective over its transitions."""
    obs = batch["obs"][:, 0]
    total_state = torch.zeros((), device=obs.device)
    total_reward = torch.zeros((), device=obs.device)
    total_collision = torch.zeros((), device=obs.device)
    total_speed = torch.zeros((), device=obs.device)
    total_arrival = torch.zeros((), device=obs.device)

    horizon = batch["actions"].shape[1]
    for t in range(horizon):
        out = model(obs, batch["actions"][:, t])
        total_state = total_state + F.mse_loss(out["next_obs"], batch["next_state"][:, t])
        total_reward = total_reward + F.huber_loss(
            out["reward"], batch["reward"][:, t], delta=loss_cfg["huber_delta"]
        )
        total_collision = total_collision + F.binary_cross_entropy_with_logits(
            out["collision_logit"],
            batch["collision"][:, t],
            pos_weight=loss_cfg["collision_pos_weight"],
        )
        total_speed = total_speed + F.mse_loss(
            torch.sigmoid(out["high_speed_logit"]), batch["high_speed"][:, t]
        )
        total_arrival = total_arrival + F.binary_cross_entropy_with_logits(
            out["arrived_logit"], batch["arrived"][:, t]
        )

        if t + 1 < horizon:
            true_next_input = batch["obs"][:, t + 1]
            use_prediction = feed_predicted[:, t].unsqueeze(1)
            obs = torch.where(use_prediction, out["next_obs"], true_next_input)

    scale = 1.0 / horizon
    state_loss = total_state * scale
    reward_objective = (
        total_reward
        + loss_cfg["collision_weight"] * total_collision
        + loss_cfg["high_speed_weight"] * total_speed
        + loss_cfg["arrived_weight"] * total_arrival
    ) * scale

    # Keep one-step supervision dominant; the rollout term teaches the model to
    # recover when an earlier prediction has put its input slightly off-track.
    first_step_weight = 1.0 / horizon
    rollout_weight = (horizon - 1.0) / horizon
    loss = state_loss + loss_cfg["reward_weight"] * reward_objective
    if horizon > 1:
        loss = loss + loss_cfg["rollout_loss_weight"] * rollout_weight * (
            state_loss + loss_cfg["reward_weight"] * reward_objective
        )

    metrics = {
        "loss": float(loss.detach().item()),
        "next_mse": float(state_loss.detach().item()),
        "reward_mse": float((total_reward * scale).detach().item()),
        "collision_bce": float((total_collision * scale).detach().item()),
        "high_speed_mse": float((total_speed * scale).detach().item()),
        "arrived_bce": float((total_arrival * scale).detach().item()),
        "first_step_weight": first_step_weight,
    }
    return loss, metrics


def run_epoch(
    model,
    arrays,
    starts,
    batch_size,
    horizon,
    sampling_probability,
    loss_cfg,
    device,
    optimizer,
    rng,
):
    training = optimizer is not None
    model.train(training)
    order = rng.permutation(starts) if training else starts
    totals: dict[str, float] = {}
    seen = 0

    for offset in range(0, len(order), batch_size):
        batch_starts = order[offset : offset + batch_size]
        row_grid = batch_starts[:, None] + np.arange(horizon)[None, :]
        batch = to_device_batch(arrays, row_grid, device)
        # Draw once per sample/step; the current state at t=0 is always the
        # recorded observation, and subsequent inputs may be model predictions.
        feed_predicted = torch.rand(
            (len(batch_starts), max(0, horizon - 1)), device=device
        ) < sampling_probability
        loss, metrics = rollout_loss(model, batch, feed_predicted, loss_cfg)

        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        count = len(batch_starts)
        seen += count
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + value * count

    return {key: value / max(seen, 1) for key, value in totals.items()}


def main() -> None:
    args = parse_args()
    if args.rollout_horizon < 1:
        raise ValueError("--rollout-horizon must be at least 1")
    if not 0 <= args.sampling_start <= 1 or not 0 <= args.sampling_end <= 1:
        raise ValueError("Sampling probabilities must be between 0 and 1.")
    if args.rollout_loss_weight < 0:
        raise ValueError("--rollout-loss-weight must be non-negative")

    wm.set_seed(args.seed)
    device = wm.resolve_device(args.device)
    data_path = (
        args.data
        if args.data is not None
        else wm.find_latest_npz(wm.REPO_ROOT / "training_data")
    )
    data_path = data_path if data_path.is_absolute() else wm.REPO_ROOT / data_path
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    data = dict(np.load(data_path, allow_pickle=False))
    rng = np.random.default_rng(args.seed)
    obs_seen = choose_inputs(
        data["obs_kin"].astype(np.float32),
        data["full_obs_kin"].astype(np.float32),
        args.mode,
        args.hide_distance,
        rng,
    )
    full = data["full_obs_kin"].astype(np.float32)
    next_full = data["next_full_obs_kin"].astype(np.float32)
    arrays = {
        "obs": obs_seen.reshape(len(obs_seen), -1),
        "next_state": next_full.reshape(len(next_full), -1),
        "actions": data["action"].astype(np.int64),
        **wm.extract_reward_targets(data),
        "episodes": data["episode"].astype(np.int64),
        "steps": data["step"].astype(np.int64),
    }

    train_idx, val_idx = wm.split_by_episode(
        arrays["episodes"], args.val_frac, args.seed
    )
    horizon = args.rollout_horizon
    train_starts = make_episode_windows(
        arrays["episodes"], arrays["steps"], train_idx, horizon
    )
    val_starts = make_episode_windows(
        arrays["episodes"], arrays["steps"], val_idx, horizon
    )
    if len(train_starts) == 0 or len(val_starts) == 0:
        raise ValueError(
            "No complete episode windows for the requested horizon; reduce "
            "--rollout-horizon or use a larger dataset."
        )

    print(f"Loaded {len(data['action'])} transitions from {data_path}")
    print(f"Device: {device}; rollout horizon: {horizon}")
    print(f"Windows: train={len(train_starts)} val={len(val_starts)}")
    print("Reward decomposition: " + ("loaded from data" if "collision" in data else "derived"))

    model = wm.WorldModelDecomp(
        obs_dim=arrays["obs"].shape[1],
        num_actions=wm.NUM_ACTIONS,
        hidden_dim=args.hidden_dim,
        hidden_layers=args.hidden_layers,
        reward_hidden_dim=args.reward_hidden_dim,
        reward_hidden_layers=args.reward_hidden_layers,
    ).to(device)
    loss_cfg = wm.make_loss_config(args, arrays, train_idx, device)
    loss_cfg["rollout_loss_weight"] = args.rollout_loss_weight
    print(f"Collision BCE pos_weight: {loss_cfg['resolved_pos_weight']:.2f}")

    save_dir = wm.resolve_path(args.save_dir, wm.REPO_ROOT / "models")
    save_dir.mkdir(parents=True, exist_ok=True)
    name = args.name or (
        f"world_model_kinematics_scheduled_{args.mode}_{len(data['action'])}.pt"
    )
    save_path = save_dir / name

    model_config = {
        "type": "kinematics_decomp_scheduled_mlp_world_model",
        "has_decomposition": True,
        "obs_dim": model.obs_dim,
        "num_actions": model.num_actions,
        "hidden_dim": model.hidden_dim,
        "hidden_layers": model.hidden_layers,
        "reward_hidden_dim": model.reward_hidden_dim,
        "reward_hidden_layers": model.reward_hidden_layers,
        "features": wm.FEATURES,
        "obs_shape": list(data["obs_kin"].shape[1:]),
        "visibility_mode": args.mode,
        "rollout_horizon": horizon,
        "sampling_start": args.sampling_start,
        "sampling_end": args.sampling_end,
        "rollout_loss_weight": args.rollout_loss_weight,
        "collision_pos_weight": loss_cfg["resolved_pos_weight"],
    }

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_val = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        fraction = (epoch - 1) / max(args.epochs - 1, 1)
        probability = args.sampling_start + fraction * (
            args.sampling_end - args.sampling_start
        )
        train_metrics = run_epoch(
            model, arrays, train_starts, args.batch_size, horizon, probability,
            loss_cfg, device, optimizer, rng,
        )
        val_metrics = run_epoch(
            model, arrays, val_starts, args.batch_size, horizon, probability,
            loss_cfg, device, None, rng,
        )
        history.append(
            {
                "epoch": epoch,
                "sampling_probability": probability,
                "train": train_metrics,
                "val": val_metrics,
            }
        )
        print(
            f"epoch {epoch:03d}/{args.epochs} sampling={probability:.2f} "
            f"train loss={train_metrics['loss']:.5f} "
            f"[next={train_metrics['next_mse']:.5f} reward={train_metrics['reward_mse']:.4f} "
            f"coll={train_metrics['collision_bce']:.4f}] "
            f"val loss={val_metrics['loss']:.5f} "
            f"[next={val_metrics['next_mse']:.5f} reward={val_metrics['reward_mse']:.4f} "
            f"coll={val_metrics['collision_bce']:.4f}]"
        )
        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model_config,
                    "train_config": vars(args),
                    "data_path": str(data_path),
                    "best_val_loss": best_val,
                    "history": history,
                },
                save_path,
            )

    print(f"Saved best checkpoint to {save_path} (val loss={best_val:.6f})")


if __name__ == "__main__":
    main()
