"""
Train a world model that uses kinematics + lidar + occupancy grid.

This script predicts the next (full) kinematics, lidar, occupancy grid, and a
decomposed reward from the current observation plus driving action.

Because occlusion masking is currently defined only for kinematics, lidar and
occupancy grid are treated as full sensor readings by default. The --kin-mode
flag controls only the kinematics component's visibility.

Reward is modelled with a separate trunk and four heads (scalar Huber, collision
BCE, arrival BCE, high-speed regression) so collisions can be scored separately.

Run from the repo root (the multimodal model often benefits from `--hidden-dim 512
--hidden-layers 3`):
    uv run python scripts/train_world_model_kin_lidar_grid.py \\
        --data training_data/wm_transitions_kin_lidar_grid_decomp_10000.npz
"""

from __future__ import annotations

import argparse

import numpy as np
from torch.utils.data import DataLoader

import wm_core as wm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train kinematics+lidar+occupancy-grid world model.")
    wm.add_common_train_args(parser)
    parser.add_argument(
        "--kin-mode",
        choices=["masked", "full", "mixed"],
        default="full",
        help="Visibility for kinematics only. Lidar/grid are always full readings.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    wm.set_seed(args.seed)
    device = wm.resolve_device(args.device)

    data_path = (
        args.data
        if args.data is not None
        else wm.find_latest_npz(wm.REPO_ROOT / "training_data")
    )
    data_path = data_path if data_path.is_absolute() else (wm.REPO_ROOT / data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    data = dict(np.load(data_path, allow_pickle=False))
    n_steps = len(data["action"])
    print(f"Loaded {n_steps} transitions from {data_path}")
    print(f"Device: {device}")
    print(f"Kinematics mode: {args.kin_mode} (lidar/grid are full readings)")

    rng = np.random.default_rng(args.seed)
    arrays = wm.build_multimodal_arrays(data, args.kin_mode, args.hide_distance, rng)

    train_idx, val_idx = wm.split_by_episode(arrays["episodes"], args.val_frac, args.seed)
    print(f"Split: train={len(train_idx)} val={len(val_idx)} (by episode)")
    print(
        "Reward decomposition: "
        + ("loaded from data" if "collision" in data else "derived from reward/terminated (old dataset)")
    )

    train_loader = DataLoader(
        wm.TransitionDataset(arrays, train_idx), batch_size=args.batch_size, shuffle=True
    )
    val_loader = DataLoader(
        wm.TransitionDataset(arrays, val_idx), batch_size=args.batch_size, shuffle=False
    )

    obs_dim = int(arrays["obs_flat"].shape[1])
    kin_dim = int(np.prod(data["obs_kin"].shape[1:]))
    lidar_dim = int(np.prod(data["lidar"].shape[1:]))
    grid_dim = int(np.prod(data["occupancy_grid"].shape[1:]))

    model = wm.WorldModelDecomp(
        obs_dim=obs_dim,
        num_actions=wm.NUM_ACTIONS,
        hidden_dim=args.hidden_dim,
        hidden_layers=args.hidden_layers,
        reward_hidden_dim=args.reward_hidden_dim,
        reward_hidden_layers=args.reward_hidden_layers,
    ).to(device)

    loss_cfg = wm.make_loss_config(args, arrays, train_idx, device)
    print(f"Collision BCE pos_weight: {loss_cfg['resolved_pos_weight']:.2f}")

    save_dir = wm.resolve_path(args.save_dir, wm.REPO_ROOT / "models")
    save_dir.mkdir(parents=True, exist_ok=True)
    name = args.name or f"world_model_kin_lidar_grid_decomp_{args.kin_mode}_{n_steps}.pt"
    save_path = save_dir / name

    model_config = {
        "type": "kinematics_lidar_grid_decomp_mlp_world_model",
        "has_decomposition": True,
        "obs_dim": obs_dim,
        "num_actions": wm.NUM_ACTIONS,
        "hidden_dim": model.hidden_dim,
        "hidden_layers": model.hidden_layers,
        "reward_hidden_dim": model.reward_hidden_dim,
        "reward_hidden_layers": model.reward_hidden_layers,
        "kin_dim": kin_dim,
        "lidar_dim": lidar_dim,
        "grid_dim": grid_dim,
        "kin_shape": list(data["obs_kin"].shape[1:]),
        "lidar_shape": list(data["lidar"].shape[1:]),
        "grid_shape": list(data["occupancy_grid"].shape[1:]),
        "features": wm.FEATURES,
        "lidar_grid_note": "Lidar/grid are stored as full sensor readings; no occlusion masking rule applied.",
        "reward_targets": ["collision", "high_speed", "arrived"],
        "reward_weights": {
            "collision": wm.COLLISION_REWARD,
            "high_speed": wm.HIGH_SPEED_REWARD,
            "arrived": wm.ARRIVED_REWARD,
        },
        "huber_delta": args.huber_delta,
        "collision_pos_weight": loss_cfg["resolved_pos_weight"],
        "loss_weights": {
            "reward": args.reward_weight,
            "collision": args.collision_weight,
            "high_speed": args.high_speed_weight,
            "arrived": args.arrived_weight,
        },
        "visibility_mode": args.kin_mode,
    }

    history, best_val = wm.fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        args=args,
        loss_cfg=loss_cfg,
        save_path=save_path,
        model_config=model_config,
        data_path=data_path,
        has_decomposition=True,
    )

    print(f"Saved best checkpoint to {save_path} (val loss={best_val:.6f})")


if __name__ == "__main__":
    main()
