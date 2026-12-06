"""Small reward/collision-only experiment, with no next-state objective.

Trains a compact MLP on the kinematics observation and action to predict scalar
reward plus collision/arrival/high-speed components. Validation compares the
scalar reward head with the environment-formula reward reconstructed from those
components. Episodes containing collisions receive extra sampling weight.

No plots are produced. Checkpoints use a separate name and do not overwrite the
world-model checkpoints.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import wm_core as wm
from environment.blocked_view import COLLISION_PENALTY


class RewardDataset(Dataset):
    def __init__(self, arrays, indices):
        self.arrays = arrays
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        i = int(self.indices[idx])
        a = self.arrays
        return (
            torch.from_numpy(a["obs"][i]),
            torch.tensor(a["action"][i], dtype=torch.long),
            torch.tensor(a["reward"][i], dtype=torch.float32),
            torch.tensor(a["collision"][i], dtype=torch.float32),
            torch.tensor(a["arrived"][i], dtype=torch.float32),
            torch.tensor(a["high_speed"][i], dtype=torch.float32),
        )


class RewardCollisionModel(nn.Module):
    def __init__(self, obs_dim, hidden_dim=128, hidden_layers=2):
        super().__init__()
        dims = [obs_dim + wm.NUM_ACTIONS] + [hidden_dim] * hidden_layers
        blocks = []
        for din, dout in zip(dims[:-1], dims[1:]):
            blocks.extend([nn.Linear(din, dout), nn.ReLU()])
        self.trunk = nn.Sequential(*blocks)
        final_dim = dims[-1]
        self.scalar_reward = nn.Linear(final_dim, 1)
        self.collision_logit = nn.Linear(final_dim, 1)
        self.arrived_logit = nn.Linear(final_dim, 1)
        self.high_speed_logit = nn.Linear(final_dim, 1)

    def forward(self, obs, action):
        onehot = F.one_hot(action.long(), num_classes=wm.NUM_ACTIONS).float()
        h = self.trunk(torch.cat([obs, onehot], dim=-1))
        return {
            "scalar": self.scalar_reward(h).squeeze(-1),
            "collision": self.collision_logit(h).squeeze(-1),
            "arrived": self.arrived_logit(h).squeeze(-1),
            "speed": self.high_speed_logit(h).squeeze(-1),
        }


def reward_from_components(out):
    collision = torch.sigmoid(out["collision"])
    arrived = torch.sigmoid(out["arrived"])
    speed = torch.sigmoid(out["speed"])
    # Exact expected reward under the environment's arrival override. Collision
    # and arrival labels can overlap; when arrival occurs it replaces the sum.
    ordinary = COLLISION_PENALTY * collision + wm.HIGH_SPEED_REWARD * speed
    return ordinary * (1.0 - arrived) + wm.ARRIVED_REWARD * arrived


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--hidden-layers", type=int, default=2)
    p.add_argument("--collision-episode-weight", type=float, default=4.0)
    p.add_argument("--collision-pos-weight", type=float, default=None)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--mode", choices=["masked", "full", "mixed"], default="mixed")
    p.add_argument("--hide-distance", type=float, default=11.0)
    p.add_argument("--save-dir", type=Path, default=REPO_ROOT / "models")
    p.add_argument("--name", default=None)
    return p.parse_args()


def score_batch(model, batch, device, pos_weight, optimizer=None):
    obs, action, reward, collision, arrived, speed = (
        x.to(device) for x in batch
    )
    out = model(obs, action)
    collision_target = collision * (1.0 - arrived)
    collision_bce = F.binary_cross_entropy_with_logits(
        out["collision"], collision_target, pos_weight=pos_weight
    )
    arrival_bce = F.binary_cross_entropy_with_logits(out["arrived"], arrived)
    speed_mse = F.mse_loss(torch.sigmoid(out["speed"]), speed)

    # Huber scalar head is retained as a baseline; component reward uses
    # collision-event weighting to stop rare crashes being ignored.
    scalar_loss = F.huber_loss(out["scalar"], reward, delta=1.0)
    component_reward = reward_from_components(out)
    reward_error = F.smooth_l1_loss(component_reward, reward, beta=2.0, reduction="none")
    event_weight = torch.where(
        (collision > 0.5) & (arrived <= 0.5),
        torch.full_like(collision, 4.0),
        torch.ones_like(collision),
    )
    component_loss = (reward_error * event_weight).mean()
    loss = (
        scalar_loss
        + collision_bce
        + 0.5 * arrival_bce
        + 0.5 * speed_mse
        + 2.0 * component_loss
    )
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

    return {
        "loss": float(loss.detach()),
        "scalar_huber": float(scalar_loss.detach()),
        "collision_bce": float(collision_bce.detach()),
        "component_huber": float(component_loss.detach()),
    }


@torch.no_grad()
def predictions(model, loader, device):
    model.eval()
    result = {key: [] for key in ("scalar", "component", "collision_prob")}
    targets = {key: [] for key in ("reward", "collision")}
    for batch in loader:
        obs, action, reward, collision, arrived, speed = (
            x.to(device) for x in batch
        )
        out = model(obs, action)
        result["scalar"].append(out["scalar"].cpu().numpy())
        result["component"].append(reward_from_components(out).cpu().numpy())
        result["collision_prob"].append(torch.sigmoid(out["collision"]).cpu().numpy())
        targets["reward"].append(reward.cpu().numpy())
        targets["collision"].append(collision.cpu().numpy())
    return (
        {k: np.concatenate(v) for k, v in result.items()},
        {k: np.concatenate(v) for k, v in targets.items()},
    )


def error_metrics(pred, true):
    error = np.asarray(pred) - np.asarray(true)
    return (
        float(np.mean(error**2)),
        float(np.mean(np.abs(error))),
        float(np.median(np.abs(error))),
    )


def main():
    args = parse_args()
    if args.collision_episode_weight < 1:
        raise ValueError("--collision-episode-weight must be >= 1")
    wm.set_seed(args.seed)
    device = wm.resolve_device(args.device)
    data_path = args.data if args.data.is_absolute() else REPO_ROOT / args.data
    data = dict(np.load(data_path, allow_pickle=False))
    obs = wm.build_observed_kinematics(
        data, args.mode, args.hide_distance, np.random.default_rng(args.seed)
    )
    labels = wm.extract_reward_targets(data)
    arrays = {
        "obs": obs.reshape(len(obs), -1).astype(np.float32),
        "action": data["action"].astype(np.int64),
        **labels,
        "episode": data["episode"].astype(np.int64),
    }
    train_idx, val_idx = wm.split_by_episode(
        arrays["episode"], args.val_frac, args.seed
    )

    # Weight episodes, not individual crash frames: this increases exposure to
    # crash contexts while avoiding repeated identical terminal transitions.
    coll_episodes = set(
        arrays["episode"][train_idx][arrays["collision"][train_idx] > 0.5].tolist()
    )
    sample_weights = np.asarray(
        [
            args.collision_episode_weight if ep in coll_episodes else 1.0
            for ep in arrays["episode"][train_idx]
        ],
        dtype=np.float64,
    )
    sampler = WeightedRandomSampler(
        torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(train_idx),
        replacement=True,
    )
    train_loader = DataLoader(
        RewardDataset(arrays, train_idx), batch_size=args.batch_size, sampler=sampler
    )
    val_loader = DataLoader(
        RewardDataset(arrays, val_idx), batch_size=args.batch_size, shuffle=False
    )

    pos = float((arrays["collision"][train_idx] > 0.5).sum())
    neg = float(len(train_idx) - pos)
    pos_weight_value = args.collision_pos_weight or (neg / max(pos, 1.0))
    pos_weight = torch.tensor(min(max(pos_weight_value, 1.0), 100.0), device=device)
    model = RewardCollisionModel(
        arrays["obs"].shape[1], args.hidden_dim, args.hidden_layers
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    name = args.name or f"reward_collision_only_{args.mode}_{len(data['action'])}.pt"
    save_dir = args.save_dir if args.save_dir.is_absolute() else REPO_ROOT / args.save_dir
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / name
    best_val = float("inf")

    print(f"Data: {data_path}; train={len(train_idx)} val={len(val_idx)}; device={device}")
    print(
        f"Collision labels train={int(pos)}, val="
        f"{int(arrays['collision'][val_idx].sum())}; BCE pos_weight={float(pos_weight):.2f}; "
        f"collision episodes weighted x{args.collision_episode_weight:g}"
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = []
        for batch in train_loader:
            totals.append(score_batch(model, batch, device, pos_weight, optimizer))
        model.eval()
        val_batches = [
            score_batch(model, batch, device, pos_weight) for batch in val_loader
        ]
        train_loss = float(np.mean([m["loss"] for m in totals]))
        val_loss = float(np.mean([m["loss"] for m in val_batches]))
        print(
            f"epoch {epoch:02d}/{args.epochs}: "
            f"train-loss={train_loss:.4f}, val-loss={val_loss:.4f}, "
            f"val-components-Huber={np.mean([m['component_huber'] for m in val_batches]):.4f}"
        )
        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "obs_dim": arrays["obs"].shape[1],
                    "hidden_dim": args.hidden_dim,
                    "hidden_layers": args.hidden_layers,
                    "train_config": vars(args),
                    "data_path": str(data_path),
                    "best_val_loss": best_val,
                    "collision_pos_weight": float(pos_weight),
                },
                save_path,
            )

    checkpoint = torch.load(save_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    pred, target = predictions(model, val_loader, device)
    collision_mask = target["collision"] > 0.5
    noncollision_mask = ~collision_mask
    print("\nHeld-out reward errors (MSE / MAE / median AE):")
    for key, name in (("scalar", "scalar head"), ("component", "component-derived")):
        print(f"  {name}:")
        for label, mask in (
            ("all", np.ones(len(collision_mask), dtype=bool)),
            ("collision", collision_mask),
            ("non-collision", noncollision_mask),
        ):
            if mask.any():
                m = error_metrics(pred[key][mask], target["reward"][mask])
                print(
                    f"    {label} n={int(mask.sum())}: "
                    f"{m[0]:.4f} / {m[1]:.4f} / {m[2]:.4f}"
                )
    baseline = float(np.mean((target["reward"] - arrays["reward"][train_idx].mean()) ** 2))
    print(f"  train-mean reward baseline MSE: {baseline:.4f}")
    collision_scores = wm.binary_metrics if hasattr(wm, "binary_metrics") else None
    tp_threshold = 0.5
    predicted_collision = pred["collision_prob"] >= tp_threshold
    tp = int(np.sum(predicted_collision & collision_mask))
    fp = int(np.sum(predicted_collision & noncollision_mask))
    fn = int(np.sum(~predicted_collision & collision_mask))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    print(
        f"Collision head @0.5: precision={precision:.3f}, recall={recall:.3f}, "
        f"F1={f1:.3f}, positives={int(collision_mask.sum())}"
    )
    print(f"Saved separate reward/collision checkpoint: {save_path}")


if __name__ == "__main__":
    main()
