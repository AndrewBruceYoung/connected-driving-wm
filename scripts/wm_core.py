"""Shared code for the connected-driving world model.

Used by the training scripts and the evaluator:

    scripts/train_world_model_kinematics.py
    scripts/train_world_model_kin_lidar_grid.py
    scripts/evaluate_world_model_kinematics.py

The world model predicts the next (full) observation and reward from the current
(possibly partially observed) observation and the driving action. In addition to
a scalar reward, it has a separate reward trunk with:

  * a continuous reward head (Huber loss, robust to the rare -5 collision spikes)
  * a binary collision head (BCE with class weighting)
  * a binary arrival head
  * a continuous high-speed head

Those components let the planner reason about collisions separately from the
dense speed reward, and let us report collision precision/recall instead of only
a blended MSE.
"""

from __future__ import annotations

import random
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset


REPO_ROOT = Path(__file__).resolve().parents[1]

FEATURES = ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h"]
X_IDX = FEATURES.index("x")
Y_IDX = FEATURES.index("y")
PRESENCE_IDX = FEATURES.index("presence")
NUM_ACTIONS = 3

# Keep the full-state MLP reward reconstruction aligned with the v2 environment.
from environment.blocked_view import COLLISION_PENALTY as COLLISION_REWARD
HIGH_SPEED_REWARD = 1.0
ARRIVED_REWARD = 1.0

DEFAULT_DATA_GLOB = "wm_transitions_kin_lidar_grid_*.npz"
REGIMES = ("none", "reveal_A", "reveal_B", "all")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(name)


def _step_count(path: Path) -> int:
    nums = re.findall(r"(\d+)", path.stem)
    return int(nums[-1]) if nums else -1


def find_latest_npz(data_dir: Path, pattern: str = DEFAULT_DATA_GLOB) -> Path:
    """Return the dataset with the largest step count (ties go to newest file)."""
    files = list(Path(data_dir).glob(pattern))
    if not files:
        raise FileNotFoundError(f"No transition .npz files found in {data_dir}")
    files.sort(key=lambda p: (_step_count(p), p.stat().st_mtime))
    return files[-1]


def find_latest_checkpoint(models_dir: Path, pattern: str) -> Path:
    files = list(Path(models_dir).glob(pattern))
    if not files:
        raise FileNotFoundError(f"No checkpoints matching {pattern!r} in {models_dir}")
    files.sort(key=lambda p: p.stat().st_mtime)
    return files[-1]


def resolve_path(path: Path | None, default: Path) -> Path:
    if path is None:
        return default
    return path if path.is_absolute() else (REPO_ROOT / path)


# ---------------------------------------------------------------------------
# Visibility regimes (message / unknown)
# ---------------------------------------------------------------------------
def apply_regime(
    obs_kin: np.ndarray,
    full_kin: np.ndarray,
    regime: str,
    hide_distance: float,
) -> np.ndarray:
    """Construct one kinematics observation for a visibility regime.

    obs_kin: wrapper-masked kinematics (unknown occluded west-road cars are zeroed).
    full_kin: full/oracle kinematics.
    regime: one of none / reveal_A (west) / reveal_B (east) / all.
    """
    if regime == "none":
        out = obs_kin.copy()
    elif regime == "all":
        out = full_kin.copy()
    elif regime in ("reveal_A", "reveal_B"):
        out = obs_kin.copy()
        x = full_kin[:, X_IDX] * 100.0  # unscale to meters
        y = full_kin[:, Y_IDX] * 100.0
        present = full_kin[:, PRESENCE_IDX] > 0
        west = present & (x < -hide_distance) & (np.abs(y) <= 4.0)
        east = present & (x > hide_distance) & (np.abs(y) <= 4.0)
        if regime == "reveal_A":
            out[west] = full_kin[west]
        else:
            out[east] = full_kin[east]
    else:
        raise ValueError(f"Unknown regime: {regime}")

    out[0] = full_kin[0]  # ego row is always known
    return out


def pick_regime(mode: str, rng: np.random.Generator) -> str:
    if mode == "masked":
        return "none"
    if mode == "full":
        return "all"
    return str(rng.choice(REGIMES))


def build_observed_kinematics(
    data: dict[str, np.ndarray],
    mode: str,
    hide_distance: float,
    rng: np.random.Generator,
) -> np.ndarray:
    obs_kin = data["obs_kin"].astype(np.float32)
    full = data["full_obs_kin"].astype(np.float32)
    n = len(obs_kin)
    out = np.zeros_like(obs_kin)
    for i in range(n):
        out[i] = apply_regime(obs_kin[i], full[i], pick_regime(mode, rng), hide_distance)
    return out


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------
def extract_reward_targets(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return scalar and decomposed reward targets per transition.

    Newer datasets store `collision`, `high_speed`, `arrived`, `on_road` (the raw
    indicators from highway-env's `info["rewards"]`). Older datasets fall back to
    deriving them from the scalar reward and the termination flag.
    """
    n = len(data["reward"])
    reward = data["reward"].astype(np.float32)

    if "collision" in data:
        collision = data["collision"].astype(np.float32)
        high_speed = data["high_speed"].astype(np.float32)
        arrived = data["arrived"].astype(np.float32)
        on_road = (
            data["on_road"].astype(np.float32)
            if "on_road" in data
            else np.ones(n, dtype=np.float32)
        )
    else:
        terminated = (
            data["terminated"].astype(bool)
            if "terminated" in data
            else np.zeros(n, dtype=bool)
        )
        collision = (terminated & (reward < 0)).astype(np.float32)
        arrived = (terminated & (reward > 0)).astype(np.float32)
        high_speed = np.clip(reward, 0.0, 1.0).astype(np.float32)
        on_road = np.ones(n, dtype=np.float32)

    # highway-env collision indicator is 0/1 and arrived is 0/1; keep them in that
    # range even if a future config returns probabilities.
    collision = np.clip(collision, 0.0, 1.0)
    arrived = np.clip(arrived, 0.0, 1.0)
    high_speed = np.clip(high_speed, 0.0, 1.0)

    return {
        "reward": reward,
        "collision": collision,
        "high_speed": high_speed,
        "arrived": arrived,
        "on_road": on_road,
    }


def split_by_episode(
    episodes: np.ndarray,
    val_frac: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    unique_eps = np.unique(episodes)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_eps)
    n_val = max(1, int(round(len(unique_eps) * val_frac)))
    val_eps = set(unique_eps[:n_val].tolist())
    val_mask = np.array([int(ep) in val_eps for ep in episodes], dtype=bool)
    train_idx = np.where(~val_mask)[0]
    val_idx = np.where(val_mask)[0]
    if len(train_idx) == 0 or len(val_idx) == 0:
        raise ValueError("Train/val split produced an empty split; adjust --val-frac.")
    return train_idx, val_idx


# ---------------------------------------------------------------------------
# Dataset builders
# ---------------------------------------------------------------------------
def _base_arrays(n: int, actions: np.ndarray, data: dict[str, np.ndarray]) -> dict:
    arrays = {
        "actions": actions,
        "episodes": data["episode"].astype(np.int64),
    }
    arrays.update(extract_reward_targets(data))
    return arrays


def build_kinematics_arrays(
    data: dict[str, np.ndarray],
    mode: str,
    hide_distance: float,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Kinematics-only inputs; targets are the full (oracle) next kinematics."""
    obs_seen = build_observed_kinematics(data, mode, hide_distance, rng)
    next_full = data["next_full_obs_kin"].astype(np.float32)
    actions = data["action"].astype(np.int64)
    n = len(actions)

    arrays = _base_arrays(n, actions, data)
    arrays["obs_flat"] = obs_seen.reshape(n, -1)
    arrays["target_next"] = next_full.reshape(n, -1)
    return arrays


def build_multimodal_arrays(
    data: dict[str, np.ndarray],
    kin_mode: str,
    hide_distance: float,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Kinematics + lidar + occupancy-grid inputs (lidar/grid are full readings)."""
    obs_seen = build_observed_kinematics(data, kin_mode, hide_distance, rng)
    next_full = data["next_full_obs_kin"].astype(np.float32)

    lidar = data["lidar"].astype(np.float32)
    next_lidar = data["next_lidar"].astype(np.float32)
    grid = data["occupancy_grid"].astype(np.float32)
    next_grid = data["next_occupancy_grid"].astype(np.float32)

    actions = data["action"].astype(np.int64)
    n = len(actions)

    arrays = _base_arrays(n, actions, data)
    arrays["obs_flat"] = np.concatenate(
        [obs_seen.reshape(n, -1), lidar.reshape(n, -1), grid.reshape(n, -1)], axis=1
    )
    arrays["target_next"] = np.concatenate(
        [next_full.reshape(n, -1), next_lidar.reshape(n, -1), next_grid.reshape(n, -1)],
        axis=1,
    )
    return arrays


class TransitionDataset(Dataset):
    """Per-transition tuple: (obs, action, next, reward, collision, high_speed, arrived)."""

    def __init__(self, arrays: dict[str, np.ndarray], indices: np.ndarray):
        self.arrays = arrays
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        j = int(self.indices[i])
        a = self.arrays
        return (
            torch.from_numpy(a["obs_flat"][j]),
            torch.tensor(a["actions"][j], dtype=torch.long),
            torch.from_numpy(a["target_next"][j]),
            torch.tensor(float(a["reward"][j]), dtype=torch.float32),
            torch.tensor(float(a["collision"][j]), dtype=torch.float32),
            torch.tensor(float(a["high_speed"][j]), dtype=torch.float32),
            torch.tensor(float(a["arrived"][j]), dtype=torch.float32),
        )


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def _make_trunk(in_dim: int, hidden_dim: int, hidden_layers: int) -> tuple[nn.Sequential, int]:
    layers: list[nn.Module] = []
    dim = in_dim
    for _ in range(hidden_layers):
        layers.extend([nn.Linear(dim, hidden_dim), nn.ReLU()])
        dim = hidden_dim
    return nn.Sequential(*layers), dim


def _one_hot_action(action: torch.Tensor) -> torch.Tensor:
    return F.one_hot(action.long(), num_classes=NUM_ACTIONS).float()


class LegacyWorldModel(nn.Module):
    """Original single-trunk model (next state + scalar reward only).

    Kept so checkpoints produced before the reward-decomposition upgrade can
    still be evaluated.
    """

    def __init__(self, obs_dim: int, num_actions: int, hidden_dim: int, hidden_layers: int):
        super().__init__()
        self.trunk, dim = _make_trunk(obs_dim + num_actions, hidden_dim, hidden_layers)
        self.next_head = nn.Linear(dim, obs_dim)
        self.reward_head = nn.Linear(dim, 1)
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim
        self.hidden_layers = hidden_layers

    def forward(self, obs_flat: torch.Tensor, action: torch.Tensor):
        x = torch.cat([obs_flat, _one_hot_action(action)], dim=-1)
        h = self.trunk(x)
        return self.next_head(h), self.reward_head(h).squeeze(-1)


class WorldModelDecomp(nn.Module):
    """World model with a separate reward trunk and decomposed reward heads."""

    def __init__(
        self,
        obs_dim: int,
        num_actions: int = NUM_ACTIONS,
        hidden_dim: int = 256,
        hidden_layers: int = 2,
        reward_hidden_dim: int | None = None,
        reward_hidden_layers: int | None = None,
    ):
        super().__init__()
        in_dim = obs_dim + num_actions
        self.state_trunk, sdim = _make_trunk(in_dim, hidden_dim, hidden_layers)
        self.next_head = nn.Linear(sdim, obs_dim)

        rdim = int(reward_hidden_dim) if reward_hidden_dim else max(64, hidden_dim // 2)
        rlayers = (
            int(reward_hidden_layers)
            if reward_hidden_layers is not None
            else max(1, hidden_layers - 1)
        )
        self.reward_trunk, rhdim = _make_trunk(in_dim, rdim, rlayers)
        self.reward_head = nn.Linear(rhdim, 1)
        self.collision_head = nn.Linear(rhdim, 1)
        self.arrived_head = nn.Linear(rhdim, 1)
        self.high_speed_head = nn.Linear(rhdim, 1)

        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim
        self.hidden_layers = hidden_layers
        self.reward_hidden_dim = rdim
        self.reward_hidden_layers = rlayers

    def forward(self, obs_flat: torch.Tensor, action: torch.Tensor) -> dict[str, torch.Tensor]:
        x = torch.cat([obs_flat, _one_hot_action(action)], dim=-1)
        hs = self.state_trunk(x)
        hr = self.reward_trunk(x)
        return {
            "next_obs": self.next_head(hs),
            "reward": self.reward_head(hr).squeeze(-1),
            "collision_logit": self.collision_head(hr).squeeze(-1),
            "arrived_logit": self.arrived_head(hr).squeeze(-1),
            "high_speed_logit": self.high_speed_head(hr).squeeze(-1),
        }


def forward_model(
    model: nn.Module,
    obs: torch.Tensor,
    action: torch.Tensor,
    has_decomposition: bool,
) -> dict[str, torch.Tensor]:
    out = model(obs, action)
    if has_decomposition:
        return out  # type: ignore[return-value]
    next_obs, reward = out
    return {"next_obs": next_obs, "reward": reward}


# ---------------------------------------------------------------------------
# Loss + training loop
# ---------------------------------------------------------------------------
def make_loss_config(
    args,
    arrays: dict[str, np.ndarray],
    train_idx: np.ndarray,
    device: torch.device,
) -> dict:
    weight = args.collision_pos_weight
    if weight is None or weight <= 0:
        labels = arrays["collision"][train_idx]
        pos = float((labels > 0.5).sum())
        neg = float(len(labels) - pos)
        weight = (neg / pos) if pos > 0 else 1.0
    weight = float(min(max(weight, 1.0), 100.0))
    return {
        "reward_weight": args.reward_weight,
        "collision_weight": args.collision_weight,
        "high_speed_weight": args.high_speed_weight,
        "arrived_weight": args.arrived_weight,
        "huber_delta": args.huber_delta,
        "collision_pos_weight": torch.tensor(weight, dtype=torch.float32, device=device),
        "resolved_pos_weight": weight,
    }


def compute_losses(
    out: dict[str, torch.Tensor],
    batch,
    cfg: dict,
    has_decomposition: bool,
) -> tuple[torch.Tensor, dict[str, float]]:
    _, _, next_t, reward_t, collision_t, high_speed_t, arrived_t = batch

    next_loss = F.mse_loss(out["next_obs"], next_t)
    reward_huber = F.huber_loss(out["reward"], reward_t, delta=cfg["huber_delta"])
    reward_mse = F.mse_loss(out["reward"], reward_t)

    metrics = {
        "next_mse": float(next_loss.detach().item()),
        "reward_huber": float(reward_huber.detach().item()),
        "reward_mse": float(reward_mse.detach().item()),
    }

    reward_total = reward_huber
    if has_decomposition:
        collision_bce = F.binary_cross_entropy_with_logits(
            out["collision_logit"], collision_t, pos_weight=cfg["collision_pos_weight"]
        )
        high_speed_mse = F.mse_loss(torch.sigmoid(out["high_speed_logit"]), high_speed_t)
        arrived_bce = F.binary_cross_entropy_with_logits(out["arrived_logit"], arrived_t)
        reward_total = (
            reward_huber
            + cfg["collision_weight"] * collision_bce
            + cfg["high_speed_weight"] * high_speed_mse
            + cfg["arrived_weight"] * arrived_bce
        )
        metrics.update(
            {
                "collision_bce": float(collision_bce.detach().item()),
                "high_speed_mse": float(high_speed_mse.detach().item()),
                "arrived_bce": float(arrived_bce.detach().item()),
            }
        )

    loss = next_loss + cfg["reward_weight"] * reward_total
    metrics["loss"] = float(loss.detach().item())
    return loss, metrics


def run_epoch(
    model: nn.Module,
    loader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    cfg: dict,
    has_decomposition: bool,
) -> dict[str, float]:
    train = optimizer is not None
    model.train(train)

    totals: dict[str, float] = {}
    n = 0
    for batch in loader:
        batch = tuple(b.to(device) for b in batch)
        obs, action = batch[0], batch[1]
        out = forward_model(model, obs, action, has_decomposition)
        loss, metrics = compute_losses(out, batch, cfg, has_decomposition)

        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        bs = obs.shape[0]
        n += bs
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + value * bs

    return {key: value / max(n, 1) for key, value in totals.items()}


def format_metrics(metrics: dict[str, float]) -> str:
    parts = [
        f"next={metrics['next_mse']:.5f}",
        f"reward={metrics['reward_mse']:.4f}",
    ]
    if "collision_bce" in metrics:
        parts.append(f"coll={metrics['collision_bce']:.4f}")
        parts.append(f"speed={metrics['high_speed_mse']:.4f}")
        parts.append(f"arr={metrics['arrived_bce']:.4f}")
    return " ".join(parts)


def fit(
    model: nn.Module,
    train_loader,
    val_loader,
    device: torch.device,
    args,
    loss_cfg: dict,
    save_path: Path,
    model_config: dict,
    data_path: Path,
    has_decomposition: bool = True,
) -> tuple[list[dict], float]:
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_val = float("inf")
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model, train_loader, device, optimizer, loss_cfg, has_decomposition
        )
        val_metrics = run_epoch(
            model, val_loader, device, None, loss_cfg, has_decomposition
        )
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})

        print(
            f"epoch {epoch:03d}/{args.epochs} "
            f"train loss={train_metrics['loss']:.5f} [{format_metrics(train_metrics)}] "
            f"val loss={val_metrics['loss']:.5f} [{format_metrics(val_metrics)}]"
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

    return history, best_val


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict(
    model: nn.Module,
    obs: np.ndarray,
    actions: np.ndarray,
    device: torch.device,
    has_decomposition: bool,
    batch_size: int = 1024,
) -> dict[str, np.ndarray]:
    model.eval()
    obs_flat = obs.reshape(len(obs), -1)
    chunks: dict[str, list[np.ndarray]] = {}

    def add(key: str, value: torch.Tensor) -> None:
        chunks.setdefault(key, []).append(value.detach().cpu().numpy())

    for start in range(0, len(obs_flat), batch_size):
        ob = torch.from_numpy(obs_flat[start : start + batch_size]).to(device)
        ac = torch.from_numpy(actions[start : start + batch_size]).to(device)
        out = forward_model(model, ob, ac, has_decomposition)
        add("next_obs", out["next_obs"])
        add("reward", out["reward"])
        if has_decomposition:
            add("collision_prob", torch.sigmoid(out["collision_logit"]))
            add("arrived_prob", torch.sigmoid(out["arrived_logit"]))
            add("high_speed", torch.sigmoid(out["high_speed_logit"]))

    return {key: np.concatenate(values, axis=0) for key, values in chunks.items()}


# ---------------------------------------------------------------------------
# CLI shared arguments
# ---------------------------------------------------------------------------
def add_common_train_args(parser) -> None:
    parser.add_argument("--data", type=Path, default=None, help="Path to transitions .npz file.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--reward-weight",
        type=float,
        default=0.5,
        help="Weight on the whole reward objective (lower so it stops swamping dynamics).",
    )
    parser.add_argument("--collision-weight", type=float, default=1.0)
    parser.add_argument("--high-speed-weight", type=float, default=0.5)
    parser.add_argument("--arrived-weight", type=float, default=0.5)
    parser.add_argument(
        "--huber-delta",
        type=float,
        default=1.0,
        help="Huber delta for the scalar reward head (robust to -5 collision spikes).",
    )
    parser.add_argument(
        "--collision-pos-weight",
        type=float,
        default=None,
        help="Override the auto neg/pos class weight for collision BCE (<=0 means auto).",
    )
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--hidden-layers", type=int, default=2)
    parser.add_argument("--reward-hidden-dim", type=int, default=None)
    parser.add_argument("--reward-hidden-layers", type=int, default=None)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--hide-distance", type=float, default=11.0)
    parser.add_argument("--save-dir", type=Path, default=REPO_ROOT / "models")
    parser.add_argument("--name", type=str, default=None, help="Optional checkpoint name override.")
