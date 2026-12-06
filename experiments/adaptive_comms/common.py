"""Shared data/model helpers for adaptive-communication world-model training."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.world_model import (  # noqa: E402
    ENCODER_INPUT_SIZE,
    NUM_ACTIONS,
    WorldModel,
    timing_features,
)
from environment.blocked_view import COLLISION_PENALTY  # noqa: E402
from environment.messages import (  # noqa: E402
    GRID_LANES,
    GRID_CELLS,
    GRID_FEATURES,
    LIDAR_BEAMS,
    MESSAGE_BITS,
    MESSAGE_SIZE,
    car_indices_on_road,
    grid_message,
    kinematic_message,
    lidar_message,
    model_inputs,
    model_message_size,
    semantic_message,
    model_message_size,
)


COMM_LEVELS = ("none", "semantic", "kinematic", "lidar", "grid")
REQUESTABLE_LEVELS = COMM_LEVELS[1:]
NO_REQUEST = 0
NUM_REQUEST_CHOICES = 1 + 2 * len(REQUESTABLE_LEVELS)
REQUEST_NAMES = ["none"] + [
    f"{level}_A" for level in REQUESTABLE_LEVELS
] + [
    f"{level}_B" for level in REQUESTABLE_LEVELS
]


def decode_request(request: int) -> tuple[str | None, str | None]:
    if request == NO_REQUEST:
        return None, None
    pos = int(request) - 1
    level = REQUESTABLE_LEVELS[pos // 2]
    return level, ("A" if pos % 2 == 0 else "B")


def encode_request(level: str | None, neighbor: str | None) -> int:
    if level is None or neighbor is None:
        return NO_REQUEST
    return 1 + 2 * REQUESTABLE_LEVELS.index(level) + int(neighbor == "B")


def make_request_message(obs, full_obs, request):
    """Return one fixed-width modality-specific payload for a request.

    The ego observation is always the same blocked kinematics. The modality ID
    is encoded separately by the shared world model.
    """
    level, neighbor = decode_request(int(request))
    max_payload = max(model_message_size(level) for level in COMM_LEVELS)
    if level is None:
        return np.zeros(max_payload, dtype=np.float32), "none", 0
    road = "west" if neighbor == "A" else "east"
    if level == "semantic":
        payload = semantic_message(full_obs, road)
    elif level == "kinematic":
        payload = kinematic_message(full_obs, road)
    elif level == "lidar":
        payload = lidar_message(full_obs, neighbor)
    elif level == "grid":
        payload = grid_message(full_obs, road)
    else:
        raise ValueError(f"Unknown request level: {level}")
    payload = np.asarray(payload, dtype=np.float32).reshape(-1)
    fixed = np.zeros(max_payload, dtype=np.float32)
    fixed[: len(payload)] = payload
    return fixed, level, int(MESSAGE_BITS[level])


def load_saved_experience(data_dir: Path | None = None):
    """Load main-branch episode datasets and return arrays/windows metadata."""
    import glob

    data_dir = data_dir or (ROOT / "data")
    paths = sorted(glob.glob(str(data_dir / "world_model_data*.npz")))
    if not paths:
        raise FileNotFoundError(f"No data/world_model_data*.npz files in {data_dir}")
    loaded = [np.load(path, allow_pickle=False) for path in paths]
    keys = set(loaded[0].files)
    needed = {
        "obs", "full_obs", "next_obs", "next_full_obs", "action", "reward",
        "crashed", "episode", "driver",
    }
    if not needed <= keys:
        raise ValueError(f"{paths[0]} missing keys: {sorted(needed - keys)}")
    data = {key: np.concatenate([f[key] for f in loaded], axis=0) for key in loaded[0].files}
    data["source_file"] = np.concatenate(
        [np.full(len(f["action"]), i, dtype=np.int16) for i, f in enumerate(loaded)]
    )
    # Main datasets reset episode numbers per file and can reuse IDs per driver.
    data["episode_key"] = np.asarray(
        [
            f"{source}:{driver}:{episode}"
            for source, driver, episode in zip(
                data["source_file"], data["driver"], data["episode"]
            )
        ]
    )
    return paths, data


def split_episode_indices(episode_keys, validation_fraction=0.1, seed=0):
    unique = np.unique(episode_keys)
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique)
    n_val = max(1, int(round(len(shuffled) * validation_fraction)))
    val_keys = set(shuffled[:n_val].tolist())
    val_mask = np.asarray([key in val_keys for key in episode_keys], dtype=bool)
    return np.flatnonzero(~val_mask), np.flatnonzero(val_mask)


def make_sequences(episode_keys, horizon):
    """Build H-step row indices and masks; pad only within the same episode."""
    n = len(episode_keys)
    seq = np.minimum(np.arange(n)[:, None] + np.arange(horizon)[None, :], n - 1)
    valid = (episode_keys[seq] == episode_keys[:, None]).astype(np.float32)
    return seq, valid


def communication_schedule(level, episode_keys, seed=0, mode="first_only"):
    """Assign request decisions for every saved transition.

    Schedule is synthetic because existing experience did not store requests.
    All message types are derived from saved full observations. For first_only,
    the sampled request is present only at rollout depth 0; for every_step,
    each depth has a separately sampled request.
    """
    rng = np.random.default_rng(seed)
    n = len(episode_keys)
    requests = np.zeros(n, dtype=np.int64)
    if level == "none":
        return requests[:, None]
    if mode == "first_only":
        # A quarter of samples each: no request, ask A, ask B. The DQN can
        # additionally choose among all modalities at online decision time.
        return rng.integers(0, 3, size=(n, 1), dtype=np.int64)
    if mode == "every_step":
        return rng.integers(0, 3, size=(n, 1), dtype=np.int64)
    raise ValueError(f"Unknown schedule mode: {mode}")


class SequenceDataset(Dataset):
    def __init__(self, data, seq, valid, starts):
        self.data = data
        self.seq = seq
        self.valid = valid
        self.starts = np.asarray(starts, dtype=np.int64)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        start = self.starts[i]
        rows = self.seq[start]
        return {
            "obs": torch.from_numpy(self.data["obs"][start].reshape(-1).astype(np.float32)),
            "full_obs": torch.from_numpy(self.data["full_obs"][start].astype(np.float32)),
            "actions": torch.from_numpy(self.data["action"][rows].astype(np.int64)),
            "rewards": torch.from_numpy(self.data["reward"][rows].astype(np.float32)),
            "crashed": torch.from_numpy(self.data["crashed"][rows].astype(np.float32)),
            "next_obs": torch.from_numpy(self.data["next_obs"][rows].reshape(len(rows), -1).astype(np.float32)),
            "valid": torch.from_numpy(self.valid[start]),
            "start_row": torch.tensor(start, dtype=torch.long),
        }


class SharedAdaptiveWorldModel(nn.Module):
    """One encoder/dynamics model with a shared message encoder for all levels."""

    def __init__(self, latent_dim=32, hidden_dim=128, message_dim=256):
        super().__init__()
        self.latent_dim = latent_dim
        self.message_dim = message_dim
        self.encoder = WorldModel(
            message_size=2, latent_size=latent_dim, hidden_size=hidden_dim
        ).encoder
        self.payload_dim = max(model_message_size(level) for level in COMM_LEVELS)
        self.message_encoder = nn.Sequential(
            nn.Linear(self.payload_dim + len(COMM_LEVELS) + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, message_dim),
            nn.ReLU(),
        )
        step_dim = latent_dim + NUM_ACTIONS + message_dim
        self.dynamics = nn.Sequential(
            nn.Linear(step_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.reward_head = nn.Sequential(
            nn.Linear(step_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)
        )
        self.crash_head = nn.Sequential(
            nn.Linear(step_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 15 * 7),
        )

    def encode(self, obs):
        obs = obs.reshape(obs.shape[0], 15, 7)
        x = torch.cat([obs.reshape(obs.shape[0], -1), timing_features(obs)], dim=1)
        return self.encoder(x)

    def encode_message(self, level_ids, messages, requests):
        # Shared schema: modality one-hot plus fixed-width per-neighbor payload.
        if level_ids.ndim != 1:
            raise ValueError(f"level_ids must be 1-D for one model step, got {level_ids.shape}")
        if requests.ndim != 1:
            raise ValueError(f"requests must be 1-D for one model step, got {requests.shape}")
        if messages.ndim != 2:
            raise ValueError(f"messages must be 2-D for one model step, got {messages.shape}")
        level_onehot = F.one_hot(level_ids.long(), num_classes=len(COMM_LEVELS)).float()
        max_payload = self.payload_dim
        if messages.shape[-1] < max_payload:
            messages = F.pad(messages, (0, max_payload - messages.shape[-1]))
        elif messages.shape[-1] > max_payload:
            raise ValueError("Message vector exceeds shared maximum schema size.")
        request_flag = requests.float().unsqueeze(-1)
        return self.message_encoder(
            torch.cat([level_onehot, request_flag, messages], dim=-1)
        )

    def step(self, z, action, level_ids, messages, requests):
        level = self.encode_message(level_ids, messages, requests)
        x = torch.cat(
            [z, F.one_hot(action.long(), NUM_ACTIONS).float(), level], dim=-1
        )
        return (
            self.dynamics(x),
            self.reward_head(x).squeeze(-1),
            self.crash_head(x).squeeze(-1),
        )

    def decode(self, z):
        return self.decoder(z)


def build_training_message(data, row, request):
    return make_request_message(data["obs"][row], data["full_obs"][row], request)
