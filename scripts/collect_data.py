"""Collect v2 world-model transitions for all four driving behaviors.

Each transition contains masked and full kinematics, full lidar/grid readings,
the scalar reward and its raw HighwayEnv decomposition, terminal flags, and
driver/episode metadata. Keeping both blocked and full observations also lets
the message policies be constructed later without re-running simulation.

Examples (run from the repository root):
    uv run python -m scripts.collect_data --steps 10000
    uv run python -m scripts.collect_data --episodes-per-driver 500
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np

from agent.rule_based import FASTER, rule_based_driver
from environment.blocked_view import make_env
from settings import COLLECT_EPISODES_PER_DRIVER, COLLECT_SEED_START


DRIVERS = ("always_go", "no_comm", "oracle", "random")
REPO_ROOT = Path(__file__).resolve().parents[1]


def _kinematics(obs):
    """Return kinematics from either a plain observation or TupleObservation."""
    return np.asarray(obs[0] if isinstance(obs, (tuple, list)) else obs)


def choose_action(driver: str, obs, info, rng: np.random.Generator) -> int:
    if driver == "always_go":
        return FASTER
    if driver == "no_comm":
        return int(rule_based_driver(_kinematics(obs)))
    if driver == "oracle":
        return int(rule_based_driver(_kinematics(info["full_obs"])))
    if driver == "random":
        return int(rng.integers(0, 3))
    raise ValueError(f"Unknown driver: {driver!r}")


def _unpack_obs(obs, full_obs):
    kin, lidar, grid = obs
    full_kin, full_lidar, full_grid = full_obs
    return {
        "obs_kin": np.asarray(kin, dtype=np.float32),
        "full_obs_kin": np.asarray(full_kin, dtype=np.float32),
        "lidar": np.asarray(lidar, dtype=np.float32),
        "occupancy_grid": np.asarray(grid, dtype=np.float32),
        "full_lidar": np.asarray(full_lidar, dtype=np.float32),
        "full_occupancy_grid": np.asarray(full_grid, dtype=np.float32),
    }


def collect_driver(spec: dict) -> dict[str, np.ndarray]:
    """Collect one driver's data in a separate worker process."""
    driver = spec["driver"]
    driver_id = int(spec["driver_id"])
    seed_start = int(spec["seed_start"])
    episode_count = spec["episodes"]
    step_budget = spec["steps"]
    episode_id_base = int(spec["episode_id_base"])

    env = make_env(observations="tuple")
    rng = np.random.default_rng(seed_start + 9_000_001)
    rows: dict[str, list] = {
        key: []
        for key in (
            "obs_kin", "next_obs_kin", "full_obs_kin", "next_full_obs_kin",
            "lidar", "next_lidar", "occupancy_grid", "next_occupancy_grid",
            "action", "reward", "reward_default_penalty", "collision",
            "high_speed", "arrived", "on_road", "terminated", "truncated",
            "done", "crashed", "episode", "step", "num_hidden",
            "next_num_hidden", "driver", "driver_id",
        )
    }

    try:
        from tqdm import tqdm

        total = step_budget if step_budget is not None else episode_count
        progress = tqdm(
            total=total,
            desc=f"{driver:>9}",
            unit="step" if step_budget is not None else "episode",
            position=driver_id,
            leave=True,
        )
    except ImportError:
        progress = None

    collected_steps = 0
    local_episode = 0
    try:
        while (episode_count is not None and local_episode < episode_count) or (
            step_budget is not None and collected_steps < step_budget
        ):
            episode_seed = seed_start + local_episode
            obs, info = env.reset(seed=episode_seed)
            episode_step = 0
            done = False
            global_episode = episode_id_base + local_episode

            while not done:
                action = choose_action(driver, obs, info, rng)
                next_obs, reward, terminated, truncated, next_info = env.step(action)
                done = bool(terminated or truncated)

                current = _unpack_obs(obs, info["full_obs"])
                nxt = _unpack_obs(next_obs, next_info["full_obs"])
                components = next_info.get("rewards", {})

                values = {
                    "obs_kin": current["obs_kin"],
                    "next_obs_kin": nxt["obs_kin"],
                    "full_obs_kin": current["full_obs_kin"],
                    "next_full_obs_kin": nxt["full_obs_kin"],
                    "lidar": current["lidar"],
                    "next_lidar": nxt["lidar"],
                    "occupancy_grid": current["occupancy_grid"],
                    "next_occupancy_grid": nxt["occupancy_grid"],
                    "action": action,
                    "reward": float(reward),
                    "reward_default_penalty": float(
                        next_info.get("reward_default_penalty", reward)
                    ),
                    "collision": float(components.get("collision_reward", 0.0)),
                    "high_speed": float(components.get("high_speed_reward", 0.0)),
                    "arrived": float(components.get("arrived_reward", 0.0)),
                    "on_road": float(components.get("on_road_reward", 1.0)),
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "done": done,
                    "crashed": bool(next_info.get("crashed", False)),
                    "episode": global_episode,
                    "step": episode_step,
                    "num_hidden": int(info.get("num_hidden", 0)),
                    "next_num_hidden": int(next_info.get("num_hidden", 0)),
                    "driver": driver,
                    "driver_id": driver_id,
                }

                # The requested total-step budget is exact. A final episode may
                # end partway through; every stored row is still a valid transition.
                if step_budget is not None and collected_steps >= step_budget:
                    break
                for key, value in values.items():
                    rows[key].append(value)

                collected_steps += 1
                episode_step += 1
                if progress is not None:
                    progress.update(1 if step_budget is not None else 0)
                obs, info = next_obs, next_info
                if done:
                    local_episode += 1
                    if progress is not None and step_budget is None:
                        progress.update(1)
                    break
                if step_budget is not None and collected_steps >= step_budget:
                    break

            # A partial final episode is intentionally counted as one sampled
            # episode ID, then the collector stops at the exact step budget.
            if step_budget is not None and collected_steps >= step_budget:
                break
    finally:
        if progress is not None:
            progress.close()
        env.close()

    out = {key: np.asarray(value) for key, value in rows.items()}
    # Ensure fixed dtypes even for empty arrays (e.g. a tiny step budget).
    for key in ("obs_kin", "next_obs_kin", "full_obs_kin", "next_full_obs_kin"):
        out[key] = out[key].astype(np.float32, copy=False)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect v2 multimodal world-model data.")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Exact total transition count, distributed as evenly as possible across drivers.",
    )
    budget.add_argument(
        "--episodes-per-driver",
        type=int,
        default=COLLECT_EPISODES_PER_DRIVER,
        help=f"Episodes per driver (default: {COLLECT_EPISODES_PER_DRIVER}).",
    )
    parser.add_argument("--seed", type=int, default=COLLECT_SEED_START)
    parser.add_argument(
        "--drivers",
        nargs="+",
        choices=DRIVERS,
        default=list(DRIVERS),
        help="Driver set to collect; defaults to all four.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output .npz path (default: training_data/..._<actual_steps>.npz).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.steps is not None and args.steps <= 0:
        raise ValueError("--steps must be positive")
    if args.episodes_per_driver is not None and args.episodes_per_driver <= 0:
        raise ValueError("--episodes-per-driver must be positive")
    if not args.drivers:
        raise ValueError("Select at least one driver")

    drivers = list(dict.fromkeys(args.drivers))
    if args.steps is not None and args.steps < len(drivers):
        raise ValueError("--steps must be at least the number of selected drivers")

    if args.steps is None:
        quotas = [None] * len(drivers)
        episodes = [args.episodes_per_driver] * len(drivers)
        episode_stride = args.episodes_per_driver
    else:
        base, remainder = divmod(args.steps, len(drivers))
        quotas = [base + (i < remainder) for i in range(len(drivers))]
        episodes = [None] * len(drivers)
        # A driver cannot exceed its step quota in episode count.
        episode_stride = max(quotas) + 1

    specs = []
    for i, driver in enumerate(drivers):
        specs.append(
            {
                "driver": driver,
                "driver_id": i,
                "seed_start": args.seed + i * 1_000_000,
                "episodes": episodes[i],
                "steps": quotas[i],
                "episode_id_base": i * episode_stride,
            }
        )

    started = time.time()
    with ProcessPoolExecutor(max_workers=len(specs)) as pool:
        results = list(pool.map(collect_driver, specs))

    data = {key: np.concatenate([r[key] for r in results], axis=0) for key in results[0]}
    # New global episode IDs remain unique even when the collector was asked for
    # a fixed step count and a driver's final episode is partial.
    if len(np.unique(data["episode"])) != sum(
        len(np.unique(r["episode"])) for r in results
    ):
        raise RuntimeError("Episode IDs collided across driver datasets")

    out_dir = REPO_ROOT / "training_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.output is None:
        out_path = out_dir / (
            f"wm_transitions_kin_lidar_grid_decomp_{len(data['action'])}.npz"
        )
    else:
        out_path = args.output
        if not out_path.is_absolute():
            out_path = REPO_ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(out_path, **data)
    print(f"Saved {len(data['action'])} transitions to {out_path}")
    print(f"Collection time: {(time.time() - started) / 60:.1f} minutes")
    for driver, result in zip(drivers, results):
        crashed_episodes = len(np.unique(result["episode"][result["crashed"]]))
        print(
            f"{driver:>9}: {len(result['action']):>6} steps, "
            f"{len(np.unique(result['episode'])):>4} episodes, "
            f"{crashed_episodes:>4} crashed"
        )
    print(
        f"Reward components: collisions={int(data['collision'].sum())}, "
        f"arrivals={int(data['arrived'].sum())}, "
        f"high-speed sum={data['high_speed'].sum():.1f}"
    )


if __name__ == "__main__":
    main()
