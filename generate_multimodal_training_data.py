"""
Generate random-rollout transitions for world-model training.

Run from the repo root:
    uv run python generate_world_model_training_data.py --steps 10000
"""

import argparse
from pathlib import Path

import numpy as np

from environment.blocked_view import make_env


def main():
    parser = argparse.ArgumentParser(description="Generate world-model training transitions.")
    parser.add_argument(
        "--steps",
        type=int,
        default=10_000,
        help="Number of environment steps/transitions to record (default: 10000).",
    )
    args = parser.parse_args()
    total_steps = args.steps
    if total_steps <= 0:
        raise ValueError("--steps must be a positive integer")

    out_dir = Path(__file__).resolve().parent / "training_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    # The `_decomp` suffix marks data that also stores the per-objective reward
    # decomposition (collision / high_speed / arrived / on_road).
    out_path = out_dir / f"wm_transitions_kin_lidar_grid_decomp_{total_steps}.npz"

    # Tuple observation: [Kinematics (masked by wrapper), Lidar (full), OccupancyGrid (full)]
    env = make_env(observations="tuple")
    obs, info = env.reset(seed=0)

    kin, lidar, grid = obs
    full_kin = info["full_obs"][0]

    # Pre-allocate arrays (one row per transition).
    obs_kin = np.zeros((total_steps, *np.asarray(kin).shape), dtype=np.float32)
    next_obs_kin = np.zeros_like(obs_kin)
    full_obs_kin = np.zeros_like(obs_kin)
    next_full_obs_kin = np.zeros_like(obs_kin)

    lidar_obs = np.zeros((total_steps, *np.asarray(lidar).shape), dtype=np.float32)
    next_lidar_obs = np.zeros_like(lidar_obs)
    grid_obs = np.zeros((total_steps, *np.asarray(grid).shape), dtype=np.float32)
    next_grid_obs = np.zeros_like(grid_obs)

    actions = np.zeros((total_steps,), dtype=np.int64)
    rewards = np.zeros((total_steps,), dtype=np.float32)
    # Per-objective reward decomposition from highway-env's info["rewards"].
    # Values are the raw indicators: collision 0/1, high_speed [0, 1],
    # arrived 0/1, on_road 0/1.
    collision = np.zeros((total_steps,), dtype=np.float32)
    high_speed = np.zeros((total_steps,), dtype=np.float32)
    arrived = np.zeros((total_steps,), dtype=np.float32)
    on_road = np.zeros((total_steps,), dtype=np.float32)
    terminateds = np.zeros((total_steps,), dtype=bool)
    truncateds = np.zeros((total_steps,), dtype=bool)
    dones = np.zeros((total_steps,), dtype=bool)
    episodes = np.zeros((total_steps,), dtype=np.int32)
    steps = np.zeros((total_steps,), dtype=np.int32)
    num_hidden = np.zeros((total_steps,), dtype=np.int32)
    next_num_hidden = np.zeros((total_steps,), dtype=np.int32)

    episode = 0
    episode_step = 0
    episodes_done = 0

    try:
        from tqdm import tqdm  # type: ignore

        progress = tqdm(total=total_steps, desc="Generating transitions", unit="step")
    except Exception:
        progress = None

    for t in range(total_steps):
        action = int(env.action_space.sample())
        next_obs, reward, terminated, truncated, next_info = env.step(action)
        done = terminated or truncated

        next_kin, next_lidar, next_grid = next_obs
        next_full_kin = next_info["full_obs"][0]

        obs_kin[t] = np.asarray(kin, dtype=np.float32)
        next_obs_kin[t] = np.asarray(next_kin, dtype=np.float32)
        full_obs_kin[t] = np.asarray(full_kin, dtype=np.float32)
        next_full_obs_kin[t] = np.asarray(next_full_kin, dtype=np.float32)

        lidar_obs[t] = np.asarray(lidar, dtype=np.float32)
        next_lidar_obs[t] = np.asarray(next_lidar, dtype=np.float32)
        grid_obs[t] = np.asarray(grid, dtype=np.float32)
        next_grid_obs[t] = np.asarray(next_grid, dtype=np.float32)

        components = next_info.get("rewards", {})
        actions[t] = action
        rewards[t] = float(reward)
        collision[t] = float(components.get("collision_reward", 0.0))
        high_speed[t] = float(components.get("high_speed_reward", 0.0))
        arrived[t] = float(components.get("arrived_reward", 0.0))
        on_road[t] = float(components.get("on_road_reward", 1.0))
        terminateds[t] = bool(terminated)
        truncateds[t] = bool(truncated)
        dones[t] = bool(done)
        episodes[t] = episode
        steps[t] = episode_step
        num_hidden[t] = int(info["num_hidden"])
        next_num_hidden[t] = int(next_info["num_hidden"])

        episode_step += 1
        obs, info = next_obs, next_info
        kin, lidar, grid = obs
        full_kin = info["full_obs"][0]

        if done:
            episodes_done += 1
            episode += 1
            episode_step = 0
            obs, info = env.reset(seed=episode)
            kin, lidar, grid = obs
            full_kin = info["full_obs"][0]

        if progress is not None:
            progress.update(1)
            if done:
                progress.set_postfix(episodes=episodes_done, refresh=False)
        elif (t + 1) % 1000 == 0 or (t + 1) == total_steps:
            pct = (t + 1) / total_steps * 100
            print(
                f"\rGenerating transitions: {t + 1}/{total_steps} ({pct:5.1f}%) | episodes: {episodes_done}",
                end="",
                flush=True,
            )

    if progress is not None:
        progress.close()
    else:
        print()

    env.close()

    np.savez_compressed(
        out_path,
        obs_kin=obs_kin,
        next_obs_kin=next_obs_kin,
        full_obs_kin=full_obs_kin,
        next_full_obs_kin=next_full_obs_kin,
        lidar=lidar_obs,
        next_lidar=next_lidar_obs,
        occupancy_grid=grid_obs,
        next_occupancy_grid=next_grid_obs,
        action=actions,
        reward=rewards,
        collision=collision,
        high_speed=high_speed,
        arrived=arrived,
        on_road=on_road,
        terminated=terminateds,
        truncated=truncateds,
        done=dones,
        episode=episodes,
        step=steps,
        num_hidden=num_hidden,
        next_num_hidden=next_num_hidden,
    )

    print(f"Saved {total_steps} transitions to {out_path}")


if __name__ == "__main__":
    main()
