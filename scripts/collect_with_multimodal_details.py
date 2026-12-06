"""
collect_with_multimodal_details.py
Collect v2 transitions with lidar/grid and decomposed reward fields.

The four drivers run in chunks so collection can use several CPU workers. Each
episode has a fixed seed, independent of chunk/worker assignment.

Run from the repo folder:
    uv run python -m scripts.collect_with_multimodal_details --steps 10000
    uv run python -m scripts.collect_with_multimodal_details --episodes-per-driver 500
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from agent.rule_based import FASTER, rule_based_driver
from environment.blocked_view import make_env
from settings import COLLECT_CHUNK_EPISODES, COLLECT_EPISODES_PER_DRIVER, COLLECT_SEED_START


DRIVERS = ["always_go", "no_comm", "oracle", "random"]


def choose_action(driver, obs, info, rng):
    if driver == "always_go":
        return FASTER
    if driver == "no_comm":
        return rule_based_driver(obs)
    if driver == "oracle":
        return rule_based_driver(info["full_obs"])
    return int(rng.integers(0, 3))


def collect(job):
    """job = (driver, first episode seed, number of episodes)."""
    driver, first_seed, num_episodes = job
    env = make_env()
    data = {
        "obs": [],
        "full_obs": [],
        "action": [],
        "reward": [],
        "next_obs": [],
        "next_full_obs": [],
        "terminated": [],
        "crashed": [],
        "episode": [],
    }

    try:
        for episode in range(first_seed, first_seed + num_episodes):
            rng = np.random.default_rng(episode)
            obs, info = env.reset(seed=episode)
            done = False
            while not done:
                action = choose_action(driver, obs, info, rng)
                next_obs, reward, terminated, truncated, next_info = env.step(action)

                data["obs"].append(obs)
                data["full_obs"].append(info["full_obs"])
                data["action"].append(action)
                data["reward"].append(reward)
                data["next_obs"].append(next_obs)
                data["next_full_obs"].append(next_info["full_obs"])
                data["terminated"].append(terminated)
                data["crashed"].append(next_info["crashed"])
                data["episode"].append(episode)

                obs, info = next_obs, next_info
                done = bool(terminated or truncated)
    finally:
        env.close()

    return {key: np.asarray(value) for key, value in data.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Collect v2 transitions with lidar/grid and reward decomposition."
    )
    parser.add_argument("--batch", type=int, default=1, help="Batch 1, 2, ...; later batches use new seeds.")
    parser.add_argument("--workers", type=int, default=4, help="Maximum number of worker processes.")
    args = parser.parse_args()
    if args.batch < 1 or args.workers < 1:
        parser.error("--batch and --workers must be positive")

    first_seed = COLLECT_SEED_START + (args.batch - 1) * COLLECT_EPISODES_PER_DRIVER
    out_file = (
        "data/world_model_data.npz"
        if args.batch == 1
        else f"data/world_model_data_batch{args.batch}.npz"
    )
    jobs = []
    for driver in DRIVERS:
        for offset in range(0, COLLECT_EPISODES_PER_DRIVER, COLLECT_CHUNK_EPISODES):
            count = min(COLLECT_CHUNK_EPISODES, COLLECT_EPISODES_PER_DRIVER - offset)
            jobs.append((driver, first_seed + offset, count))

    start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(collect, jobs))

    merged = {}
    for key in results[0]:
        merged[key] = np.concatenate([result[key] for result in results])
    merged["driver"] = np.concatenate(
        [[job[0]] * len(result["action"]) for job, result in zip(jobs, results)]
    )
    np.savez_compressed(out_file, **merged)

    print(f"Done in {(time.time() - start) / 60:.1f} minutes")
    for driver in DRIVERS:
        mask = merged["driver"] == driver
        crashed_episodes = len(np.unique(merged["episode"][mask & merged["crashed"]]))
        print(
            f"{driver:>10}: {int(mask.sum()):>6} steps, "
            f"{crashed_episodes} of {COLLECT_EPISODES_PER_DRIVER} episodes crashed"
        )
    print(f"Total: {len(merged['action'])} steps saved to {out_file}")
