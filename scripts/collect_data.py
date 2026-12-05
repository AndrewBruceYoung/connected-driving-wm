"""
collect_data.py
Collect driving experience for training the world model.

Four drivers each play COLLECT_EPISODES_PER_DRIVER episodes, so the world model
sees both careful and risky driving (including crashes):
    - always_go: never yields
    - no_comm:   rule-based driver with the blocked view
    - oracle:    rule-based driver with the full view
    - random:    random actions

For every step we save both the blocked and the full observation, so messages
for any communication level can be built later without collecting again.

The work is split into chunks of COLLECT_CHUNK_EPISODES episodes so it can use many
CPU threads at once. Every episode still has its own fixed seed, so the data is the
same no matter how many workers you use.

Run from the repo folder:
    uv run python -m scripts.collect_data                     (first batch -> data/world_model_data.npz)
    uv run python -m scripts.collect_data --batch 2 --workers 12   (more data, new seeds)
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
    return int(rng.integers(0, 3))  # random


def collect(job):
    """job = (driver, first seed, number of episodes)"""
    driver, first_seed, num_episodes = job
    env = make_env()
    data = {"obs": [], "full_obs": [], "action": [], "reward": [],
            "next_obs": [], "next_full_obs": [], "terminated": [], "crashed": [], "episode": []}

    for episode in range(first_seed, first_seed + num_episodes):
        rng = np.random.default_rng(episode)  # the random driver's choices depend only on the episode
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
            data["terminated"].append(terminated)  # crashed or arrived (not timeouts)
            data["crashed"].append(next_info["crashed"])
            data["episode"].append(episode)

            obs, info = next_obs, next_info
            done = terminated or truncated

    env.close()
    return {key: np.array(value) for key, value in data.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=1, help="batch 1, 2, 3, ... each uses new seeds")
    parser.add_argument("--workers", type=int, default=4, help="how many processes to run at once")
    args = parser.parse_args()

    first_seed = COLLECT_SEED_START + (args.batch - 1) * COLLECT_EPISODES_PER_DRIVER
    out_file = "data/world_model_data.npz" if args.batch == 1 else f"data/world_model_data_batch{args.batch}.npz"

    # split each driver's episodes into chunks
    jobs = []
    for driver in DRIVERS:
        for chunk_start in range(0, COLLECT_EPISODES_PER_DRIVER, COLLECT_CHUNK_EPISODES):
            n = min(COLLECT_CHUNK_EPISODES, COLLECT_EPISODES_PER_DRIVER - chunk_start)
            jobs.append((driver, first_seed + chunk_start, n))

    start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(collect, jobs))

    # Put everything into one dataset, remembering who drove each step
    merged = {}
    for key in results[0]:
        merged[key] = np.concatenate([r[key] for r in results])
    merged["driver"] = np.concatenate([[job[0]] * len(r["action"]) for job, r in zip(jobs, results)])
    np.savez_compressed(out_file, **merged)

    print(f"Done in {(time.time() - start) / 60:.1f} minutes")
    for driver in DRIVERS:
        mine = merged["driver"] == driver
        crashed_episodes = len(np.unique(merged["episode"][mine & merged["crashed"]]))
        print(f"{driver:>10}: {mine.sum():>6} steps, "
              f"{crashed_episodes} of {COLLECT_EPISODES_PER_DRIVER} episodes crashed")
    print(f"Total: {len(merged['action'])} steps saved to {out_file}")
