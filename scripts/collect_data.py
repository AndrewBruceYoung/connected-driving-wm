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

The four drivers run at the same time (one process each).

Run from the repo folder:
    uv run python -m scripts.collect_data
"""
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from agent.rule_based import FASTER, rule_based_driver
from environment.blocked_view import make_env
from settings import COLLECT_EPISODES_PER_DRIVER, COLLECT_SEED_START

DRIVERS = ["always_go", "no_comm", "oracle", "random"]


def choose_action(driver, obs, info, rng):
    if driver == "always_go":
        return FASTER
    if driver == "no_comm":
        return rule_based_driver(obs)
    if driver == "oracle":
        return rule_based_driver(info["full_obs"])
    return int(rng.integers(0, 3))  # random


def collect(driver):
    env = make_env()
    rng = np.random.default_rng(COLLECT_SEED_START)
    data = {"obs": [], "full_obs": [], "action": [], "reward": [],
            "next_obs": [], "next_full_obs": [], "terminated": [], "crashed": [], "episode": []}

    for episode in range(COLLECT_EPISODES_PER_DRIVER):
        obs, info = env.reset(seed=COLLECT_SEED_START + episode)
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
    start = time.time()
    with ProcessPoolExecutor(max_workers=len(DRIVERS)) as pool:
        results = list(pool.map(collect, DRIVERS))

    # Put all four drivers into one dataset, remembering who drove each step
    merged = {}
    for key in results[0]:
        merged[key] = np.concatenate([r[key] for r in results])
    merged["driver"] = np.concatenate([[d] * len(r["action"]) for d, r in zip(DRIVERS, results)])

    np.savez_compressed("data/world_model_data.npz", **merged)

    print(f"Done in {(time.time() - start) / 60:.1f} minutes")
    for driver, r in zip(DRIVERS, results):
        episodes_crashed = len(np.unique(r["episode"][r["crashed"]]))
        print(f"{driver:>10}: {len(r['action']):>6} steps, "
              f"{episodes_crashed} of {COLLECT_EPISODES_PER_DRIVER} episodes crashed")
    print(f"Total: {len(merged['action'])} steps saved to data/world_model_data.npz")
