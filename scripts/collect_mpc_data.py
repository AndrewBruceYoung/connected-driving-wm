"""
collect_mpc_data.py
Second round of world-model data, collected with the MPC planner itself driving.

The first world model was trained on data from the rule-based and random drivers,
but the planner gets itself into different situations (for example, entering the
intersection at different times). Collecting data with the planner and retraining
on everything teaches the model about the situations the planner actually visits.
This is the usual loop in model-based RL: collect, train, plan, collect again.

Two planners drive (one process each):
    - mpc_none:      planner with the no-message world model
    - mpc_kinematic: planner with the kinematic world model, making random requests
With probability MPC_DATA_RANDOM_ACTION a random action is taken instead, for variety.

Run from the repo folder (after train_world_model has been run once):
    uv run python -m scripts.collect_mpc_data
Then run train_world_model again; it uses both data files.
"""
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from agent.connected_agent import can_request, load_planner, plan_with_request
from environment.blocked_view import make_env
from settings import MPC_DATA_EPISODES_PER_PLANNER, MPC_DATA_RANDOM_ACTION, MPC_DATA_SEED_START

PLANNERS = ["mpc_none", "mpc_kinematic"]


def collect(planner_name):
    torch.set_num_threads(1)
    level = planner_name.replace("mpc_", "")
    planner = load_planner(level)
    env = make_env()
    rng = np.random.default_rng(MPC_DATA_SEED_START)
    data = {"obs": [], "full_obs": [], "action": [], "reward": [],
            "next_obs": [], "next_full_obs": [], "terminated": [], "crashed": [], "episode": []}

    for episode in range(MPC_DATA_EPISODES_PER_PLANNER):
        obs, info = env.reset(seed=MPC_DATA_SEED_START + episode)
        done = False
        while not done:
            request = int(rng.integers(0, 4)) if (level != "none" and can_request(obs)) else 0
            action, _ = plan_with_request(planner, level, obs, info["full_obs"], request)
            if rng.random() < MPC_DATA_RANDOM_ACTION:
                action = int(rng.integers(0, 3))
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
            done = terminated or truncated

    env.close()
    return {key: np.array(value) for key, value in data.items()}


if __name__ == "__main__":
    start = time.time()
    with ProcessPoolExecutor(max_workers=len(PLANNERS)) as pool:
        results = list(pool.map(collect, PLANNERS))

    merged = {}
    for key in results[0]:
        merged[key] = np.concatenate([r[key] for r in results])
    merged["driver"] = np.concatenate([[p] * len(r["action"]) for p, r in zip(PLANNERS, results)])
    np.savez_compressed("data/world_model_data_mpc.npz", **merged)

    print(f"Done in {(time.time() - start) / 60:.1f} minutes")
    for name, r in zip(PLANNERS, results):
        episodes_crashed = len(np.unique(r["episode"][r["crashed"]]))
        print(f"{name:>14}: {len(r['action']):>6} steps, "
              f"{episodes_crashed} of {MPC_DATA_EPISODES_PER_PLANNER} episodes crashed")
    print(f"Total: {len(merged['action'])} steps saved to data/world_model_data_mpc.npz")
