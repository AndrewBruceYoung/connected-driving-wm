"""
oracle_check.py
First check from the project description: does knowing about the hidden cars
actually help? We run on the same seeds:

    1. always_go: never yields (always FASTER), just a reference point
    2. no_comm:   the rule-based driver sees the blocked observation
                  (cars behind the buildings are hidden)
    3. oracle:    the same driver sees the full observation
                  (as if neighbors told it everything for free)

If the oracle crashes less than no_comm, missing information creates a real gap
and the scenario is worth using for the request policy.

Returns are reported two ways:
    - return:         with our crash penalty (-20), which is what the env gives
    - return_default: with HighwayEnv's original crash penalty (-5), for comparison

Run from the repo folder:
    uv run python -m scripts.oracle_check
"""
import numpy as np
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

from agent.rule_based import FASTER, rule_based_driver
from environment.blocked_view import make_env

NUM_EPISODES = 200


def run_episode(env, seed, mode):
    """mode is 'always_go', 'no_comm' (blocked view), or 'oracle' (full view)."""
    obs, info = env.reset(seed=seed)
    total_reward = 0
    total_reward_default = 0
    steps = 0
    done = False
    while not done:
        if mode == "always_go":
            action = FASTER
        elif mode == "no_comm":
            action = rule_based_driver(obs)
        else:  # oracle
            action = rule_based_driver(info["full_obs"])
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        total_reward_default += info["reward_default_penalty"]
        steps += 1
        done = terminated or truncated

    crashed = info["crashed"]
    arrived = env.unwrapped.has_arrived(env.unwrapped.vehicle)
    return {
        "seed": seed,
        "mode": mode,
        "return": total_reward,
        "return_default": total_reward_default,
        "crashed": crashed,
        "arrived": arrived,
        "timeout": not crashed and not arrived,
        "steps": steps,
    }


env = make_env()
rows = []
MODES = ["always_go", "no_comm", "oracle"]
for mode in MODES:
    for seed in range(NUM_EPISODES):
        rows.append(run_episode(env, seed, mode))
    print(f"finished {mode}")
env.close()

results = pd.DataFrame(rows)
results.to_csv("data/oracle_check.csv", index=False)

summary = results.groupby("mode")[["return", "return_default", "crashed", "arrived", "timeout", "steps"]].mean()
summary = summary.rename(columns={
    "return": "avg_return",
    "return_default": "avg_return_default",
    "crashed": "collision_rate",
    "arrived": "success_rate",
    "timeout": "timeout_rate",
    "steps": "avg_steps",
})
print(f"\nResults over {NUM_EPISODES} seeds:")
print(summary.loc[MODES].round(3))

# Seeds where the two runs ended differently are the interesting ones
no_comm = results[results["mode"] == "no_comm"].set_index("seed")
oracle = results[results["mode"] == "oracle"].set_index("seed")
saved = (no_comm["crashed"] & ~oracle["crashed"]).sum()
hurt = (~no_comm["crashed"] & oracle["crashed"]).sum()
print(f"\nSeeds where no_comm crashed but oracle didn't: {saved}")
print(f"Seeds where oracle crashed but no_comm didn't: {hurt}")
print("\nPer-episode results saved to data/oracle_check.csv")
