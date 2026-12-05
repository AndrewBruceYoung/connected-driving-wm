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

from environment.blocked_view import make_env

NUM_EPISODES = 200
SCALE_POS = 100     # x, y are divided by 100 in the observation
SCALE_VEL = 20      # vx, vy are divided by 20
BOX = 11            # the intersection box goes from -11 to 11 in x and y
WATCH_DISTANCE = 20  # start checking for traffic when we're this close to the box (meters)
GAP_TIME = 4.0      # yield if any car will reach the center within this many seconds

SLOWER, IDLE, FASTER = 0, 1, 2


def rule_based_driver(obs):
    """Simple "stop line" driver:
    - far from the intersection: cruise (IDLE)
    - close to it: slow down if a car is in the box or will get there soon, otherwise go
    - already in the box: keep going (stopping in the middle is worse)
    """
    ego_y = obs[0][2] * SCALE_POS

    if ego_y < BOX:
        return FASTER  # already in the intersection
    if ego_y - BOX > WATCH_DISTANCE:
        return IDLE    # still far away

    for i in range(1, len(obs)):
        if obs[i][0] == 0:
            continue  # empty row (or a hidden car)
        x = obs[i][1] * SCALE_POS
        y = obs[i][2] * SCALE_POS
        vx = obs[i][3] * SCALE_VEL
        vy = obs[i][4] * SCALE_VEL

        # a car is already in the intersection
        if abs(x) < BOX and abs(y) < BOX:
            return SLOWER

        # a car is heading toward the center and will get there soon
        distance = np.sqrt(x**2 + y**2)
        speed = np.sqrt(vx**2 + vy**2)
        moving_toward_center = (x * vx + y * vy) < 0
        if moving_toward_center and speed > 0.5 and distance / speed < GAP_TIME:
            return SLOWER

    return FASTER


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
