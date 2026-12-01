"""
explore_env.py
Look around HighwayEnv's intersection-v0 before we build the blocked-view wrapper.

Run from the repo folder:
    uv run python scripts/explore_env.py
"""
import gymnasium as gym
import highway_env  # importing this registers the highway-env environments
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# show every column when printing tables
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

env = gym.make("intersection-v0", render_mode="rgb_array")
config = env.unwrapped.config


# ---------------------------------------------------------------
# 1. Default config (the settings we can change later)
# ---------------------------------------------------------------
print("========== 1. CONFIG ==========")
keys_to_show = [
    "duration",               # episode length in seconds (1 decision per second)
    "policy_frequency",       # decisions per second
    "simulation_frequency",   # physics steps per second
    "initial_vehicle_count",  # cars placed at the start
    "spawn_probability",      # chance a new car spawns each step
    "destination",            # where the ego car is trying to go
    "collision_reward",
    "high_speed_reward",
    "arrived_reward",
    "reward_speed_range",
    "normalize_reward",
]
for key in keys_to_show:
    print(f"{key}: {config[key]}")
print("observation config:", config["observation"])


# ---------------------------------------------------------------
# 2. Action space
# ---------------------------------------------------------------
print("\n========== 2. ACTIONS ==========")
print("action space:", env.action_space)
print("action meanings:", env.unwrapped.action_type.actions)


# ---------------------------------------------------------------
# 3. What the observation looks like
# ---------------------------------------------------------------
print("\n========== 3. OBSERVATION ==========")
observation, info = env.reset(seed=0)
features = config["observation"]["features"]
print("observation shape:", observation.shape, "(rows = vehicles, columns = features)")

obs_table = pd.DataFrame(observation.astype(float), columns=features)
print("\nRaw observation (normalized, row 0 is the ego car):")
print(obs_table.round(3))

# The numbers are scaled to [-1, 1] using features_range.
# Undo that so we can read them in meters and m/s.
ranges = config["observation"]["features_range"]
obs_meters = obs_table.copy()
obs_meters["x"] = obs_table["x"] * ranges["x"][1]
obs_meters["y"] = obs_table["y"] * ranges["y"][1]
obs_meters["vx"] = obs_table["vx"] * ranges["vx"][1]
obs_meters["vy"] = obs_table["vy"] * ranges["vy"][1]
print("\nSame observation in meters and m/s (empty rows have presence = 0):")
print(obs_meters[obs_meters["presence"] == 1].round(2))


# ---------------------------------------------------------------
# 4. Every vehicle in the simulator (not just what the ego sees)
# ---------------------------------------------------------------
print("\n========== 4. ALL VEHICLES IN THE SIMULATOR ==========")
ego = env.unwrapped.vehicle
rows = []
for vehicle in env.unwrapped.road.vehicles:
    rows.append({
        "ego": vehicle is ego,
        "x": vehicle.position[0],
        "y": vehicle.position[1],
        "speed": vehicle.speed,
        "heading_deg": np.degrees(vehicle.heading),
        "lane": vehicle.lane_index[:2],  # (from node, to node)
    })
print(pd.DataFrame(rows).round(2))
print("\nNode names: o = outer, ir/il = inner, 0 = south, 1 = west, 2 = north, 3 = east")
print("ego route:", [lane[:2] for lane in ego.route])


# ---------------------------------------------------------------
# 5. One episode where the ego always picks IDLE
# ---------------------------------------------------------------
print("\n========== 5. ONE EPISODE (always IDLE) ==========")
observation, info = env.reset(seed=0)
frames = [env.render()]
step_log = []
step = 0
done = False
while not done:
    action = 1  # IDLE
    observation, reward, terminated, truncated, info = env.step(action)
    step += 1
    step_log.append({
        "step": step,
        "reward": reward,
        "speed": info["speed"],
        "crashed": info["crashed"],
        "arrived": env.unwrapped.has_arrived(env.unwrapped.vehicle),
        **info["rewards"],  # the reward broken into its parts
    })
    frames.append(env.render())
    done = terminated or truncated

print(pd.DataFrame(step_log).round(3))
if info["crashed"]:
    print("Episode ended: CRASHED")
elif env.unwrapped.has_arrived(env.unwrapped.vehicle):
    print("Episode ended: ARRIVED")
else:
    print("Episode ended: ran out of time")


# ---------------------------------------------------------------
# 6. How often does a random driver crash or make it through?
# ---------------------------------------------------------------
print("\n========== 6. 50 EPISODES WITH RANDOM ACTIONS ==========")
num_episodes = 50
results = {"crashed": 0, "arrived": 0, "timeout": 0}
total_returns = []
for episode in range(num_episodes):
    observation, info = env.reset(seed=episode)
    total_reward = 0
    done = False
    while not done:
        action = env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated

    if info["crashed"]:
        results["crashed"] += 1
    elif env.unwrapped.has_arrived(env.unwrapped.vehicle):
        results["arrived"] += 1
    else:
        results["timeout"] += 1
    total_returns.append(total_reward)

print(results)
print(f"average return: {np.mean(total_returns):.2f}")

env.close()


# ---------------------------------------------------------------
# 7. Pictures of the IDLE episode from section 5
# ---------------------------------------------------------------
num_pics = min(6, len(frames))
picks = np.linspace(0, len(frames) - 1, num_pics).astype(int)
fig, axes = plt.subplots(1, num_pics, figsize=(3 * num_pics, 3.5))
for ax, i in zip(axes, picks):
    ax.imshow(frames[i])
    ax.set_title(f"step {i}")
    ax.axis("off")
fig.suptitle("intersection-v0, ego (green) always IDLE")
plt.tight_layout()
plt.show()
