"""
check_wrapper.py
Run one episode with the blocked-view wrapper and check which cars get hidden.

Run from the repo folder (the -m is needed so Python can find the environment folder):
    uv run python -m scripts.check_wrapper
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from environment.blocked_view import make_env

env = make_env()
SCALE = 100  # observation x and y are divided by 100

# ---------------------------------------------------------------
# 1. Run one episode (always IDLE) and record what the ego sees
# ---------------------------------------------------------------
obs, info = env.reset(seed=0)
snapshots = [(obs, info["full_obs"])]
step_log = []
step = 0
done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(1)  # IDLE
    step += 1
    snapshots.append((obs, info["full_obs"]))
    step_log.append({
        "step": step,
        "ego_y": info["full_obs"][0][2] * SCALE,
        "cars_total": int(info["full_obs"][:, 0].sum()) - 1,  # minus the ego
        "cars_hidden": info["num_hidden"],
        "reward": reward,
        "crashed": info["crashed"],
    })
    done = terminated or truncated
env.close()

print(pd.DataFrame(step_log).round(2))
print("\nAt reset:", int(snapshots[0][1][:, 0].sum()) - 1, "other cars,",
      "of which hidden:", int(snapshots[0][1][:, 0].sum() - snapshots[0][0][:, 0].sum()))


# ---------------------------------------------------------------
# 2. Draw a few steps: visible cars in blue, hidden cars as red X
# ---------------------------------------------------------------
def draw_step(ax, hidden_obs, full_obs, title):
    # roads (each road is 8 m wide, centered on 0)
    ax.add_patch(Rectangle((-60, -4), 120, 8, color="lightgray"))
    ax.add_patch(Rectangle((-4, -60), 8, 120, color="lightgray"))
    # the buildings on the bottom corners
    if "west" in env.blocked_roads:
        ax.add_patch(Rectangle((-60, 8), 52, 52, color="tan"))
        ax.text(-34, 34, "building", ha="center", va="center")
    if "east" in env.blocked_roads:
        ax.add_patch(Rectangle((8, 8), 52, 52, color="tan"))
        ax.text(34, 34, "building", ha="center", va="center")

    for i in range(len(full_obs)):
        if full_obs[i][0] == 0:
            continue  # empty row
        x = full_obs[i][1] * SCALE
        y = full_obs[i][2] * SCALE
        if i == 0:
            ax.plot(x, y, "s", color="green", markersize=10)
        elif hidden_obs[i][0] == 0:
            ax.plot(x, y, "x", color="red", markersize=10, markeredgewidth=2)
        else:
            ax.plot(x, y, "o", color="tab:blue", markersize=8)

    ax.set_xlim(-60, 60)
    ax.set_ylim(60, -60)  # flip so it matches the rendered screen (south at the bottom)
    ax.set_aspect("equal")
    ax.set_title(title)


num_pics = min(6, len(snapshots))
picks = np.linspace(0, len(snapshots) - 1, num_pics).astype(int)
fig, axes = plt.subplots(1, num_pics, figsize=(3.5 * num_pics, 4))
for ax, i in zip(axes, picks):
    hidden_obs, full_obs = snapshots[i]
    draw_step(ax, hidden_obs, full_obs, f"step {i}")
fig.suptitle("green = ego, blue = visible, red X = hidden behind a building")
plt.tight_layout()
plt.show()
