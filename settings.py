"""
settings.py
Experiment settings shared by every script, so every communication level
is trained and evaluated under exactly the same conditions.

(Environment settings like episode length and the crash penalty live in
environment/blocked_view.py, next to the environment code.)
"""

# ---------------- Communication ----------------
# Levels we evaluate. "none" and "full" are the no-communication and
# full-communication baselines. More levels (occupancy grid, lidar) can be added later.
COMM_LEVELS = ["none", "semantic", "kinematic", "full"]

# A kinematic message describes at most this many cars on the neighbor's road
MAX_CARS_PER_MESSAGE = 4

# Semantic message: "a car will reach the intersection within this many seconds"
SEMANTIC_GAP_TIME = 4.0

# ---------------- Seeds ----------------
# World-model training data uses different seeds than evaluation,
# so we never evaluate on the exact traffic the model was trained on.
COLLECT_SEED_START = 10_000
COLLECT_EPISODES_PER_DRIVER = 500

EVAL_SEED_START = 0
NUM_EVAL_EPISODES = 200
