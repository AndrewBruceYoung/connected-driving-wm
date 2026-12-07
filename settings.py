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
COMM_LEVELS = ["none", "semantic", "kinematic", "lidar", "grid", "full"]

# A kinematic message describes at most this many cars on the neighbor's road
MAX_CARS_PER_MESSAGE = 4

# Semantic message: "a car will reach the intersection within this many seconds"
SEMANTIC_GAP_TIME = 4.0

# Occupancy-grid message: the neighbor's road split into cells of this length (meters),
# covering this far out from the edge of the intersection
GRID_CELL_LENGTH = 5.0
GRID_ROAD_LENGTH = 90.0

# Lidar message: number of beams around the neighbor's sensor, and how far it sees (meters)
LIDAR_BEAMS = 64
LIDAR_RANGE = 80.0

# ---------------- Seeds ----------------
# World-model training data uses different seeds than evaluation,
# so we never evaluate on the exact traffic the model was trained on.
COLLECT_SEED_START = 10_000
COLLECT_EPISODES_PER_DRIVER = 500
COLLECT_CHUNK_EPISODES = 50  # episodes per parallel job

EVAL_SEED_START = 0
NUM_EVAL_EPISODES = 200

# ---------------- World model ----------------
# One model per level; "full" reuses the kinematic model
WM_LEVELS = ["none", "semantic", "kinematic", "lidar", "grid"]
WM_LATENT_SIZE = 32
WM_HIDDEN_SIZE = 128
WM_LEARNING_RATE = 1e-3
WM_BATCH_SIZE = 256
WM_EPOCHS = 30
WM_HORIZON = 5        # how many steps ahead the model is trained to imagine (same as the planner)
WM_CRASH_WEIGHT = 10.0  # crashes are rare, so each crash counts 10x in the crash loss
WM_SEED = 0

# ---------------- Planner ----------------
MPC_HORIZON = 5  # 3^5 = 243 action sequences checked every step
MPC_RISK_AVERSION = 1.0  # multiplies predicted crash odds; chosen by scripts/tune_planner.py
TUNE_SEED_START = 1_000  # planner tuning seeds (separate from evaluation seeds 0-199)
TUNE_EPISODES = 60

# ---------------- Request policy (DQN) ----------------
REQUEST_LEVELS = ["semantic", "kinematic", "lidar", "grid"]  # levels where the ego can make requests
RULE_LEVELS = ["rule_semantic", "rule_kinematic"]  # same requests, but the rule-based driver drives
REQUEST_COSTS = [0.0, 0.1, 0.3, 1.0, 3.0]  # cost c per request (per-step driving reward is at most 1)
DQN_SEEDS = [0, 1, 2]                       # each (level, cost) is trained 3 times
DQN_TRAIN_EPISODES = 300
RULE_DQN_LONG_EPISODES = 2_000             # longer training, rule-based driver only (it is fast)
DQN_TRAIN_SEED_START = 50_000               # training traffic, separate from all other seeds
DQN_HIDDEN_SIZE = 64
DQN_LEARNING_RATE = 1e-3
DQN_GAMMA = 0.99
DQN_BATCH_SIZE = 64
DQN_BUFFER_SIZE = 10_000
DQN_TARGET_UPDATE = 200          # copy the network to the target network every this many updates
DQN_EPSILON_END = 0.05
DQN_EPSILON_DECAY_FRACTION = 0.6  # epsilon goes from 1 to 0.05 over the first 60% of training

# Second round of world-model data, collected with the planner itself driving
MPC_DATA_SEED_START = 30_000
MPC_DATA_EPISODES_PER_PLANNER = 400
MPC_DATA_RANDOM_ACTION = 0.1  # chance of a random action, for variety
