"""
messages.py
What the connected neighbors send when the ego asks them.

    - Neighbor A can see the west road (behind the southwest building)
    - Neighbor B can see the east road (behind the southeast building)

Every message is built from the full observation (info["full_obs"]), which has
the true state of every nearby car. So a new communication level only needs a
new function here, not new data.

How each level reaches the world model (see model_inputs at the bottom):
    - semantic:  the labels go in as a message with two slots, one per neighbor:
                 [got_A, labels_A..., got_B, labels_B...]  (all zeros if not asked = "unknown")
    - kinematic: the neighbor's car states are put back into the ego's own observation
                 (cooperative perception), and the message is just [got_A, got_B], so the
                 model knows an empty road is really empty and not just hidden
    - none:      the observation as is, message [0, 0]
"""
import numpy as np

from settings import MAX_CARS_PER_MESSAGE, SEMANTIC_GAP_TIME

SCALE_POS = 100
SCALE_VEL = 20
BOX = 11
NUM_FEATURES = 7  # presence, x, y, vx, vy, cos_h, sin_h

NO_REQUEST, ASK_A, ASK_B = 0, 1, 2
NEIGHBOR_ROAD = {"A": "west", "B": "east"}

# Size of ONE neighbor's message (not counting the got_A / got_B flag)
MESSAGE_SIZE = {
    "none": 0,
    "semantic": 2,
    "kinematic": MAX_CARS_PER_MESSAGE * NUM_FEATURES,
    "full": MAX_CARS_PER_MESSAGE * NUM_FEATURES,  # full = kinematic from both neighbors every step
}

# Bits sent per answered request (kinematic numbers are 32-bit floats)
MESSAGE_BITS = {
    "none": 0,
    "semantic": 2,
    "kinematic": MAX_CARS_PER_MESSAGE * NUM_FEATURES * 32,
    "full": MAX_CARS_PER_MESSAGE * NUM_FEATURES * 32,
}


def car_indices_on_road(full_obs, road):
    """Row numbers in full_obs of the cars on the west or east road, closest to the intersection first."""
    indices = []
    for i in range(1, len(full_obs)):  # row 0 is the ego
        row = full_obs[i]
        if row[0] == 0:
            continue  # empty row
        x = row[1] * SCALE_POS
        y = row[2] * SCALE_POS
        if abs(y) > 4:
            continue  # not on the horizontal road
        if road == "west" and x < -BOX:
            indices.append(i)
        if road == "east" and x > BOX:
            indices.append(i)
    indices.sort(key=lambda i: abs(full_obs[i][1]))  # closest to the center first
    return indices


def cars_on_road(full_obs, road):
    """Rows of full_obs for the cars on the west or east road, closest to the intersection first."""
    return [full_obs[i] for i in car_indices_on_road(full_obs, road)]


def kinematic_message(full_obs, road):
    """The full state (presence, x, y, vx, vy, cos_h, sin_h) of up to MAX_CARS_PER_MESSAGE cars."""
    message = np.zeros((MAX_CARS_PER_MESSAGE, NUM_FEATURES))
    rows = cars_on_road(full_obs, road)[:MAX_CARS_PER_MESSAGE]
    for i, row in enumerate(rows):
        message[i] = row
    return message.flatten()


def semantic_message(full_obs, road):
    """Two yes/no labels: [is there a car on my road?, will one reach the intersection soon?]"""
    rows = cars_on_road(full_obs, road)
    car_present = 1.0 if len(rows) > 0 else 0.0

    arriving_soon = 0.0
    for row in rows:
        x, y = row[1] * SCALE_POS, row[2] * SCALE_POS
        vx, vy = row[3] * SCALE_VEL, row[4] * SCALE_VEL
        distance = np.sqrt(x**2 + y**2)
        speed = np.sqrt(vx**2 + vy**2)
        moving_toward_center = (x * vx + y * vy) < 0
        if moving_toward_center and speed > 0.5 and distance / speed < SEMANTIC_GAP_TIME:
            arriving_soon = 1.0
    return np.array([car_present, arriving_soon])


def neighbor_message(level, full_obs, neighbor):
    road = NEIGHBOR_ROAD[neighbor]
    if level == "semantic":
        return semantic_message(full_obs, road)
    if level in ["kinematic", "full"]:
        return kinematic_message(full_obs, road)
    return np.zeros(0)  # level "none"


def make_message(level, full_obs, ask_a, ask_b):
    """Build the two-slot message the world model sees: [got_A, msg_A..., got_B, msg_B...]."""
    size = MESSAGE_SIZE[level]
    slot_a = np.zeros(1 + size)
    slot_b = np.zeros(1 + size)
    if ask_a:
        slot_a[0] = 1.0
        slot_a[1:] = neighbor_message(level, full_obs, "A")
    if ask_b:
        slot_b[0] = 1.0
        slot_b[1:] = neighbor_message(level, full_obs, "B")
    return np.concatenate([slot_a, slot_b])


def message_for_request(level, full_obs, request):
    """Message for a request action: 0 = no request, 1 = ask A, 2 = ask B.
    The "full" level ignores the request and always gets both neighbors."""
    if level == "full":
        return make_message(level, full_obs, ask_a=True, ask_b=True)
    return make_message(level, full_obs, ask_a=(request == ASK_A), ask_b=(request == ASK_B))


def message_vector_size(level):
    return 2 * (1 + MESSAGE_SIZE[level])


# ---------------------------------------------------------------
# What the world model actually receives
# ---------------------------------------------------------------
def fuse_into_observation(obs, full_obs, ask_a, ask_b):
    """Cooperative perception: copy the cars a neighbor reported back into the ego's observation.
    Hidden cars are zeroed in place, so their row in obs lines up with their row in full_obs."""
    fused = obs.copy()
    for neighbor, asked in (("A", ask_a), ("B", ask_b)):
        if not asked:
            continue
        for i in car_indices_on_road(full_obs, NEIGHBOR_ROAD[neighbor])[:MAX_CARS_PER_MESSAGE]:
            fused[i] = full_obs[i]
    return fused


def model_message_size(level):
    """Length of the message vector the world model takes for this level."""
    if level == "semantic":
        return 2 * (1 + MESSAGE_SIZE["semantic"])
    return 2  # none and kinematic: just [got_A, got_B]


def model_inputs(level, obs, full_obs, ask_a, ask_b):
    """Returns (observation, message vector) to feed the world model."""
    if level == "semantic":
        return obs, make_message("semantic", full_obs, ask_a, ask_b)
    if level == "kinematic":
        flags = np.array([float(ask_a), float(ask_b)])
        return fuse_into_observation(obs, full_obs, ask_a, ask_b), flags
    return obs, np.zeros(2)  # none
