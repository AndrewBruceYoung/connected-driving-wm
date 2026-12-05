"""
messages.py
What the connected neighbors send when the ego asks them.

    - Neighbor A can see the west road (behind the southwest building)
    - Neighbor B can see the east road (behind the southeast building)

Every message is built from the full observation (info["full_obs"]), which has
the true state of every nearby car. So a new communication level only needs a
new function here, not new data.

The message the world model receives always has two slots, one per neighbor:
    [got_A, message_A..., got_B, message_B...]
If a neighbor wasn't asked this step, its slot is all zeros ("unknown").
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


def cars_on_road(full_obs, road):
    """Rows of full_obs for the cars on the west or east road, closest to the intersection first."""
    rows = []
    for i in range(1, len(full_obs)):  # row 0 is the ego
        row = full_obs[i]
        if row[0] == 0:
            continue  # empty row
        x = row[1] * SCALE_POS
        y = row[2] * SCALE_POS
        if abs(y) > 4:
            continue  # not on the horizontal road
        if road == "west" and x < -BOX:
            rows.append(row)
        if road == "east" and x > BOX:
            rows.append(row)
    rows.sort(key=lambda r: abs(r[1]))  # closest to the center first
    return rows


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
