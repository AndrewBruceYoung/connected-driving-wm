"""
messages.py
What the connected neighbors send when the ego asks them.

    - Neighbor A can see the west road (behind the southwest building)
    - Neighbor B can see the east road (behind the southeast building)

Every message is built from the full observation (info["full_obs"]), which has
the true state of every nearby car. So a new communication level only needs a
new function here, not new data.

Levels, from smallest to largest message:
    - semantic:  2 yes/no labels about the neighbor's road
    - kinematic: exact state of up to 4 cars on the neighbor's road
    - lidar:     the neighbor's lidar scan (distance + closing speed in each direction)
    - grid:      occupancy grid of the neighbor's road (cells with presence, speed, heading)

How each level reaches the world model (see model_inputs at the bottom):
    - semantic, lidar, grid: the reading goes in as a message with two slots, one per neighbor:
                 [got_A, message_A..., got_B, message_B...]  (all zeros if not asked = "unknown")
    - kinematic: the neighbor's car states are put back into the ego's own observation
                 (cooperative perception), and the message is just [got_A, got_B], so the
                 model knows an empty road is really empty and not just hidden
    - none:      the observation as is, message [0, 0]
"""
import numpy as np

from settings import (GRID_CELL_LENGTH, GRID_ROAD_LENGTH, LIDAR_BEAMS, LIDAR_RANGE,
                      MAX_CARS_PER_MESSAGE, SEMANTIC_GAP_TIME)

SCALE_POS = 100
SCALE_VEL = 20
BOX = 11
NUM_FEATURES = 7  # presence, x, y, vx, vy, cos_h, sin_h

NO_REQUEST, ASK_A, ASK_B = 0, 1, 2
NEIGHBOR_ROAD = {"A": "west", "B": "east"}

# Where each neighbor's lidar sits: on the north side of the road it watches, across from the
# building (buildings are on the south corners, y > 8), so it has a clear view of that road.
NEIGHBOR_POSITION = {"A": (-15.0, -15.0), "B": (15.0, -15.0)}

# The two buildings on the south corners, as (x_min, x_max, y_min, y_max) in meters
# (same corners as drawn in scripts/check_wrapper.py, extended out to 100 m).
# A neighbor's lidar beam that passes through a building can't see the car behind it.
BUILDINGS = [(-100.0, -8.0, 8.0, 100.0), (8.0, 100.0, 8.0, 100.0)]

GRID_LANES = 2                                          # the road has 2 lanes
GRID_CELLS = int(GRID_ROAD_LENGTH / GRID_CELL_LENGTH)  # cells along the road
GRID_FEATURES = 5                                       # presence, vx, vy, cos_h, sin_h

# Size of ONE neighbor's message (not counting the got_A / got_B flag)
MESSAGE_SIZE = {
    "none": 0,
    "semantic": 2,
    "kinematic": MAX_CARS_PER_MESSAGE * NUM_FEATURES,
    "full": MAX_CARS_PER_MESSAGE * NUM_FEATURES,  # full = kinematic from both neighbors every step
    "lidar": 2 * LIDAR_BEAMS,                      # distance + closing speed per beam
    "grid": GRID_LANES * GRID_CELLS * GRID_FEATURES,
}

# Bits sent per answered request (semantic labels are 1 bit each, all other numbers are 32-bit floats)
MESSAGE_BITS = {
    "none": 0,
    "semantic": 2,
    "kinematic": MESSAGE_SIZE["kinematic"] * 32,
    "full": MESSAGE_SIZE["full"] * 32,
    "lidar": MESSAGE_SIZE["lidar"] * 32,
    "grid": MESSAGE_SIZE["grid"] * 32,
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


def grid_message(full_obs, road):
    """Occupancy grid of the neighbor's road: GRID_CELL_LENGTH-meter cells from the edge of the
    intersection outward, one row per lane. Each cell holds [presence, vx, vy, cos_h, sin_h]
    of the car in it (all zeros if empty). Positions are only known to the nearest cell."""
    grid = np.zeros((GRID_LANES, GRID_CELLS, GRID_FEATURES))
    for row in cars_on_road(full_obs, road):
        x = row[1] * SCALE_POS
        y = row[2] * SCALE_POS
        cell = int((abs(x) - BOX) // GRID_CELL_LENGTH)  # how far out from the intersection
        if cell >= GRID_CELLS:
            continue  # beyond the grid
        lane = 0 if y < 0 else 1
        grid[lane, cell] = [1.0, row[3], row[4], row[5], row[6]]  # speeds and heading already scaled
    return grid.flatten()


def blocked_by_building(x0, y0, x1, y1):
    """True if the straight line from (x0, y0) to (x1, y1) passes through a building.
    Checks points every 0.5 m along the line."""
    num_points = int(np.hypot(x1 - x0, y1 - y0) / 0.5) + 2
    t = np.linspace(0.0, 1.0, num_points)
    xs = x0 + t * (x1 - x0)
    ys = y0 + t * (y1 - y0)
    for x_min, x_max, y_min, y_max in BUILDINGS:
        if np.any((xs > x_min) & (xs < x_max) & (ys > y_min) & (ys < y_max)):
            return True
    return False


def lidar_message(full_obs, neighbor):
    """The neighbor's lidar: LIDAR_BEAMS beams spread evenly around it. Each beam reports the
    distance to the closest car in that direction and how fast that car is closing in on the
    sensor. Like a real lidar, a beam only sees the first car, not the ones behind it, and
    it can't see through the buildings."""
    sensor_x, sensor_y = NEIGHBOR_POSITION[neighbor]
    distances = np.full(LIDAR_BEAMS, LIDAR_RANGE)  # nothing seen = max range
    closing_speeds = np.zeros(LIDAR_BEAMS)
    for row in full_obs:
        if row[0] == 0:
            continue  # empty row
        dx = row[1] * SCALE_POS - sensor_x
        dy = row[2] * SCALE_POS - sensor_y
        distance = np.sqrt(dx**2 + dy**2)
        if distance > LIDAR_RANGE or distance < 1e-6:
            continue
        if blocked_by_building(sensor_x, sensor_y, sensor_x + dx, sensor_y + dy):
            continue  # a building is in the way
        angle = np.arctan2(dy, dx)  # -pi to pi
        beam = int((angle + np.pi) / (2 * np.pi) * LIDAR_BEAMS) % LIDAR_BEAMS
        if distance < distances[beam]:
            distances[beam] = distance
            vx, vy = row[3] * SCALE_VEL, row[4] * SCALE_VEL
            closing_speeds[beam] = -(vx * dx + vy * dy) / distance  # positive = coming closer
    return np.concatenate([distances / LIDAR_RANGE, closing_speeds / SCALE_VEL])


def neighbor_message(level, full_obs, neighbor):
    road = NEIGHBOR_ROAD[neighbor]
    if level == "semantic":
        return semantic_message(full_obs, road)
    if level in ["kinematic", "full"]:
        return kinematic_message(full_obs, road)
    if level == "grid":
        return grid_message(full_obs, road)
    if level == "lidar":
        return lidar_message(full_obs, neighbor)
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
    if level in ("semantic", "lidar", "grid"):
        return 2 * (1 + MESSAGE_SIZE[level])
    return 2  # none and kinematic: just [got_A, got_B]


def model_inputs(level, obs, full_obs, ask_a, ask_b):
    """Returns (observation, message vector) to feed the world model."""
    if level in ("semantic", "lidar", "grid"):
        return obs, make_message(level, full_obs, ask_a, ask_b)
    if level == "kinematic":
        flags = np.array([float(ask_a), float(ask_b)])
        return fuse_into_observation(obs, full_obs, ask_a, ask_b), flags
    return obs, np.zeros(2)  # none
