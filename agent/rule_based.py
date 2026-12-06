"""
rule_based.py
A simple hand-written "stop line" driver. We use it for the oracle check
and to collect driving data for the world model. It is NOT our learned agent.
"""
import numpy as np

SCALE_POS = 100     # x, y are divided by 100 in the observation
SCALE_VEL = 20      # vx, vy are divided by 20
BOX = 11            # the intersection box goes from -11 to 11 in x and y
WATCH_DISTANCE = 20  # start checking for traffic when we're this close to the box (meters)
GAP_TIME = 4.0      # yield if any car will reach the center within this many seconds

SLOWER, IDLE, FASTER = 0, 1, 2


def rule_based_driver(obs, warned=False):
    """Simple "stop line" driver:
    - far from the intersection: cruise (IDLE)
    - close to it: slow down if a car is in the box or will get there soon, otherwise go
    - already in the box: keep going (stopping in the middle is worse)
    warned: a neighbor said a car will reach the intersection soon (semantic message);
            treated like seeing that car yourself
    """
    ego_y = obs[0][2] * SCALE_POS

    if ego_y < BOX:
        return FASTER  # already in the intersection
    if ego_y - BOX > WATCH_DISTANCE:
        return IDLE    # still far away
    if warned:
        return SLOWER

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
