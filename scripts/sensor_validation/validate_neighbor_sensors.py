"""Run controlled, known-scene checks of the simulated neighbor sensors.

This complements the unit tests with compact summaries of sensor coverage for
both neighbor viewpoints. It creates deterministic synthetic scenes (not random
HighwayEnv episodes) so every expected detection is known in advance.

Run from the repository root:
    uv run python -m scripts.sensor_validation.validate_neighbor_sensors

The script reports:
  * lidar true/false detections for visible, building-blocked, and car-occluded
    targets, using the implementation's angular beam discretization;
  * grid cell/lane coverage for in-range cars on each watched road;
  * simple per-scene pass/fail results.
"""

from __future__ import annotations

import numpy as np

from environment import messages


def vehicle(x, y, vx=0.0, vy=0.0, cos_h=1.0, sin_h=0.0):
    row = np.zeros(messages.NUM_FEATURES, dtype=np.float32)
    row[0] = 1.0
    row[1] = x / messages.SCALE_POS
    row[2] = y / messages.SCALE_POS
    row[3] = vx / messages.SCALE_VEL
    row[4] = vy / messages.SCALE_VEL
    row[5] = cos_h
    row[6] = sin_h
    return row


def scene(*vehicles):
    rows = np.zeros((1 + len(vehicles), messages.NUM_FEATURES), dtype=np.float32)
    for i, row in enumerate(vehicles, start=1):
        rows[i] = row
    return rows


def expected_beam(sensor, target):
    sx, sy = sensor
    dx, dy = target[0] - sx, target[1] - sy
    angle = np.arctan2(dy, dx)
    return int((angle + np.pi) / (2 * np.pi) * messages.LIDAR_BEAMS) % messages.LIDAR_BEAMS


def lidar_report(label, obs, neighbor, target_xy, should_be_visible):
    scan = messages.lidar_message(obs, neighbor)
    distances = scan[: messages.LIDAR_BEAMS]
    beam = expected_beam(messages.NEIGHBOR_POSITION[neighbor], target_xy)
    detected = distances[beam] < 1.0 - 1e-6
    expected = should_be_visible
    print(
        f"  {label:27s} expected={'hit' if expected else 'clear':5s} "
        f"observed={'hit' if detected else 'clear':5s} "
        f"beam={beam:02d} normalized_distance={distances[beam]:.3f} "
        f"{'PASS' if detected == expected else 'FAIL'}"
    )
    return detected == expected


def validate_lidar_for_neighbor(neighbor):
    sx, sy = messages.NEIGHBOR_POSITION[neighbor]
    road = messages.NEIGHBOR_ROAD[neighbor]
    # Place a target toward the road that this neighbor watches and away from
    # building rectangles. The ray test is also printed for reproducibility.
    target_xy = (-35.0, -2.0) if road == "west" else (35.0, -2.0)
    visible_obs = scene(vehicle(*target_xy, vx=3.0 if road == "west" else -3.0))

    # Choose a car behind the west/southwest or east/southeast building from the
    # corresponding north-side observer. We directly check the configured
    # building intersection to avoid assuming a particular drawing convention.
    blocked_target = (-40.0, 25.0) if road == "west" else (40.0, 25.0)
    building_blocked = messages.blocked_by_building(sx, sy, *blocked_target)
    blocked_obs = scene(vehicle(*blocked_target, vy=-3.0))

    # Two cars on one ray: the nearer car must win even if the farther car has
    # a distinct velocity.
    angle = 0.0 if road == "west" else np.pi
    direction = np.array([np.cos(angle), np.sin(angle)])
    near_xy = np.array([sx, sy]) + 25.0 * direction
    far_xy = np.array([sx, sy]) + 40.0 * direction
    layered_obs = scene(
        vehicle(*near_xy, vx=-4.0 * direction[0], vy=-4.0 * direction[1]),
        vehicle(*far_xy, vx=-12.0 * direction[0], vy=-12.0 * direction[1]),
    )
    scan = messages.lidar_message(layered_obs, neighbor)
    beam = expected_beam((sx, sy), near_xy)
    expected_near_distance = 25.0 / messages.LIDAR_RANGE
    first_hit_ok = np.isclose(
        scan[beam], expected_near_distance, atol=1e-6
    )
    expected_closing_speed = 4.0 / messages.SCALE_VEL
    closing_ok = np.isclose(
        scan[messages.LIDAR_BEAMS + beam], expected_closing_speed, atol=1e-6
    )

    print(f"\n{neighbor} lidar (road={road}, sensor=({sx:g}, {sy:g})):")
    visible_ok = lidar_report(
        "target on watched road", visible_obs, neighbor, target_xy, True
    )
    blocked_ok = lidar_report(
        "target behind building", blocked_obs, neighbor, blocked_target, not building_blocked
    )
    print(
        f"  {'near car occludes far car':27s} expected={expected_near_distance:.3f} "
        f"observed={scan[beam]:.3f}; closing={scan[messages.LIDAR_BEAMS + beam]:.3f} "
        f"{'PASS' if first_hit_ok and closing_ok else 'FAIL'}"
    )
    return visible_ok and blocked_ok and first_hit_ok and closing_ok


def validate_grid_for_neighbor(neighbor):
    road = messages.NEIGHBOR_ROAD[neighbor]
    target_x = -23.0 if road == "west" else 23.0
    target_y = -2.0
    row = vehicle(
        target_x, target_y, vx=5.0 if road == "west" else -5.0,
        vy=1.0, cos_h=0.0, sin_h=1.0
    )
    obs = scene(row)
    grid = messages.grid_message(obs, road).reshape(
        messages.GRID_LANES, messages.GRID_CELLS, messages.GRID_FEATURES
    )
    lane = 0 if target_y < 0 else 1
    cell = int((abs(target_x) - messages.BOX) // messages.GRID_CELL_LENGTH)
    expected = np.asarray([1.0, row[3], row[4], row[5], row[6]])
    actual = grid[lane, cell]
    populated = np.count_nonzero(grid[:, :, 0])
    ok = np.allclose(actual, expected) and populated == 1
    print(
        f"\n{neighbor} grid (road={road}): expected lane={lane}, cell={cell}, "
        f"features={expected.tolist()}; observed={actual.tolist()}, "
        f"occupied_cells={populated} {'PASS' if ok else 'FAIL'}"
    )
    return ok


def main():
    outcomes = []
    for neighbor in ("A", "B"):
        outcomes.append(validate_lidar_for_neighbor(neighbor))
        outcomes.append(validate_grid_for_neighbor(neighbor))
    print(f"\nControlled sensor checks: {sum(outcomes)}/{len(outcomes)} passed")
    if not all(outcomes):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
