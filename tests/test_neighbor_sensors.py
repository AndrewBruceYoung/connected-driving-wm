"""Deterministic geometry checks for neighbor lidar and occupancy-grid messages."""

from __future__ import annotations

import unittest

import numpy as np

from environment import messages


def vehicle(x, y, vx=0.0, vy=0.0, cos_h=1.0, sin_h=0.0):
    """Build one normalized kinematics row in [presence,x,y,vx,vy,cos,sin] format."""
    return np.asarray(
        [
            1.0,
            x / messages.SCALE_POS,
            y / messages.SCALE_POS,
            vx / messages.SCALE_VEL,
            vy / messages.SCALE_VEL,
            cos_h,
            sin_h,
        ],
        dtype=np.float32,
    )


class NeighborLidarTests(unittest.TestCase):
    def test_beam_returns_nearest_car_and_hides_car_behind_it(self):
        sensor_x, sensor_y = messages.NEIGHBOR_POSITION["A"]
        angle = 0.0  # beam pointing east
        x1 = sensor_x + 25.0
        x2 = sensor_x + 40.0
        y = sensor_y
        obs = np.zeros((3, messages.NUM_FEATURES), dtype=np.float32)
        obs[1] = vehicle(x1, y, vx=-4.0)
        obs[2] = vehicle(x2, y, vx=-12.0)

        scan = messages.lidar_message(obs, "A")
        distances = scan[: messages.LIDAR_BEAMS]
        closing = scan[messages.LIDAR_BEAMS :]
        beam = int((angle + np.pi) / (2 * np.pi) * messages.LIDAR_BEAMS) % messages.LIDAR_BEAMS

        self.assertAlmostEqual(distances[beam], 25.0 / messages.LIDAR_RANGE, places=5)
        self.assertAlmostEqual(closing[beam], 4.0 / messages.SCALE_VEL, places=5)

    def test_beam_does_not_report_car_behind_building(self):
        # A is north of the southwest building; this ray crosses the building
        # before reaching the car on its far side.
        sensor_x, sensor_y = messages.NEIGHBOR_POSITION["A"]
        obs = np.zeros((2, messages.NUM_FEATURES), dtype=np.float32)
        obs[1] = vehicle(-40.0, 25.0, vx=0.0, vy=-3.0)

        scan = messages.lidar_message(obs, "A")

        self.assertTrue(messages.blocked_by_building(sensor_x, sensor_y, -40.0, 25.0))
        self.assertAlmostEqual(float(scan[: messages.LIDAR_BEAMS].max()), 1.0)
        np.testing.assert_array_equal(scan[messages.LIDAR_BEAMS :], 0.0)

    def test_unblocked_car_is_detected_and_outputs_are_bounded(self):
        obs = np.zeros((2, messages.NUM_FEATURES), dtype=np.float32)
        obs[1] = vehicle(-35.0, -2.0, vx=8.0, vy=0.0)

        scan = messages.lidar_message(obs, "A")

        distances = scan[: messages.LIDAR_BEAMS]
        closing = scan[messages.LIDAR_BEAMS :]
        self.assertLess(float(distances.min()), 1.0)
        self.assertTrue(np.all((distances >= 0.0) & (distances <= 1.0)))
        self.assertTrue(np.all(np.isfinite(scan)))
        self.assertTrue(np.any(closing != 0.0))

    def test_neighbor_slots_only_populate_requested_sensor(self):
        obs = np.zeros((2, messages.NUM_FEATURES), dtype=np.float32)
        obs[1] = vehicle(-35.0, -2.0, vx=8.0)
        msg = messages.make_message("lidar", obs, ask_a=True, ask_b=False)
        slot_size = 1 + messages.MESSAGE_SIZE["lidar"]

        self.assertEqual(msg.shape, (2 * slot_size,))
        self.assertEqual(msg[0], 1.0)
        self.assertTrue(np.any(msg[1:slot_size] != 0.0))
        np.testing.assert_array_equal(msg[slot_size:], 0.0)


class NeighborGridTests(unittest.TestCase):
    def test_grid_places_cars_in_lane_and_distance_cell(self):
        obs = np.zeros((3, messages.NUM_FEATURES), dtype=np.float32)
        # 11 m box edge + 12 m => cell 2 (5 m cells); y<0 is lane 0.
        obs[1] = vehicle(-23.0, -2.0, vx=5.0, vy=1.0, cos_h=0.0, sin_h=1.0)
        # East road, y>0 => lane 1, 21 m from the box edge => cell 4.
        obs[2] = vehicle(32.0, 2.0, vx=-3.0, vy=0.0, cos_h=-1.0, sin_h=0.0)

        west_grid = messages.grid_message(obs, "west").reshape(
            messages.GRID_LANES, messages.GRID_CELLS, messages.GRID_FEATURES
        )
        east_grid = messages.grid_message(obs, "east").reshape(
            messages.GRID_LANES, messages.GRID_CELLS, messages.GRID_FEATURES
        )

        self.assertEqual(west_grid.shape, (2, 18, 5))
        np.testing.assert_allclose(west_grid[0, 2], [1.0, 5.0 / 20, 1.0 / 20, 0.0, 1.0])
        np.testing.assert_allclose(east_grid[1, 4], [1.0, -3.0 / 20, 0.0, -1.0, 0.0])
        self.assertEqual(float(west_grid.sum(axis=-1).astype(bool).sum()), 1.0)
        self.assertEqual(float(east_grid.sum(axis=-1).astype(bool).sum()), 1.0)

    def test_empty_grid_is_all_zeros_and_message_size_matches(self):
        obs = np.zeros((1, messages.NUM_FEATURES), dtype=np.float32)

        grid = messages.grid_message(obs, "west")

        self.assertEqual(grid.size, messages.GRID_LANES * messages.GRID_CELLS * messages.GRID_FEATURES)
        np.testing.assert_array_equal(grid, 0.0)
        self.assertEqual(messages.MESSAGE_BITS["grid"], grid.size * 32)


if __name__ == "__main__":
    unittest.main()
