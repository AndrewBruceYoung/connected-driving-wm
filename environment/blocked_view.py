"""
blocked_view.py
A wrapper around HighwayEnv's intersection-v0 that adds a "building" on the
southwest corner. While the ego car is still approaching the intersection,
cars on the west road are hidden from its observation.

Road layout (meters, y grows downward on screen):
    - the intersection box goes from -11 to 11 in both x and y
    - the ego car starts on the south road (y around 40) and drives up (y decreasing)
    - the west road is everything with x < -11 and |y| <= 4
"""
import copy

import gymnasium as gym
import highway_env  # registers intersection-v0
import numpy as np


class BlockedViewWrapper(gym.Wrapper):
    def __init__(self, env, hide_distance=11.0, ego_clear_y=11.0):
        """
        hide_distance: cars on the west road farther than this from the center are hidden
        ego_clear_y: once the ego's y is below this (it reached the intersection),
                     the building no longer blocks anything
        """
        super().__init__(env)
        self.hide_distance = hide_distance
        self.ego_clear_y = ego_clear_y

        # The observation is scaled to [-1, 1]. These undo that so we can work in meters.
        obs_config = self._kinematics_config()
        self.features = obs_config["features"]
        self.x_scale = obs_config["features_range"]["x"][1]  # 100
        self.y_scale = obs_config["features_range"]["y"][1]  # 100

    def _kinematics_config(self):
        """Return the kinematics sub-config (supports plain or TupleObservation)."""
        obs_config = self.env.unwrapped.config["observation"]
        if obs_config.get("type") == "TupleObservation":
            for sub in obs_config.get("observation_configs", []):
                if sub.get("type") == "Kinematics":
                    return sub
            raise ValueError("TupleObservation has no Kinematics sub-config")
        return obs_config

    def _is_tuple_obs(self, obs):
        return isinstance(obs, (tuple, list))

    def _kinematics_obs(self, obs):
        """Extract the kinematics array (index 0 for tuple observations)."""
        return np.asarray(obs[0]) if self._is_tuple_obs(obs) else np.asarray(obs)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self.hide_vehicles(obs, info)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        obs, info = self.hide_vehicles(obs, info)
        return obs, reward, terminated, truncated, info

    def is_hidden(self, row, ego_row):
        """Decide whether one vehicle (one row of the observation) is behind the building."""
        x_col = self.features.index("x")
        y_col = self.features.index("y")

        ego_y = ego_row[y_col] * self.y_scale
        x = row[x_col] * self.x_scale
        y = row[y_col] * self.y_scale

        ego_still_approaching = ego_y > self.ego_clear_y
        on_west_road = x < -self.hide_distance and abs(y) <= 4
        return ego_still_approaching and on_west_road

    def hide_vehicles(self, obs, info):
        kin = self._kinematics_obs(obs)
        full_kin = kin.copy()  # keep the true kinematics for the oracle
        hidden_kin = kin.copy()
        ego_row = kin[0]
        presence_col = self.features.index("presence")

        num_hidden = 0
        for i in range(1, len(kin)):  # row 0 is the ego, never hide it
            if kin[i][presence_col] == 0:
                continue  # empty row
            if self.is_hidden(kin[i], ego_row):
                hidden_kin[i] = 0  # looks the same as "no car here"
                num_hidden += 1

        if self._is_tuple_obs(obs):
            # Kinematics is masked by the building rule; other modalities (lidar/grid)
            # are passed through as full sensor readings (masking can be added later).
            hidden_obs = (hidden_kin,) + tuple(copy.deepcopy(o) for o in obs[1:])
            full_obs = (full_kin,) + tuple(copy.deepcopy(o) for o in obs[1:])
        else:
            hidden_obs = hidden_kin
            full_obs = full_kin

        info["full_obs"] = full_obs
        info["num_hidden"] = num_hidden
        return hidden_obs, info


def make_env(render_mode=None, hide_distance=11.0, ego_clear_y=11.0, observations="kinematics"):
    """Create intersection-v0 with the blocked view already applied.

    observations:
        - "kinematics" (default): original (15, 7) kinematics observation.
        - "tuple": TupleObservation of [Kinematics, LidarObservation, OccupancyGrid].
          Kinematics is occlusion-masked; lidar/grid are full sensor readings.
    """
    if observations == "tuple":
        config = {
            "observation": {
                "type": "TupleObservation",
                "observation_configs": [
                    {
                        "type": "Kinematics",
                        "vehicles_count": 15,
                        "features": ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h"],
                        "features_range": {
                            "x": [-100, 100],
                            "y": [-100, 100],
                            "vx": [-20, 20],
                            "vy": [-20, 20],
                        },
                        "absolute": True,
                        "flatten": False,
                        "observe_intentions": False,
                    },
                    {
                        "type": "LidarObservation",
                        "cells": 128,
                    },
                    {
                        "type": "OccupancyGrid",
                        "features": ["presence", "vx", "vy", "on_road"],
                        "grid_size": [[-50, 50], [-50, 50]],
                        "grid_step": [10, 10],
                        "absolute": False,
                    },
                ],
            }
        }
        env = gym.make("intersection-v0", render_mode=render_mode, config=config)
    elif observations == "kinematics":
        env = gym.make("intersection-v0", render_mode=render_mode)
    else:
        raise ValueError(f"Unknown observations mode: {observations!r}")

    return BlockedViewWrapper(env, hide_distance=hide_distance, ego_clear_y=ego_clear_y)
