"""
blocked_view.py
A wrapper around HighwayEnv's intersection-v2 that adds buildings on the
bottom corners of the intersection. While the ego car is still approaching,
cars on the roads behind those buildings are hidden from its observation.

Road layout (meters, y grows downward on screen):
    - the intersection box goes from -11 to 11 in both x and y
    - the ego car starts on the south road (y around 40) and drives up (y decreasing)
    - the west road is everything with x < -11 and |y| <= 4
    - the east road is everything with x > 11 and |y| <= 4

Environment choices (see the README / report for why):
    - intersection-v2 instead of v0: v2 fixes a bug in how the other cars detect
      each other, which made them crash into each other more than they should
    - episodes are 20 s instead of 13 s, so a driver that waits can still get through
    - the crash penalty is -20 instead of -5 (see COLLISION_PENALTY below)
"""
import copy

import gymnasium as gym
import highway_env  # registers the intersection environments
import numpy as np

DURATION = 20  # seconds, with 1 decision per second -> at most 20 steps

# The most an episode can earn is 20 (20 steps x max reward of 1 per step).
# Setting the crash penalty to -20 means no episode that ends in a crash can score
# higher than an episode where the ego never moves (which scores 0).
# This is the sanity check from Knox et al. (2023) that idling should score above crashing,
# "Reward (Mis)design for Autonomous Driving". The HighwayEnv default (-5) fails it.
COLLISION_PENALTY = -20
DEFAULT_COLLISION_PENALTY = -5  # HighwayEnv's original value, reported for comparison


class BlockedViewWrapper(gym.Wrapper):
    def __init__(self, env, hide_distance=11.0, ego_clear_y=11.0, blocked_roads=("west", "east")):
        """
        hide_distance: cars on a blocked road farther than this from the center are hidden
        ego_clear_y: once the ego's y is below this (it reached the intersection),
                     the buildings no longer block anything
        blocked_roads: which roads have a building in front of them: ("west",), ("east",),
                       or ("west", "east") for buildings on both bottom corners
        """
        super().__init__(env)
        self.hide_distance = hide_distance
        self.ego_clear_y = ego_clear_y
        self.blocked_roads = blocked_roads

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
        # Also report what the reward would have been with HighwayEnv's default crash penalty
        info["reward_default_penalty"] = reward_with_penalty(info["rewards"], DEFAULT_COLLISION_PENALTY,
                                                             self.env.unwrapped.config)
        return obs, reward, terminated, truncated, info

    def is_hidden(self, row, ego_row):
        """Decide whether one vehicle (one row of the observation) is behind a building."""
        x_col = self.features.index("x")
        y_col = self.features.index("y")

        ego_y = ego_row[y_col] * self.y_scale
        x = row[x_col] * self.x_scale
        y = row[y_col] * self.y_scale

        ego_still_approaching = ego_y > self.ego_clear_y
        on_west_road = x < -self.hide_distance and abs(y) <= 4
        on_east_road = x > self.hide_distance and abs(y) <= 4

        behind_building = False
        if "west" in self.blocked_roads and on_west_road:
            behind_building = True
        if "east" in self.blocked_roads and on_east_road:
            behind_building = True
        return ego_still_approaching and behind_building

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


def reward_with_penalty(reward_parts, collision_penalty, config):
    """Recompute one step's reward with a different crash penalty.
    Follows the same formula as HighwayEnv's intersection reward:
        weighted sum of the parts, replaced by the arrival reward on the step you arrive,
        then multiplied by 0 if you are off the road.
    """
    reward = (collision_penalty * reward_parts["collision_reward"]
              + config["high_speed_reward"] * reward_parts["high_speed_reward"]
              + config["arrived_reward"] * reward_parts["arrived_reward"])
    if reward_parts["arrived_reward"]:
        reward = config["arrived_reward"]
    reward *= reward_parts["on_road_reward"]
    return reward


def make_env(render_mode=None, hide_distance=11.0, ego_clear_y=11.0,
             blocked_roads=("west", "east"), collision_penalty=COLLISION_PENALTY,
             observations="kinematics"):
    """Create intersection-v2 with our settings and the blocked view already applied.

    observations:
        - "kinematics" (default): original (15, 7) kinematics observation.
        - "tuple": TupleObservation of [Kinematics, LidarObservation, OccupancyGrid].
          Kinematics is occlusion-masked; lidar/grid are full sensor readings.
    """
    config = {
        "duration": DURATION,
        "collision_reward": collision_penalty,
    }

    if observations == "tuple":
        config["observation"] = {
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
    elif observations != "kinematics":
        raise ValueError(f"Unknown observations mode: {observations!r}")

    env = gym.make("intersection-v2", render_mode=render_mode, config=config)
    return BlockedViewWrapper(env, hide_distance=hide_distance, ego_clear_y=ego_clear_y,
                              blocked_roads=blocked_roads)