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
        obs_config = self.env.unwrapped.config["observation"]
        self.features = obs_config["features"]
        self.x_scale = obs_config["features_range"]["x"][1]  # 100
        self.y_scale = obs_config["features_range"]["y"][1]  # 100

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
        full_obs = obs.copy()  # keep the true observation for the oracle
        hidden_obs = obs.copy()
        ego_row = obs[0]
        presence_col = self.features.index("presence")

        num_hidden = 0
        for i in range(1, len(obs)):  # row 0 is the ego, never hide it
            if obs[i][presence_col] == 0:
                continue  # empty row
            if self.is_hidden(obs[i], ego_row):
                hidden_obs[i] = 0  # looks the same as "no car here"
                num_hidden += 1

        info["full_obs"] = full_obs
        info["num_hidden"] = num_hidden
        return hidden_obs, info


def make_env(render_mode=None, hide_distance=11.0, ego_clear_y=11.0):
    """Create intersection-v0 with the blocked view already applied."""
    env = gym.make("intersection-v0", render_mode=render_mode)
    return BlockedViewWrapper(env, hide_distance=hide_distance, ego_clear_y=ego_clear_y)
