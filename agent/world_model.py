"""
world_model.py
The learned world model the driving agent plans with.

    encoder:     observation (15 x 7) + timing features -> latent state z
    dynamics:    (z, action, message)             -> next latent state z'
    reward head: (z, action, message)             -> predicted reward (speed/arrival part)
    crash head:  (z, action, message)             -> predicted chance of crashing this step
    decoder:     z'                               -> predicted next observation

The crash penalty is predicted separately (as a probability) instead of inside the
reward, because crashes are rare and would otherwise get drowned out.

The planner uses it like this: encode the current observation once, then keep
calling step() to imagine several steps ahead. The message is only given on the
first imagined step (that's when the ego asked); later steps get "unknown" (zeros).
"""
import torch
import torch.nn as nn

OBS_SIZE = 15 * 7   # Kinematics observation: 15 vehicles x 7 features
NUM_VEHICLES = 15
NUM_ACTIONS = 3     # SLOWER, IDLE, FASTER
ENCODER_INPUT_SIZE = OBS_SIZE + 2 * NUM_VEHICLES  # observation + 2 timing features per vehicle


def timing_features(obs):
    """For each vehicle: is it heading toward the intersection center, and how soon will it get there?
    These are just calculated from the observation (no extra information); they make crash timing
    much easier for a small network to learn from limited data.
    obs: (batch, 15, 7) -> (batch, 30)"""
    presence = obs[:, :, 0]
    x, y = obs[:, :, 1] * 100, obs[:, :, 2] * 100
    vx, vy = obs[:, :, 3] * 20, obs[:, :, 4] * 20
    distance = torch.sqrt(x**2 + y**2)
    speed = torch.sqrt(vx**2 + vy**2)
    toward = ((x * vx + y * vy) < 0).float() * presence
    time_to_center = torch.clamp(distance / torch.clamp(speed, min=0.5), max=10.0) / 10.0
    return torch.cat([toward, time_to_center * toward], dim=1)


def mlp(input_size, output_size, hidden_size):
    return nn.Sequential(
        nn.Linear(input_size, hidden_size),
        nn.ReLU(),
        nn.Linear(hidden_size, hidden_size),
        nn.ReLU(),
        nn.Linear(hidden_size, output_size),
    )


class WorldModel(nn.Module):
    def __init__(self, message_size, latent_size=32, hidden_size=128):
        super().__init__()
        self.message_size = message_size
        self.latent_size = latent_size
        step_input = latent_size + NUM_ACTIONS + message_size

        self.encoder = mlp(ENCODER_INPUT_SIZE, latent_size, hidden_size)
        self.dynamics = mlp(step_input, latent_size, hidden_size)
        self.reward_head = mlp(step_input, 1, hidden_size)
        self.crash_head = mlp(step_input, 1, hidden_size)
        self.decoder = mlp(latent_size, OBS_SIZE, hidden_size)

    def encode(self, obs):
        """obs: (batch, 15, 7) or (batch, 105) -> z: (batch, latent_size)"""
        obs = obs.reshape(obs.shape[0], NUM_VEHICLES, 7)
        x = torch.cat([obs.reshape(obs.shape[0], -1), timing_features(obs)], dim=1)
        return self.encoder(x)

    def step(self, z, action, message):
        """One imagined step. action: (batch,) ints, message: (batch, message_size).
        Returns the next latent state, the predicted reward (without the crash penalty),
        and the crash logit (use torch.sigmoid to turn it into a probability)."""
        action_one_hot = nn.functional.one_hot(action, NUM_ACTIONS).float()
        x = torch.cat([z, action_one_hot, message], dim=1)
        next_z = self.dynamics(x)
        reward = self.reward_head(x).squeeze(1)
        crash_logit = self.crash_head(x).squeeze(1)
        return next_z, reward, crash_logit

    def decode(self, z):
        return self.decoder(z)
