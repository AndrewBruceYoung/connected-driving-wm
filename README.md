# Communication-Efficient World Models for Connected Driving

CS 272 Final Project (Fall 2026), San Jose State University
Andrew Young, Venkat Anoop Karlapudi

## Overview
An autonomous vehicle makes a left turn at an unsignalized intersection where two buildings block its view of cross traffic. It is able to ask connected neighbors for info, however each request has a communication cost. We train a request policy that learns when to ask and which neighbor to ask, while a model-based driving agent plans its actions with a learned world model.

## Setup
This project uses [uv](https://docs.astral.sh/uv/). From the repo folder, run:
```
uv sync
```

## Repository Layout
| Path | Contents |
| --- | --- |
| `environment/` | **Environment code** |
| `environment/blocked_view.py` | Blocked-view wrapper around `intersection-v2` and our environment settings |
| `environment/messages.py` | What neighbors A and B send at each communication level |
| `agent/` | **Agent code** |
| `agent/rule_based.py` | Hand-written stop-line driver (used for the oracle check and data collection) |
| `agent/world_model.py` | Learned world model: encoder, dynamics, reward and crash heads, decoder |
| `agent/mpc.py` | MPC planner that checks all 243 five-step action sequences in the world model |
| `agent/connected_agent.py` | Runs one episode: request strategy, messages, and MPC driving |
| `agent/request_dqn.py` | DQN request policy (when and which neighbor to ask) |
| `models/` | **Trained models** |
| `data/` | **Raw data** from experiments |
| `training_data/` | Generated v2 world-model transition datasets (ignored by git) |
| `scripts/` | Scripts for running experiments |
| `settings.py` | Experiment settings shared by every script |

## Environment
- **Base environment:** HighwayEnv `intersection-v2`. We use v2 instead of v0 because v2 fixes a bug in how the other vehicles detect each other.
- **Blocked view:** buildings sit on the southwest and southeast corners. While the ego is still approaching the intersection, cars on the west and east roads (more than 11 m from the center) are hidden from its observation. Once it enters the intersection it can see everything.
- **Episode length:** 20 s instead of the default 13 s, so a driver that waits at the intersection can still get through.
- **Reward:** HighwayEnv's intersection reward (speed reward of up to 1 per step, +1 for arriving) with a crash penalty of **−20 instead of −5**. With −5, a crash scores about the same as never moving. We set the penalty equal to the maximum possible episode return (20 steps × 1), so no episode that ends in a crash can score higher than staying still. This follows the "prefer idle over a crash" sanity check from Knox et al. (2023). Returns under the default −5 are also reported.
- **Neighbors:** neighbor A can see the west road and neighbor B can see the east road. At each step the ego can ask one of them or no one.

| Communication level | What a neighbor sends | Bits per answer |
| --- | --- | --- |
| None | Nothing | 0 |
| Semantic | Is there a car on my road? Will one reach the intersection within 4 s? | 2 |
| Kinematic | Position, velocity, and heading of up to 4 cars on my road | 896 |
| Full | Kinematic from both neighbors every step | 1792 per step |

## Running Experiments
Run these from the repo folder, in this order:

| Command | What it does |
| --- | --- |
| `uv run python scripts/explore_env.py` | Prints HighwayEnv environment settings, observation, and reward |
| `uv run python -m scripts.check_wrapper` | Runs one episode and shows which cars the buildings hide |
| `uv run python -m scripts.oracle_check` | Compares a rule-based driver with and without the hidden information |
| `uv run python -m scripts.collect_data` | Collects the first communication-agent dataset batch |
| `uv run python -m scripts.train_world_model` | Trains one latent world model per communication level |
| `uv run python -m scripts.collect_data --batch 2 --workers 6` | Collects another batch with new seeds |
| `uv run python -m scripts.train_world_model` | Retrains using all collected data files |
| `uv run python -m scripts.collect_mpc_data` | Collects additional transitions with the MPC driver |
| `uv run python -m scripts.run_experiments --workers 6` | Runs baselines and request-policy experiments |

The communication-agent collector writes `data/world_model_data*.npz`.
The separate `generate_multimodal_training_data.py` script writes v2 transition
data under ignored `training_data/`, including lidar/grid and reward decomposition.

Two world-model implementations are available. The full-state MLP trainers
(`scripts/train_world_model_kinematics.py` and
`scripts/train_world_model_kin_lidar_grid.py`) serve the earlier prediction
experiments. The communication-conditioned latent model
(`agent/world_model.py`) is trained by `scripts/train_world_model.py` and is
used by the MPC/request-agent pipeline.

## Results So Far
**Oracle check** (rule-based driver, 200 seeds): giving the driver the hidden information for free cuts collisions from 36.5% to 11.5%.

| Driver | Collision rate | Success rate | Return (−20) | Return (−5, default) |
| --- | --- | --- | --- | --- |
| Never yields | 41.5% | 60.0% | −0.68 | 5.32 |
| Rule-based, blocked view | 36.5% | 33.5% | −2.61 | 2.72 |
| Rule-based, full view | 11.5% | 22.0% | 1.39 | 2.89 |

## References
- W. B. Knox, A. Allievi, H. Banzhaf, F. Schmitt, and P. Stone, "Reward (Mis)design for Autonomous Driving," *Artificial Intelligence*, vol. 316, 2023.
- E. Leurent, "An Environment for Autonomous Driving Decision-Making," GitHub, 2018. https://github.com/Farama-Foundation/HighwayEnv
