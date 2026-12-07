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
| `environment/blocked_view.py` | Blocked-view wrapper around `intersection-v2` and our environment settings (episode length, crash penalty) |
| `environment/messages.py` | What neighbors A and B send at each communication level |
| `agent/` | **Agent code** |
| `agent/world_model.py` | Learned world model: encoder, dynamics, reward and crash heads, decoder |
| `agent/mpc.py` | MPC planner that checks all 243 five-step action sequences in the world model |
| `agent/request_dqn.py` | DQN request policy (when and which neighbor to ask) |
| `agent/connected_agent.py` | Runs one episode: request strategy, messages, and driving (MPC planner or rule-based driver) |
| `agent/rule_based.py` | Hand-written stop-line driver (oracle check, data collection, and the rule-based driver experiments) |
| `models/` | **Trained models** (world models and request policies) |
| `data/` | **Raw data** (world-model training data and per-episode experiment results) |
| `training_data/` | Generated full-sensor v2 transitions for MLP comparisons |
| `figures/` | Figures made by `scripts/summarize_results.py` |
| `scripts/` | Scripts for running experiments |
| `settings.py` | Experiment settings shared by every script |
| `experiments/adaptive_comms/` | Adaptive-communication experiments: a joint DQN that drives and chooses the message type, and world models that accept any message type (results in `data/adaptive_*.csv` and `data/clean_*.csv`) |
| `evaluations/` | World-model and communication evaluations |
| `presentations/` | Final presentation (`connected_driving_presentation_final.pptx`), Venkat's draft deck, and the slide figures |
| `CS 272 Project Proposal.pptx` | Our project proposal slides |
| `tests/` | Unit tests (`uv run --with pytest python -m pytest tests`) |

## Environment
- **Base environment:** HighwayEnv `intersection-v2`. We use v2 instead of v0 because v2 fixes a bug in how the other vehicles detect each other.
- **Blocked view:** buildings sit on the southwest and southeast corners. While the ego is still approaching the intersection, cars on the west and east roads (more than 11 m from the center) are hidden from its observation. Once it enters the intersection it can see everything.
- **Episode length:** 20 s instead of the default 13 s, so a driver that waits at the intersection can still get through.
- **Reward:** HighwayEnv's intersection reward (speed reward of up to 1 per step, +1 for arriving) with a crash penalty of **−20 instead of −5**. With −5, a crash scores about the same as never moving. We set the penalty equal to the maximum possible episode return (20 steps × 1), so no episode that ends in a crash can score higher than staying still. This follows a sanity check from Knox et al. (2023): idling should score above crashing. Returns under the default −5 are also reported.
- **Neighbors:** neighbor A sits on the north side of the west road at (−15, −15) and neighbor B on the north side of the east road at (15, −15), across from the buildings, so each has a clear view of the road it watches. While the ego is approaching, it can ask one of them or no one at each step, and each request costs c.

| Communication level | What a neighbor sends | Bits per answer |
| --- | --- | --- |
| None | Nothing | 0 |
| Semantic | Is there a car on my road? Will one reach the intersection within 4 s? | 2 |
| Kinematic | Position, velocity, and heading of up to 4 cars on my road | 896 |
| Lidar | 64 beams around the neighbor: distance to the first car each beam hits and how fast it is closing in (beams stop at the first car and can't pass through buildings) | 4,096 |
| Grid | Occupancy grid of the neighbor's road: 5 m cells × 2 lanes, each with presence, speed, and heading | 5,760 |
| Full | Kinematic from both neighbors every step | 1,792 per step |

The communication agent's lidar/grid messages are computed from each neighbor's
viewpoint with building occlusion. Separately, `generate_multimodal_training_data.py`
creates a **full-sensor comparison dataset** for the earlier kinematics/lidar/grid
MLP model; its sensor data represents the ego's unobstructed readings, not a
neighbor request.

## Drivers
- **MPC planner (main agent):** plans with the learned world model of its communication level. Kinematic messages are put back into the ego's own observation (cooperative perception); semantic, lidar, and grid messages are given to the world model as an extra input.
- **Rule-based driver (comparison):** the stop-line driver from the oracle check, given the same requests and messages (`rule_semantic`, `rule_kinematic`). It shows what the request policy learns when the driver can directly use the information.

## Running Experiments
Run these from the repo folder, in this order:

| Command | What it does |
| --- | --- |
| `uv run python scripts/explore_env.py` | Prints the default `intersection-v0` settings, observation, and reward |
| `uv run python -m scripts.check_wrapper` | Runs one episode and shows which cars the buildings hide |
| `uv run python -m scripts.oracle_check` | Compares a rule-based driver with and without the hidden information |
| `uv run python -m scripts.collect_data --batch 1 --workers 6` | Collects world-model training data (batch 1) |
| `uv run python -m scripts.collect_data --batch 2 --workers 6` | Collects a second batch with new seeds |
| `uv run python -m scripts.train_world_model` | Trains one world model per communication level (uses all data files) |
| `uv run python -m scripts.collect_mpc_data` | Collects more data with the MPC planner driving |
| `uv run python -m scripts.train_world_model` | Retrains the world models on all the data |
| `uv run python -m scripts.run_experiments --workers 6` | Runs every baseline and request-policy experiment (add `--part i --of n` to split across computers, or `--levels ...` to run only some levels) |
| `uv run python -m scripts.summarize_results` | Makes `data/summary.csv` and the figures in `figures/` |

There are two world-model implementations in this repository. The latent,
communication-conditioned model in `agent/world_model.py` is used by MPC and
the request-policy experiments. The earlier full-state MLP models, trained by
`scripts/train_world_model_kinematics.py` and
`scripts/train_world_model_kin_lidar_grid.py`, are retained as a separate
prediction/full-sensor comparison. Their shared helpers are in `scripts/wm_core.py`.

## Results
**Oracle check** (rule-based driver, 200 seeds): giving the driver the hidden information for free cuts collisions from 36.5% to 11.5%.

| Driver | Collision rate | Success rate | Return (−20) | Return (−5, default) |
| --- | --- | --- | --- | --- |
| Never yields | 41.5% | 60.0% | −0.68 | 5.32 |
| Rule-based, blocked view | 36.5% | 33.5% | −2.61 | 2.72 |
| Rule-based, full view | 11.5% | 22.0% | 1.39 | 2.89 |

**Main results:** 158 experiments, each evaluated on the same 200 seeds. The full table is in `data/summary.csv` and the figures are in `figures/`. A collision rate from one run has about ±3 percentage points of standard error, so smaller differences between single runs are not meaningful.

**Rule-based driver** (`figures/rule_*.png`):

| Request strategy | Collision rate | Success rate | Return (−20) | Bits per episode (semantic / kinematic) |
| --- | --- | --- | --- | --- |
| No requests | 36.5% | 33.5% | −2.61 | 0 / 0 |
| Learned request policy, c = 3 | 36.3% | 33.5% | −2.58 | 0.2 / 105 |
| Learned request policy, c = 0 | 28.7% | 28.8% | −1.44 | 17 / 7,676 |
| Random neighbor each step | 23.0% | 25.5% | −0.51 | 29 / 12,988 |
| Both neighbors every step | 11.5% | 22.0% | 1.39 | 66 / 29,684 |

- Semantic and kinematic messages give exactly the same driving for this driver, because the semantic flag is the same 4 second test the driver already uses. Semantic does it with 448 times fewer bits.
- The learned request policy asks less as requests get more expensive (8.6 requests per episode at c = 0, 0.1 at c = 3). At c = 0 it asks less often than random requests and does worse. Training it for 2,000 episodes instead of 300 (dqn_long in data/summary.csv) made it ask much less (1.7 requests per episode at c = 0.3 instead of 5.8) and brought it level with never asking at c = 0.3, but it still does not beat never asking once requests cost 0.3 or more.

**MPC planner** (`figures/mpc_*.png`): each level has its own world model, so we compare each model with and without messages.

| Level | No requests: collision / success / return | Both neighbors every step: collision / success / return |
| --- | --- | --- |
| Semantic | 37.0% / 42.0% / −2.15 | 37.5% / 48.0% / −1.61 |
| Kinematic | 33.0% / 35.5% / −1.69 | 27.5% / 35.0% / −0.94 |
| Lidar | 13.0% / 13.0% / 0.25 | 4.5% / 5.0% / −0.03 |
| Grid | 19.0% / 27.0% / −0.57 | 35.5% / 47.5% / −1.55 |

- Semantic messages raise success at the same crash rate, and kinematic messages lower crashes at the same success rate, so both raise return. Lidar messages lower crashes but the car mostly waits until time runs out, and grid messages make it cross more often and crash more. Both lower return.
- The world models alone (no requests) range from 13% to 37% collisions, a bigger spread than any message effect.
- With the default crash penalty (−5), semantic, kinematic, and grid messages all look like improvements because crossing more often outweighs the extra crashes (`return_default` in `data/summary.csv`). This is the reason we use −20 (Knox et al., 2023).

**Adaptive message choice** (`experiments/adaptive_comms/`, results in `data/adaptive_*.csv` and `data/clean_*.csv`): here the agent also chooses the message type. One training seed each, same 200 test seeds; the cost is 0.1 per request for the joint DQN and 0.1 per 32 bits for the MPC rows.

| Method | Collision rate | Success rate | Return (−20) | Requests per episode | Bits per episode |
| --- | --- | --- | --- | --- | --- |
| Joint DQN (drives and picks none, or A/B × 4 types) | 24.0% | 31.0% | −0.96 | 10.5 | 6,733 |
| Adaptive MPC, message at the first imagined step | 39.5% | 51.5% | −1.92 | 5.6 | 20 |
| Adaptive MPC, message at every imagined step | 3.5% | 0.0% | −0.02 | 17.2 | 160 |
| Clean model + MPC (crash labeled only on the crash step) | 45.0% | 54.5% | −2.24 | 3.4 | 7 |

- Given the choice, the agents mostly pick semantic: the joint DQN in 73% of its requests (kinematic 18%, grid 5%, lidar 4%), the adaptive MPC variants in over 99%, and the clean model in all 676.
- Scripts in this folder run as modules from the repo folder, for example `uv run python -m experiments.adaptive_comms.train_joint_dqn` and then `uv run python -m experiments.adaptive_comms.evaluate_joint_dqn`.

## References
The full related work is in our report. The methods we build on:
- V. Mnih et al., "Human-Level Control through Deep Reinforcement Learning," *Nature*, vol. 518, 2015.
- H. van Hasselt, A. Guez, and D. Silver, "Deep Reinforcement Learning with Double Q-Learning," in *Proc. AAAI*, 2016.
- A. Nagabandi, G. Kahn, R. S. Fearing, and S. Levine, "Neural Network Dynamics for Model-Based Deep Reinforcement Learning with Model-Free Fine-Tuning," in *Proc. ICRA*, 2018.
- D. Ha and J. Schmidhuber, "World Models," arXiv:1803.10122, 2018.
- W. B. Knox, A. Allievi, H. Banzhaf, F. Schmitt, and P. Stone, "Reward (Mis)design for Autonomous Driving," *Artificial Intelligence*, vol. 316, 2023.
- E. Leurent, "An Environment for Autonomous Driving Decision-Making," GitHub, 2018. https://github.com/Farama-Foundation/HighwayEnv