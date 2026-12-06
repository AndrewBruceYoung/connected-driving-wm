# Trained Models
Saved model weights from training, each file is listed with the script that created it.

| File | Description | Created by |
| --- | --- | --- |
| `world_model_none.pt` | World model with no messages | `scripts/train_world_model.py` |
| `world_model_semantic.pt` | World model that accepts semantic messages | `scripts/train_world_model.py` |
| `world_model_kinematic.pt` | World model that accepts kinematic messages (also used for full communication) | `scripts/train_world_model.py` |
| `world_model_lidar.pt` | World model that accepts lidar messages | `scripts/train_world_model.py --levels lidar` |
| `world_model_grid.pt` | World model that accepts occupancy-grid messages | `scripts/train_world_model.py --levels grid` |
| `request_dqn/request_dqn_<level>_c<cost>_s<seed>.pt` | Trained DQN request policy for one communication level, request cost c, and training seed | `scripts/run_experiments.py` |
