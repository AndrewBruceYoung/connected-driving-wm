# Raw Data
Raw data from experiments. Each file is listed with the script that created it.

| File | Description | Created by |
| --- | --- | --- |
| `oracle_check.csv` | Per-episode results on seeds 0–199 for three drivers: never yields, rule-based with blocked view, rule-based with full view (oracle). Includes returns under our crash penalty (−20) and HighwayEnv's default (−5) | `scripts/oracle_check.py` |
| `world_model_data.npz` | World-model training data, batch 1: 25,720 steps from 4 drivers (never yields, blocked view, full view, random), 500 episodes each, seeds 10000–10499 | `scripts/collect_data.py --batch 1` |
| `world_model_data_batch2.npz` | World-model training data, batch 2: 25,676 steps, same 4 drivers, seeds 10500–10999 | `scripts/collect_data.py --batch 2` |
| `world_model_data_mpc.npz` | Second-round world-model data: 11,487 steps driven by the MPC planner (no-message and kinematic models, random requests, 10% random actions), 400 episodes each, seeds 30000–30399 | `scripts/collect_mpc_data.py` |
| `results/<level>_<strategy>_c<cost>_s<seed>.csv` | One file per experiment: per-episode results on evaluation seeds 0–199 (return under −20 and −5, collision, arrival, timeout, steps, requests, bits sent) | `scripts/run_experiments.py` |
| `results/training_curves/*.csv` | Return of each training episode for every DQN request policy | `scripts/run_experiments.py` |
| `summary.csv` | One row per (level, strategy, cost): averages over episodes, then mean and standard deviation over training seeds | `scripts/summarize_results.py` |
