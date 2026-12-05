# Raw Data
Raw results from experiments, saved as CSV files (one per run).

| File | Description | Created by |
| --- | --- | --- |
| `oracle_check.csv` | Per-episode results on seeds 0–199 for three drivers: never yields, rule-based with blocked view, rule-based with full view (oracle). Includes returns under our crash penalty (−20) and HighwayEnv's default (−5) | `scripts/oracle_check.py` |
| `world_model_data.npz` | World-model training data, batch 1: 25,720 steps from 4 drivers (never yields, blocked view, full view, random), 500 episodes each, seeds 10000–10499 | `scripts/collect_data.py --batch 1` |
| `world_model_data_batch2.npz` | World-model training data, batch 2: 25,676 steps, same 4 drivers, seeds 10500–10999 | `scripts/collect_data.py --batch 2` |
| `world_model_data_mpc.npz` | Second-round world-model data: 11,487 steps driven by the MPC planner (no-message and kinematic models, random requests, 10% random actions), 400 episodes each, seeds 30000–30399 | `scripts/collect_mpc_data.py` |