"""
tune_planner.py
Pick the planner's risk_aversion setting on tuning seeds (1000+), which are never
used for evaluation. Each communication level is tested with full information
(the most it could ever get) and with none, using the same candidate values.

Run from the repo folder:
    uv run python -m scripts.tune_planner
"""
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from agent.connected_agent import load_planner, run_episode
from environment.blocked_view import make_env
from settings import TUNE_EPISODES, TUNE_SEED_START

pd.set_option("display.width", 200)
RISK_VALUES = [1.0, 2.0, 4.0]
CONFIGS = [("none", "none"), ("semantic", "full"), ("kinematic", "full")]


def run(job):
    level, strategy, risk = job
    torch.set_num_threads(1)
    env = make_env()
    planner = load_planner(level, risk_aversion=risk)
    rows = [run_episode(env, planner, level, strategy, TUNE_SEED_START + i) for i in range(TUNE_EPISODES)]
    df = pd.DataFrame(rows)
    return {"level": level, "strategy": strategy, "risk_aversion": risk,
            "return": df["return"].mean(), "collision_rate": df["crashed"].mean(),
            "success_rate": df["arrived"].mean(), "timeout_rate": df["timeout"].mean()}


if __name__ == "__main__":
    start = time.time()
    jobs = [(level, strategy, risk) for level, strategy in CONFIGS for risk in RISK_VALUES]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = pd.DataFrame(list(pool.map(run, jobs)))
    results.to_csv("data/tune_planner.csv", index=False)
    print(f"Done in {(time.time() - start) / 60:.1f} minutes")
    print(results.round(3))
    best = results.groupby("risk_aversion")["return"].mean()
    print("\nAverage return over all levels for each risk_aversion:")
    print(best.round(3))
    print(f"Best overall: risk_aversion = {best.idxmax()}")
