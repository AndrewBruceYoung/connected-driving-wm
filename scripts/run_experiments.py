"""
run_experiments.py
Runs every experiment: the baselines and the trained request policies, for each
communication level and request cost. Each experiment saves its own CSV in
data/results/ (one row per evaluation episode). Experiments whose CSV already
exists are skipped, so you can stop and restart it, or split the work across
several computers.

Experiments:
    none / none                 no communication
    <level> / full              both neighbors every step (full communication)
    <level> / random            ask a random neighbor every step
    <level> / planning_value    ask only if the answer improves the plan by more than c (peeks at the answer)
    <level> / dqn               trained request policy, for each cost c and training seed

Run from the repo folder:
    uv run python -m scripts.run_experiments --quick --workers 4     (fast test, a few minutes)
    uv run python -m scripts.run_experiments --workers 6             (everything)
To split across computers, give each one a different part, e.g. on computer 2 of 3:
    uv run python -m scripts.run_experiments --workers 6 --part 2 --of 3
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from agent.connected_agent import load_planner, run_episode
from agent.request_dqn import train_request_dqn
from environment.blocked_view import make_env
from settings import (DQN_SEEDS, DQN_TRAIN_EPISODES, EVAL_SEED_START, NUM_EVAL_EPISODES,
                      REQUEST_COSTS, REQUEST_LEVELS)


def make_jobs():
    jobs = [("none", "none", 0.0, 0)]
    for level in REQUEST_LEVELS:
        jobs.append((level, "full", 0.0, 0))
        jobs.append((level, "random", 0.0, 0))
        for cost in REQUEST_COSTS:
            jobs.append((level, "planning_value", cost, 0))
            for seed in DQN_SEEDS:
                jobs.append((level, "dqn", cost, seed))
    return jobs


def job_name(job):
    level, strategy, cost, seed = job
    return f"{level}_{strategy}_c{cost}_s{seed}"


def run_job(args):
    job, out_dir, num_eval, num_train = args
    level, strategy, cost, seed = job
    torch.set_num_threads(1)
    start = time.time()
    env = make_env()
    planner = load_planner(level)

    q_net = None
    if strategy == "dqn":
        q_net, train_returns = train_request_dqn(env, planner, level, cost, seed, num_train)
        model_dir = f"{out_dir}/models" if "quick" in out_dir else "models/request_dqn"
        os.makedirs(model_dir, exist_ok=True)
        torch.save(q_net.state_dict(), f"{model_dir}/request_dqn_{level}_c{cost}_s{seed}.pt")
        pd.DataFrame({"episode": range(len(train_returns)), "return": train_returns}).to_csv(
            f"{out_dir}/training_curves/{job_name(job)}.csv", index=False)

    rng = np.random.default_rng(seed)
    rows = []
    for i in range(num_eval):
        row = run_episode(env, planner, level, strategy, EVAL_SEED_START + i, cost=cost, rng=rng, q_network=q_net)
        row.update({"level": level, "strategy": strategy, "cost": cost, "train_seed": seed})
        rows.append(row)
    pd.DataFrame(rows).to_csv(f"{out_dir}/{job_name(job)}.csv", index=False)
    env.close()
    return job_name(job), (time.time() - start) / 60


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--part", type=int, default=1)
    parser.add_argument("--of", type=int, default=1)
    parser.add_argument("--quick", action="store_true", help="tiny version to test that everything runs")
    args = parser.parse_args()

    out_dir = "data/results_quick" if args.quick else "data/results"
    num_eval = 5 if args.quick else NUM_EVAL_EPISODES
    num_train = 10 if args.quick else DQN_TRAIN_EPISODES
    os.makedirs(f"{out_dir}/training_curves", exist_ok=True)

    jobs = make_jobs()
    if args.quick:  # one of each kind
        jobs = [jobs[0], jobs[1], jobs[2], jobs[3], jobs[4]]
    jobs = jobs[args.part - 1::args.of]  # this computer's share
    todo = [j for j in jobs if not os.path.exists(f"{out_dir}/{job_name(j)}.csv")]
    print(f"{len(jobs)} experiments in this part, {len(jobs) - len(todo)} already done, {len(todo)} to run")

    start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (name, minutes) in enumerate(pool.map(run_job, [(j, out_dir, num_eval, num_train) for j in todo])):
            print(f"[{i + 1}/{len(todo)}] {name} done ({minutes:.1f} min), "
                  f"{(time.time() - start) / 60:.0f} min elapsed", flush=True)
    print(f"All done. Results in {out_dir}/")
