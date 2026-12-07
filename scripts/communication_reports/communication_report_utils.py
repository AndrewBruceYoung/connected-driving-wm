"""Shared helpers for communication-result reports."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "data" / "results"

REQUIRED_COLUMNS = {
    "seed",
    "return",
    "return_minus_cost",
    "crashed",
    "arrived",
    "timeout",
    "steps",
    "requests",
    "bits",
    "level",
    "strategy",
    "cost",
    "train_seed",
}


def load_episode_results(results_dir: Path = RESULTS) -> pd.DataFrame:
    files = sorted(results_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No per-episode CSVs found in {results_dir}")
    frames = [pd.read_csv(path) for path in files]
    missing = REQUIRED_COLUMNS - set().union(*(set(frame.columns) for frame in frames))
    if missing:
        raise ValueError(f"Result CSVs lack required columns: {sorted(missing)}")
    return pd.concat(frames, ignore_index=True)


def aggregate_runs(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate episodes within each trained seed, then summarize across seeds."""
    metrics = [
        "return",
        "return_minus_cost",
        "crashed",
        "arrived",
        "timeout",
        "steps",
        "requests",
        "bits",
    ]
    episodes = frame.copy()
    episodes["travel_time"] = episodes["steps"].where(episodes["arrived"].astype(bool))
    metrics.append("travel_time")
    keys = ["level", "strategy", "cost", "train_seed"]
    per_seed = episodes.groupby(keys, dropna=False)[metrics].mean().reset_index()
    grouped = per_seed.groupby(["level", "strategy", "cost"], dropna=False)
    means = grouped[metrics].mean()
    stds = grouped[metrics].std().fillna(0.0).add_suffix("_std")
    counts = grouped.size().rename("num_seeds")
    result = means.join(stds).join(counts).reset_index()
    return result.rename(
        columns={
            "crashed": "collision_rate",
            "arrived": "success_rate",
            "timeout": "timeout_rate",
            "crashed_std": "collision_rate_std",
            "arrived_std": "success_rate_std",
            "timeout_std": "timeout_rate_std",
        }
    )


def paired_effects(
    frame: pd.DataFrame,
    level: str,
    strategy: str,
    cost: float,
    baseline_strategy: str = "none",
) -> pd.DataFrame:
    """Pair outcomes by evaluation seed and training seed within the same level."""
    subset = frame[
        (frame["level"] == level)
        & (frame["cost"].astype(float) == float(cost))
        & (frame["strategy"].isin([strategy, baseline_strategy]))
    ]
    metrics = [
        "return", "return_minus_cost", "crashed", "arrived", "timeout",
        "steps", "requests", "bits",
    ]
    keys = ["train_seed", "seed"]
    subset = subset.groupby(
        ["strategy", *keys], dropna=False
    )[metrics].mean().reset_index()
    base = subset[subset["strategy"] == baseline_strategy].set_index(keys)
    treatment = subset[subset["strategy"] == strategy].set_index(keys)
    common = base.index.intersection(treatment.index)
    if len(common) == 0:
        return pd.DataFrame(columns=["seed", *metrics])
    out = pd.DataFrame(
        {"train_seed": [key[0] for key in common], "seed": [key[1] for key in common]}
    )
    for metric in metrics:
        out[f"delta_{metric}"] = (
            treatment.loc[common, metric].to_numpy(dtype=float)
            - base.loc[common, metric].to_numpy(dtype=float)
        )
    return out.sort_values("seed").reset_index(drop=True)


def mean_ci95(values) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(values.mean())
    if len(values) < 2:
        return mean, float("nan"), float("nan")
    half = 1.96 * float(values.std(ddof=1)) / np.sqrt(len(values))
    return mean, mean - half, mean + half


def level_family(level: str) -> str:
    return level.removeprefix("rule_")


def print_table(frame: pd.DataFrame, columns: list[str], title: str) -> None:
    print(f"\n{title}")
    if frame.empty:
        print("  (no matching result rows)")
        return
    print(frame[columns].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
