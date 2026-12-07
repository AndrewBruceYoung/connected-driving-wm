"""Create one compact figure from the saved communication experiment results.

Run from the repository root:
    uv run python -m scripts.communication_reports.plot_communication_reports

The script does not rerun environments. It saves one PNG and the aggregate
table used to create it under ``evaluations/``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts.communication_reports.communication_report_utils import (
    ROOT,
    aggregate_runs,
    load_episode_results,
    mean_ci95,
    paired_effects,
)


COLORS = {
    "semantic": "#2878B5",
    "kinematic": "#E07A24",
    "lidar": "#2A9D70",
    "grid": "#C79A00",
}


def build_paired_table(episodes, summary):
    rows = []
    for level in sorted(episodes["level"].unique()):
        dqn_rows = summary[
            (summary["level"] == level) & (summary["strategy"] == "dqn")
        ].sort_values("cost")
        for _, run in dqn_rows.iterrows():
            paired = paired_effects(
                episodes, level, "dqn", float(run["cost"]), "none"
            )
            if paired.empty:
                continue
            ret = mean_ci95(paired["delta_return"])
            collisions = mean_ci95(paired["delta_crashed"])
            requests = episodes[
                (episodes["level"] == level)
                & (episodes["strategy"] == "dqn")
                & (episodes["cost"].astype(float) == float(run["cost"]))
            ]["requests"].mean()
            bits = episodes[
                (episodes["level"] == level)
                & (episodes["strategy"] == "dqn")
                & (episodes["cost"].astype(float) == float(run["cost"]))
            ]["bits"].mean()
            rows.append(
                {
                    "level": level,
                    "cost": float(run["cost"]),
                    "paired_seeds": len(paired),
                    "delta_return": ret[0],
                    "delta_return_ci_low": ret[1],
                    "delta_return_ci_high": ret[2],
                    "delta_collision_rate": collisions[0],
                    "delta_collision_ci_low": collisions[1],
                    "delta_collision_ci_high": collisions[2],
                    "requests_per_episode": float(requests),
                    "bits_per_episode": float(bits),
                }
            )
    import pandas as pd

    return pd.DataFrame(rows)


def draw_report(summary, paired, output_path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax_return, ax_collision, ax_requests, ax_bits = axes.flat

    # Panel 1: DQN request-cost sweep.
    for level, color in COLORS.items():
        rows = summary[
            (summary["level"] == level) & (summary["strategy"] == "dqn")
        ].sort_values("cost")
        if rows.empty:
            continue
        ax_return.errorbar(
            rows["cost"], rows["return"], yerr=rows["return_std"],
            marker="o", capsize=3, color=color, label=level,
        )
    ax_return.set_title("DQN driving return vs request cost")
    ax_return.set_xlabel("Cost per answer")
    ax_return.set_ylabel("Episode return")
    ax_return.legend(title="Message")

    # Panel 2: collision rate versus cost.
    for level, color in COLORS.items():
        rows = summary[
            (summary["level"] == level) & (summary["strategy"] == "dqn")
        ].sort_values("cost")
        if rows.empty:
            continue
        ax_collision.errorbar(
            rows["cost"], rows["collision_rate"],
            yerr=rows["collision_rate_std"], marker="o",
            capsize=3, color=color, label=level,
        )
    ax_collision.set_title("DQN collision rate vs request cost")
    ax_collision.set_xlabel("Cost per answer")
    ax_collision.set_ylabel("Collision rate")
    ax_collision.set_ylim(bottom=0)

    # Panel 3: how many answers the learned policy uses.
    for level, color in COLORS.items():
        rows = summary[
            (summary["level"] == level) & (summary["strategy"] == "dqn")
        ].sort_values("cost")
        if rows.empty:
            continue
        ax_requests.plot(
            rows["cost"], rows["requests"], marker="o",
            color=color, label=level,
        )
    ax_requests.set_title("DQN request count vs cost")
    ax_requests.set_xlabel("Cost per answer")
    ax_requests.set_ylabel("Requests per episode")

    # Panel 4: paired improvements against the same level's no-request baseline.
    for level, color in COLORS.items():
        rows = paired[paired["level"] == level].sort_values("bits_per_episode")
        if rows.empty:
            continue
        ax_bits.errorbar(
            rows["bits_per_episode"], rows["delta_return"],
            yerr=np.vstack(
                [
                    rows["delta_return"] - rows["delta_return_ci_low"],
                    rows["delta_return_ci_high"] - rows["delta_return"],
                ]
            ),
            marker="o", capsize=3, color=color, label=level,
        )
    ax_bits.axhline(0, color="black", linewidth=1, linestyle="--")
    ax_bits.set_title("Paired return change vs communication")
    ax_bits.set_xlabel("Bits per episode")
    ax_bits.set_ylabel("Return change vs same-level no-request")
    ax_bits.legend(title="Message")

    for ax in axes.flat:
        ax.grid(True, alpha=0.25)
    fig.suptitle("Communication policy results (existing evaluation runs)", fontsize=14)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "data/results")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "evaluations/communication"
    )
    args = parser.parse_args()
    results_dir = args.results_dir
    if not results_dir.is_absolute():
        results_dir = ROOT / results_dir
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir

    episodes = load_episode_results(results_dir)
    summary = aggregate_runs(episodes)
    paired = build_paired_table(episodes, summary)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "communication_metrics.csv"
    paired_path = output_dir / "paired_dqn_effects.csv"
    plot_path = output_dir / "communication_results.png"
    summary.to_csv(summary_path, index=False)
    paired.to_csv(paired_path, index=False)
    draw_report(summary, paired, plot_path)

    print(f"Loaded {len(episodes)} episode rows from {results_dir}")
    print(f"Saved figure: {plot_path}")
    print(f"Saved aggregate metrics: {summary_path}")
    print(f"Saved paired DQN effects: {paired_path}")
    print(
        "Note: the existing CSVs have episode totals, not per-request contexts; "
        "this figure summarizes policy-level communication outcomes."
    )


if __name__ == "__main__":
    main()
