"""Paired-seed communication ablations with confidence intervals.

For each communication level, compare each strategy to that same level's
no-request baseline. Also report full-communication versus no-request deltas.
"""

from scripts.communication_reports.communication_report_utils import (
    load_episode_results,
    mean_ci95,
    paired_effects,
    print_table,
)


def main():
    episodes = load_episode_results()
    rows = []
    for level in sorted(episodes["level"].unique()):
        strategies = sorted(set(episodes.loc[episodes.level == level, "strategy"]))
        for strategy in strategies:
            if strategy == "none":
                continue
            costs = sorted(
                episodes.loc[
                    (episodes.level == level) & (episodes.strategy == strategy), "cost"
                ].astype(float).unique()
            )
            for cost in costs:
                paired = paired_effects(episodes, level, strategy, cost, "none")
                if paired.empty:
                    continue
                metric_values = {}
                for metric in ("return", "return_minus_cost", "crashed", "arrived", "timeout", "steps"):
                    mean, low, high = mean_ci95(paired[f"delta_{metric}"])
                    metric_values[f"delta_{metric}"] = mean
                    metric_values[f"delta_{metric}_ci_low"] = low
                    metric_values[f"delta_{metric}_ci_high"] = high
                rows.append(
                    {
                        "level": level,
                        "strategy": strategy,
                        "cost": cost,
                        "paired_seeds": len(paired),
                        **metric_values,
                    }
                )

    import pandas as pd

    report = pd.DataFrame(rows)
    print_table(
        report.sort_values(["level", "strategy", "cost"]) if not report.empty else report,
        [
            "level", "strategy", "cost", "paired_seeds",
            "delta_return", "delta_return_ci_low", "delta_return_ci_high",
            "delta_return_minus_cost", "delta_crashed", "delta_arrived",
            "delta_timeout", "delta_steps",
        ],
        "Paired communication ablations vs. same-level no-request",
    )
    print(
        "\nDeltas use common evaluation seeds within each level. Positive "
        "delta_arrived means higher success; negative delta_crashed means fewer crashes."
    )


if __name__ == "__main__":
    main()
