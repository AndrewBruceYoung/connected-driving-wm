"""Estimate actionable request value from saved episode results.

The current result CSVs do not store per-request observations or planner actions,
so a literal answer-use rate cannot be reconstructed. This script reports the
available episode-level proxy: paired outcome improvement per request/bit versus
the same communication level with no requests, and specifies missing logging.
"""

from scripts.communication_reports.communication_report_utils import (
    aggregate_runs,
    load_episode_results,
    mean_ci95,
    paired_effects,
    print_table,
)


def main():
    episodes = load_episode_results()
    summary = aggregate_runs(episodes)
    rows = []
    levels = sorted(episodes["level"].unique())
    for level in levels:
        if level.startswith("rule_"):
            strategies = ("dqn", "random", "full")
        else:
            strategies = ("dqn", "random", "full", "planning_value")
        for strategy in strategies:
            candidates = summary[
                (summary["level"] == level)
                & (summary["strategy"] == strategy)
            ]
            for _, run in candidates.iterrows():
                paired = paired_effects(
                    episodes, level, strategy, float(run["cost"]), "none"
                )
                if paired.empty:
                    continue
                d_return = mean_ci95(paired["delta_return"])
                d_collision = mean_ci95(paired["delta_crashed"])
                d_success = mean_ci95(paired["delta_arrived"])
                total_requests = float(run["requests"])
                rows.append(
                    {
                        "level": level,
                        "strategy": strategy,
                        "cost": run["cost"],
                        "paired_seeds": len(paired),
                        "dqn_train_seeds": paired["train_seed"].nunique(),
                        "delta_return": d_return[0],
                        "delta_return_ci_low": d_return[1],
                        "delta_return_ci_high": d_return[2],
                        "delta_collision_rate": d_collision[0],
                        "delta_success_rate": d_success[0],
                        "requests_per_episode": total_requests,
                        "return_gain_per_request": (
                            d_return[0] / total_requests if total_requests > 0 else float("nan")
                        ),
                        "bits_per_episode": run["bits"],
                    }
                )

    import pandas as pd

    report = pd.DataFrame(rows)
    print_table(
        report.sort_values(["level", "strategy", "cost"]) if not report.empty else report,
        [
            "level", "strategy", "cost", "paired_seeds", "dqn_train_seeds", "delta_return",
            "delta_return_ci_low", "delta_return_ci_high", "delta_collision_rate",
            "delta_success_rate", "requests_per_episode", "return_gain_per_request",
            "bits_per_episode",
        ],
        "Paired episode-level request value proxy (versus same-level no-request)",
    )
    print(
        "\nThis is not a literal 'useful answer' rate: existing CSVs lack per-step "
        "request identity and action/value changes. A literal rate needs those "
        "decision records; here, paired episode deltas are the strongest available proxy."
    )


if __name__ == "__main__":
    main()
