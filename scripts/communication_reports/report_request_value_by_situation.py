"""Report what saved experiments can say about situation-dependent request value.

The committed episode CSVs contain episode totals, not per-request contexts,
hidden-car counts, request identity, or action changes. This report therefore
prints available level-wise request outcomes and states precisely which
situation-level analyses require new logging.
"""

from scripts.communication_reports.communication_report_utils import aggregate_runs, load_episode_results, print_table


def main():
    episodes = load_episode_results()
    summary = aggregate_runs(episodes)
    requested = summary[
        summary["strategy"].isin(["dqn", "random", "planning_value", "full"])
    ].copy()
    requested["sensor_level"] = requested["level"].map(
        lambda value: value.removeprefix("rule_")
    )
    print_table(
        requested.sort_values(["level", "strategy", "cost"]),
        [
            "level", "strategy", "cost", "num_seeds", "return",
            "collision_rate", "success_rate", "travel_time",
            "requests", "bits",
        ],
        "Available episode-level communication outcomes",
    )
    print(
        "\nNot measurable from current CSVs: request value by hidden-car count/road/"
        "time-to-arrival, which neighbor was requested per step, and whether a "
        "request changed the driving action. Those require per-decision logs "
        "(context, request, before/after planned action/value, outcome)."
    )
    print(
        "Current proxy: compare each communication level's 'none' strategy with "
        "its request strategies; this isolates request use from world-model level."
    )


if __name__ == "__main__":
    main()
