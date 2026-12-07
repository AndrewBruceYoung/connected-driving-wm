"""Compare saved request strategies over communication levels and costs."""

from scripts.communication_reports.communication_report_utils import aggregate_runs, load_episode_results, print_table


def main():
    episodes = load_episode_results()
    summary = aggregate_runs(episodes)
    selected = summary[
        summary["strategy"].isin(["none", "dqn", "random", "planning_value", "full"])
    ].copy()
    selected = selected.sort_values(["level", "cost", "strategy"])
    print_table(
        selected,
        [
            "level", "strategy", "cost", "num_seeds", "return",
            "return_minus_cost", "collision_rate", "success_rate",
            "timeout_rate", "travel_time", "requests", "bits",
        ],
        "Communication-policy comparison across saved runs",
    )
    print(
        "\nInterpretation note: planning_value is an optimistic oracle-style "
        "reference—it evaluates the answer before deciding whether to request."
    )


if __name__ == "__main__":
    main()
