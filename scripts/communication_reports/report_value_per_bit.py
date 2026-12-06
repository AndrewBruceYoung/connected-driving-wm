"""Report paired driving improvement per communication bit."""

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
        strategies = ("dqn", "random", "full", "planning_value")
        for strategy in strategies:
            runs = episodes[
                (episodes["level"] == level) & (episodes["strategy"] == strategy)
            ][["cost", "train_seed"]].drop_duplicates()
            for cost in sorted(runs["cost"].unique()):
                paired = paired_effects(episodes, level, strategy, float(cost), "none")
                if paired.empty:
                    continue
                run_rows = episodes[
                    (episodes["level"] == level)
                    & (episodes["strategy"] == strategy)
                    & (episodes["cost"].astype(float) == float(cost))
                ]
                bits_per_ep = float(run_rows["bits"].mean())
                requests_per_ep = float(run_rows["requests"].mean())
                ret = mean_ci95(paired["delta_return"])
                collision = mean_ci95(paired["delta_crashed"])
                rows.append(
                    {
                        "level": level,
                        "strategy": strategy,
                        "cost": float(cost),
                        "paired_seeds": len(paired),
                        "bits_per_episode": bits_per_ep,
                        "requests_per_episode": requests_per_ep,
                        "delta_return": ret[0],
                        "delta_return_ci_low": ret[1],
                        "delta_return_ci_high": ret[2],
                        "delta_collision_rate": collision[0],
                        "return_gain_per_1000_bits": (
                            1000 * ret[0] / bits_per_ep if bits_per_ep > 0 else float("nan")
                        ),
                        "collision_reduction_per_1000_bits": (
                            -1000 * collision[0] / bits_per_ep
                            if bits_per_ep > 0
                            else float("nan")
                        ),
                    }
                )

    import pandas as pd

    report = pd.DataFrame(rows)
    print_table(
        report.sort_values(["level", "strategy", "cost"]) if not report.empty else report,
        [
            "level", "strategy", "cost", "paired_seeds", "bits_per_episode",
            "requests_per_episode", "delta_return", "delta_return_ci_low",
            "delta_return_ci_high", "delta_collision_rate",
            "return_gain_per_1000_bits", "collision_reduction_per_1000_bits",
        ],
        "Paired value per communication use versus same-level no-request",
    )
    print(
        "\nRates are descriptive (not causal guarantees). Negative collision "
        "delta means the method increased collision rate; confidence intervals "
        "are computed over paired evaluation-seed differences."
    )


if __name__ == "__main__":
    main()
