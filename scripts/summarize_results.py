"""
summarize_results.py
Turn the per-episode CSVs in data/results/ into a summary table and the figures
for the report.

For every experiment we first average over its 200 evaluation episodes. Experiments
that were trained with several seeds (the DQN request policy) are then summarized
as mean and standard deviation across those seeds.

Outputs:
    data/summary.csv                     one row per (level, strategy, cost)
    figures/mpc_tradeoff_return_vs_bits.png     driving return vs communication used (MPC driver)
    figures/mpc_tradeoff_collision_vs_bits.png  collision rate vs communication used (MPC driver)
    figures/mpc_dqn_vs_cost.png                 what the learned request policy does as the cost grows
    figures/rule_*.png                          the same three, for the rule-based driver

Run from the repo folder (after all experiments are done):
    uv run python -m scripts.summarize_results
"""
import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 200)

METRICS = ["return", "return_default", "return_minus_cost", "crashed", "arrived",
           "timeout", "steps", "travel_time", "requests", "bits"]

# One color per communication level (default categorical palette, fixed order), plus a
# marker shape per level so identity never depends on color alone.
LEVEL_STYLE = {
    "semantic":  {"color": "#257de0", "marker": "o", "label": "Semantic"},
    "kinematic": {"color": "#f47230", "marker": "s", "label": "Kinematic"},
    "lidar":     {"color": "#00b894", "marker": "^", "label": "Lidar"},
    "grid":      {"color": "#f2a600", "marker": "D", "label": "Grid"},
}
STRATEGY_FILL = {"dqn": "full", "planning_value": "none", "random": "full", "full": "full"}
INK = "#191919"
INK_2 = "#666666"
GRID = "#e5e5e5"


def load(results_dir):
    files = glob.glob(f"{results_dir}/*.csv")
    if not files:
        raise SystemExit(f"No result CSVs found in {results_dir}/")
    episodes = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return episodes, len(files)


def summarize(episodes):
    # travel time = seconds to cross (1 step = 1 s), only counted for episodes that arrived
    episodes = episodes.copy()
    episodes["travel_time"] = episodes["steps"].where(episodes["arrived"].astype(bool))
    # average over evaluation episodes within each experiment
    per_run = episodes.groupby(["level", "strategy", "cost", "train_seed"])[METRICS].mean().reset_index()
    # then mean and std across training seeds
    grouped = per_run.groupby(["level", "strategy", "cost"])
    summary = grouped[METRICS].mean()
    std = grouped[METRICS].std().fillna(0.0).add_suffix("_std")
    summary = summary.join(std)
    summary["num_seeds"] = grouped.size()
    summary = summary.rename(columns={"crashed": "collision_rate", "arrived": "success_rate",
                                      "timeout": "timeout_rate", "crashed_std": "collision_rate_std",
                                      "arrived_std": "success_rate_std", "timeout_std": "timeout_rate_std"})
    return summary.reset_index()


def style_axes(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)


def base_level(level):
    return level[len("rule_"):] if level.startswith("rule_") else level


def reference_lines(ax, summary, column):
    """Horizontal lines for the no-communication and full-communication baselines
    (full communication = kinematic from both neighbors every step)."""
    none = summary[summary.level.map(base_level) == "none"]
    full = summary[(summary.level.map(base_level) == "kinematic") & (summary.strategy == "full")]
    lines = []
    if len(none):
        lines.append(("no communication", none[column].iloc[0], "--"))
    if len(full):
        lines.append(("full communication", full[column].iloc[0], ":"))

    # If the two lines are close together, put the lower line's label underneath it
    # so the two labels don't overlap.
    y_low, y_high = ax.get_ylim()
    close = len(lines) == 2 and abs(lines[0][1] - lines[1][1]) < 0.06 * (y_high - y_low)
    lowest = min(value for _, value, _ in lines) if lines else None

    for label, value, linestyle in lines:
        ax.axhline(value, color=INK_2, linestyle=linestyle, linewidth=1.2)
        below = close and value == lowest
        ax.annotate(label, xy=(1.0, value), xycoords=("axes fraction", "data"),
                    xytext=(-2, -3 if below else 3), textcoords="offset points",
                    ha="right", va="top" if below else "bottom", fontsize=7, color=INK_2)


def plot_tradeoff(summary, column, ylabel, title, out_path):
    """Each point is one method: x = bits sent per episode, y = the chosen driving metric.
    Filled markers = learned request policy (DQN, one point per cost c, error bars across seeds),
    hollow = planning-value baseline, x = random requests, + = ask both neighbors every step,
    star = the same world model with no requests (drawn at the left edge, since it sends 0 bits).
    Lines connect each level's DQN points."""
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for level, style in LEVEL_STYLE.items():
        rows = summary[summary.level.map(base_level) == level]
        if rows.empty:
            continue
        dqn = rows[rows.strategy == "dqn"].sort_values("cost")
        if len(dqn):
            ax.errorbar(dqn["bits"] + 1, dqn[column], yerr=dqn[f"{column}_std"], color=style["color"],
                        marker=style["marker"], markersize=6, linewidth=2, elinewidth=1, capsize=2,
                        markeredgecolor="white", markeredgewidth=1, label=f"{style['label']} (DQN)")
            last = dqn.iloc[0]  # lowest cost = most communication: label there
            ax.annotate(style["label"], xy=(last["bits"] + 1, last[column]), xytext=(4, 4),
                        textcoords="offset points", fontsize=7, color=INK)
        long = rows[rows.strategy == "dqn_long"].sort_values("cost")
        if len(long):
            ax.errorbar(long["bits"] + 1, long[column], yerr=long[f"{column}_std"], color=style["color"],
                        marker=style["marker"], markersize=6, linewidth=1.5, linestyle="--", elinewidth=1,
                        capsize=2, markerfacecolor="white", markeredgewidth=1.5)
        pv = rows[rows.strategy == "planning_value"]
        ax.scatter(pv["bits"] + 1, pv[column], facecolors="none", edgecolors=style["color"],
                   marker=style["marker"], s=36, linewidths=1.5)
        rnd = rows[rows.strategy == "random"]
        ax.scatter(rnd["bits"] + 1, rnd[column], color=style["color"], marker="x", s=36, linewidths=1.5)
        both = rows[rows.strategy == "full"]
        ax.scatter(both["bits"] + 1, both[column], color=style["color"], marker="+", s=60, linewidths=1.8)
        silent = rows[rows.strategy == "none"] if level != "none" else rows.iloc[0:0]
        ax.scatter(silent["bits"] + 1, silent[column], color=style["color"], marker="*", s=90,
                   edgecolors="white", linewidths=0.5)

    reference_lines(ax, summary, column)
    ax.set_xscale("log")
    ax.set_xlabel("bits sent per episode (+1, log scale)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    style_axes(ax)
    # legend for the marker meanings (colors are labeled directly on the lines)
    handles = [plt.Line2D([], [], color=INK_2, marker="o", linestyle="-", label="DQN request policy")]
    if (summary.strategy == "dqn_long").any():
        handles.append(plt.Line2D([], [], color=INK_2, marker="o", markerfacecolor="white", linestyle="--",
                                  label="DQN, 2,000 training episodes"))
    if (summary.strategy == "planning_value").any():
        handles.append(plt.Line2D([], [], color=INK_2, marker="o", markerfacecolor="none", linestyle="none",
                                  label="planning value"))
    handles += [plt.Line2D([], [], color=INK_2, marker="x", linestyle="none", label="random request"),
               plt.Line2D([], [], color=INK_2, marker="+", markersize=8, linestyle="none",
                          label="both neighbors every step")]
    has_silent = ((summary.strategy == "none") & (summary.level.map(base_level) != "none")).any()
    if has_silent:
        handles.append(plt.Line2D([], [], color=INK_2, marker="*", markersize=9, linestyle="none",
                                  label="same model, no requests"))
    handles += [plt.Line2D([], [], color=s["color"], marker=s["marker"], linestyle="-", label=s["label"])
                for lvl, s in LEVEL_STYLE.items() if lvl in set(summary.level.map(base_level))]
    ax.legend(handles=handles, fontsize=7, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.18), ncol=4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_dqn_vs_cost(summary, title, out_path):
    """Two panels sharing the x axis (request cost c): return, and requests per episode."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3))
    panels = [("return", "average return (crash = -20)"), ("requests", "requests per episode")]
    levels = [lvl for lvl in LEVEL_STYLE if lvl in set(summary.level.map(base_level))]
    for ax, (column, ylabel) in zip(axes, panels):
        for k, level in enumerate(levels):
            style = LEVEL_STYLE[level]
            for strategy, linestyle, suffix in [("dqn", "-", ""), ("dqn_long", "--", ", 2,000 training episodes")]:
                dqn = summary[(summary.level.map(base_level) == level)
                              & (summary.strategy == strategy)].sort_values("cost")
                if dqn.empty:
                    continue
                # shift each line a little sideways so the error bars don't sit on top of each other
                shift = k + (len(levels) if strategy == "dqn_long" else 0)
                x = np.arange(len(dqn)) + (shift - (2 * len(levels) - 1) / 2) * 0.05
                ax.errorbar(x, dqn[column], yerr=dqn[f"{column}_std"], color=style["color"],
                            marker=style["marker"], markersize=6, linewidth=2, elinewidth=1, capsize=2,
                            linestyle=linestyle, markeredgecolor="white", markeredgewidth=1,
                            label=style["label"] + suffix)
                ax.set_xticks(np.arange(len(dqn)), [f"{c:g}" for c in dqn["cost"]])
        if column == "return":
            reference_lines(ax, summary, column)
        ax.set_xlabel("request cost c")
        ax.set_ylabel(ylabel)
        style_axes(ax)
    axes[0].set_title(title, fontsize=10, color=INK, loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, frameon=False, loc="lower center",
               ncol=len(levels) if len(handles) <= len(levels) else 2)
    fig.subplots_adjust(bottom=0.25)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="data/results")
    parser.add_argument("--figures-dir", default="figures")
    args = parser.parse_args()

    episodes, num_files = load(args.results_dir)
    summary = summarize(episodes)
    os.makedirs(args.figures_dir, exist_ok=True)
    summary_path = ("data/summary.csv" if args.results_dir == "data/results"
                    else f"{args.results_dir}/summary.csv")
    summary.to_csv(summary_path, index=False)

    print(f"{num_files} experiment files, {len(episodes)} evaluation episodes\n")
    show = ["level", "strategy", "cost", "num_seeds", "return", "return_std", "return_default",
            "collision_rate", "success_rate", "timeout_rate", "travel_time", "requests", "bits"]
    print(summary[show].round(3).to_string(index=False))

    is_rule = summary.level.str.startswith("rule_")
    for driver, rows, name in [("mpc", summary[~is_rule], "MPC planner"),
                               ("rule", summary[is_rule], "rule-based driver")]:
        if rows.empty:
            continue
        plot_tradeoff(rows, "return", "average return (crash = -20)",
                      f"Driving return vs. communication ({name})",
                      f"{args.figures_dir}/{driver}_tradeoff_return_vs_bits.png")
        plot_tradeoff(rows, "collision_rate", "collision rate",
                      f"Collisions vs. communication ({name})",
                      f"{args.figures_dir}/{driver}_tradeoff_collision_vs_bits.png")
        plot_dqn_vs_cost(rows, f"Learned request policy vs. request cost ({name})",
                         f"{args.figures_dir}/{driver}_dqn_vs_cost.png")
    print(f"\nSaved figures to {args.figures_dir}/ and the table to {summary_path}")