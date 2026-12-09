"""Report figures for paired robustness comparisons."""

from matplotlib.figure import Figure
import numpy as np

from configs.robustness import CONDITIONS
from visualization.plots import ALGORITHM_COLORS, METHOD_NAMES, _save_png


CONDITION_NAMES = {
    "original": "Original",
    "starting_states": "Starting states",
    "transition_dynamics": "Action noise",
    "reward_schedule": "Reduced food reward",
}
FIGURES = (
    ("mean_return.png", "mean_return", "return_sd", "Mean undiscounted episode return",
     "Reward per episode", 1),
    ("success_rate.png", "success_rate", "success_rate_sd", "Success rate",
     "Successful episodes (%)", 100),
    ("return_change.png", "return_delta", "return_delta_sd", "Return change from original",
     "Reward per episode (variant minus original)", 1),
    ("success_change.png", "success_delta_pp", "success_delta_sd_pp",
     "Success-rate change from original", "Percentage points (variant minus original)", 1),
)


def comparison_figure(rows, metric, deviation, title, ylabel, scale):
    methods = tuple(dict.fromkeys(row["algorithm"] for row in rows))
    by_group = {(row["algorithm"], row["condition"]): row for row in rows}
    figure = Figure(figsize=(9, 4.5), layout="constrained")
    axis = figure.subplots()
    first = rows[0]
    paired = "paired " if "delta" in metric else ""
    axis.set_title(
        f"{title} ({first['policy_mode']})\n"
        f"Error bars show ±1 sample SD across {first['n_seeds']} {paired}training seeds",
        pad=12,
    )
    positions = np.arange(len(CONDITIONS))
    width = 0.68 / len(methods)
    for index, method in enumerate(methods):
        groups = [by_group[method, condition] for condition in CONDITIONS]
        axis.bar(
            positions + (index - (len(methods) - 1) / 2) * width,
            [row[metric] * scale for row in groups], width=width,
            yerr=[row[deviation] * scale for row in groups], capsize=4,
            color=ALGORITHM_COLORS[method], label=METHOD_NAMES[method], zorder=3,
            error_kw={"ecolor": "#202020", "elinewidth": 1.3, "capthick": 1.3},
        )
    axis.set_xticks(positions, [CONDITION_NAMES[condition] for condition in CONDITIONS])
    axis.set_ylabel(ylabel)
    axis.axhline(0, color="#555555", linewidth=0.8, zorder=2)
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    if paired:
        axis.use_sticky_edges = False
    axis.margins(y=0.16)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=len(methods), frameon=False)
    return figure


def save_comparison_figures(rows, directory):
    directory.mkdir(parents=True, exist_ok=True)
    for filename, *spec in FIGURES:
        _save_png(comparison_figure(rows, *spec), directory / filename)
