"""Export convergence and algorithm comparison figures from recorded CSVs.

Each episode metric uses a trailing arithmetic mean for its own algorithm.
For a window of N episodes, a point averages the current episode and up to
N - 1 preceding episodes. Early points use the available observations.
Successes count as 100 and all other outcomes as 0, giving a mean in percent.
Value Iteration residuals are plotted directly, one per Bellman sweep.
"""

import argparse
import csv
import json
import warnings
from collections import deque
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
ALGORITHM_COLORS = {"value_iteration": "#047857", "q_learning": "#1D4ED8", "reinforce": "#B45309"}
EPISODE_LOGS = (
    ("q_learning_episodes.csv", "Q-Learning", "#1D4ED8", "-"),
    ("reinforce_episodes.csv", "REINFORCE", "#B45309", "--"),
)


def _read_metrics(path, columns):
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        missing = set(columns) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")

        rows = []
        for row in reader:
            try:
                rows.append(tuple(parse(row[name]) for name, parse in columns.items()))
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{reader.line_num}: invalid metric value") from error

    if not rows:
        raise ValueError(f"{path}: no metric rows")
    return rows


def _success_percent(value):
    percentages = {"True": 100.0, "False": 0.0}
    if value not in percentages:
        raise ValueError("Expected the True or False value written by the trainer")
    return percentages[value]


def _trailing_mean(values, window):
    recent = deque()
    total = 0.0
    averages = []
    for value in values:
        if len(recent) == window:
            total -= recent.popleft()
        recent.append(value)
        total += value
        averages.append(total / len(recent))
    return averages


def _training_figure(metrics_dir, window):
    figure = Figure(figsize=(9, 8), layout="constrained")
    axes = figure.subplots(3, 1, sharex=True)
    figure.suptitle(
        f"Training learning curves\n"
        f"Trailing mean over up to {window} episodes"
    )

    columns = {
        "episode": int,
        "episode_return": float,
        "success": _success_percent,
        "apples": int,
    }
    for filename, method, color, linestyle in EPISODE_LOGS:
        rows = _read_metrics(metrics_dir / filename, columns)
        episodes, returns, successes, apples = zip(*sorted(rows))
        for axis, values in zip(axes, (returns, successes, apples)):
            axis.plot(
                episodes,
                _trailing_mean(values, window),
                label=method,
                color=color,
                linestyle=linestyle,
                marker="o" if len(episodes) <= 30 else None,
                markersize=4,
            )

    for axis, label in zip(
        axes, ("Episode return (reward)", "Success rate (%)", "Apples collected (count)")
    ):
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
    axes[0].legend()
    axes[1].set_ylim(-5, 105)
    axes[1].set_yticks([0, 25, 50, 75, 100])
    apples_limit = max(1, axes[2].get_ylim()[1])
    axes[2].set_ylim(-0.05 * apples_limit, apples_limit)
    axes[2].set_xlabel("Training episode")
    axes[2].xaxis.set_major_locator(MaxNLocator(integer=True))
    return figure


def _value_iteration_figure(metrics_dir):
    rows = _read_metrics(
        metrics_dir / "value_iteration_residuals.csv",
        {"iteration": int, "residual": float},
    )
    sweeps, residuals = zip(*sorted(rows))
    figure = Figure(figsize=(9, 4.5), layout="constrained")
    axis = figure.subplots()
    axis.plot(
        sweeps,
        residuals,
        color="#047857",
        marker="o" if len(sweeps) <= 30 else None,
        markersize=4,
    )
    axis.set_title("Value Iteration convergence")
    axis.set_xlabel("Bellman sweep")
    axis.set_ylabel("Maximum value change (reward units)")
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(alpha=0.25)
    return figure


def _save_png(figure, path):
    # Render before replacing the destination, and close the handle before
    # renaming the temporary file on Windows.
    file = NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    temporary_path = Path(file.name)
    try:
        with file:
            FigureCanvasAgg(figure).print_figure(file, format="png", dpi=200)
        try:
            temporary_path.replace(path)
        except OSError as error:
            raise OSError(
                f"Could not replace {path}: {error.strerror or error}. "
                "Close any app holding the file or choose another --output-dir."
            ) from error
    finally:
        temporary_path.unlink(missing_ok=True)


def generate_training_plots(metrics_dir=METRICS_DIR, output_dir=FIGURES_DIR, *, window=100):
    """Read one CSV per method and return the paths of the two exported PNGs."""
    if type(window) is not int or window < 1:
        raise ValueError("window must be a positive integer")

    metrics_dir = Path(metrics_dir)
    output_dir = Path(output_dir)
    training = _training_figure(metrics_dir, window)
    value_iteration = _value_iteration_figure(metrics_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    training_path = output_dir / "training_learning_curves.png"
    planning_path = output_dir / "value_iteration_convergence.png"
    _save_png(training, training_path)
    _save_png(value_iteration, planning_path)
    return training_path, planning_path


def _experiment_curve(paths, column, parse, window):
    histories = [
        sorted(_read_metrics(path, {"episode": int, column: parse}))
        for path in paths
    ]
    episodes = [episode for episode, _ in histories[0]]
    if any([episode for episode, _ in run] != episodes for run in histories):
        raise ValueError(f"{column}: seed runs must use aligned episode indices")
    smooth = np.array([_trailing_mean((value for _, value in run), window) for run in histories])
    return episodes, smooth.mean(axis=0), smooth.std(axis=0, ddof=1 if len(paths) > 1 else 0)


def _experiment_curves(root, paths_by_method, panels, title, filename, window, suffix):
    figure = Figure(figsize=(9, 2.6 * len(panels) + 1.2), layout="constrained")
    axes = figure.subplots(len(panels), 1, sharex=True, squeeze=False).ravel()
    figure.suptitle(f"{title}{suffix}\nTrailing mean over up to {window} episodes")
    for axis, (column, label, parse) in zip(axes, panels):
        for filename_key, method, color, style in EPISODE_LOGS:
            paths = paths_by_method.get(filename_key, [])
            if not paths:
                continue
            with paths[0].open(newline="", encoding="utf-8") as file:
                sample = next(csv.DictReader(file), {})
            if not sample.get(column):
                continue
            episodes, mean, std = _experiment_curve(paths, column, parse, window)
            axis.plot(episodes, mean, color=color, linestyle=style, label=method)
            if len(paths) > 1:
                axis.fill_between(episodes, mean - std, mean + std, color=color, alpha=0.16)
        if not axis.lines:
            return
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
        if column == "success":
            axis.set_ylim(-5, 105)
    axes[0].legend()
    axes[-1].set_xlabel("Training episode")
    axes[-1].xaxis.set_major_locator(MaxNLocator(integer=True))
    _save_png(figure, root / "figures" / filename)


COMPARISON_METRICS = (
    ("evaluation_comparison.png", "mean_total_reward",
     "Mean total evaluation reward", "Reward per episode", 1),
    ("success_rate_comparison.png", "win_rate",
     "Evaluation success rate", "Successful episodes (%)", 100),
    ("food_collected_comparison.png", "mean_apples",
     "Mean food collected", "Apples per episode", 1),
    ("steps_to_win_comparison.png", "mean_winning_steps",
     "Mean steps to win (winning episodes only)", "Steps per winning episode", 1),
    ("training_time_comparison.png", "training_seconds",
     "Mean training and planning time", "Wall-clock seconds per run", 1),
)
METHOD_NAMES = {
    "value_iteration": "Value Iteration",
    "q_learning": "Q-Learning",
    "reinforce": "REINFORCE",
}


def _optional_number(raw):
    if raw is not None and raw.strip().casefold() in ("", "n/a", "na", "nan"):
        return None
    value = float(raw)
    if not np.isfinite(value):
        raise ValueError("Expected a finite metric value")
    return value


def _standard_deviation(raw):
    value = _optional_number(raw)
    if value is not None and value < 0:
        raise ValueError("Expected a nonnegative standard deviation")
    return value


def _comparison_rows(summary_path):
    columns = {"method": str, "policy_mode": str,
               "runs": int, "runs_with_wins": int}
    for _, metric, *_ in COMPARISON_METRICS:
        columns[f"{metric}_mean"] = _optional_number
        columns[f"{metric}_std"] = _standard_deviation
    return [dict(zip(columns, row, strict=True)) for row in _read_metrics(summary_path, columns)]


def _comparison_figure(rows, metric, title, ylabel, scale, suffix=""):
    winning_steps = metric == "mean_winning_steps"
    figure = Figure(figsize=(9, 4.5), layout="constrained")
    axis = figure.subplots()
    axis.set_title(f"{title}{suffix}\nError bars show ±1 sample SD across training seeds",
                   pad=12)
    labels = []
    for index, row in enumerate(rows):
        method, mode = row["method"], row["policy_mode"]
        count = row["runs_with_wins"] if winning_steps else row["runs"]
        labels.append(f"{METHOD_NAMES[method]}\n{mode} (n={count})")
        mean, sd = row[f"{metric}_mean"], row[f"{metric}_std"]
        if mean is None or count == 0:
            axis.text(index, 0.05, "N/A", transform=axis.get_xaxis_transform(),
                      ha="center", color="#555555")
            continue

        value = mean * scale
        error = sd * scale if sd is not None and count > 1 else None
        color = ALGORITHM_COLORS[method]
        axis.bar(index, value, width=0.58, color=color, yerr=error, capsize=5,
                 error_kw={"ecolor": "#202020", "elinewidth": 1.3, "capthick": 1.3},
                 zorder=3)
        direction = 1 if value >= 0 else -1
        axis.annotate(f"{value:.4g}", (index, value + direction * (error or 0)),
                      xytext=(0, 7 * direction), textcoords="offset points",
                      ha="center", va="bottom" if direction > 0 else "top")

    axis.set_xticks(range(len(labels)), labels)
    axis.set_xlim(-0.6, len(labels) - 0.4)
    axis.set_ylabel(ylabel)
    axis.set_xlabel("Algorithm and evaluation mode (n = contributing training seeds)")
    axis.margins(y=0.17)
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    return figure


def generate_comparison_plots(summary_path, output_dir=FIGURES_DIR, *, suffix=""):
    """Export five comparison charts using the evaluation summary's seed aggregates."""
    rows = _comparison_rows(Path(summary_path))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for filename, metric, title, ylabel, scale in COMPARISON_METRICS:
        path = output_dir / filename
        _save_png(_comparison_figure(rows, metric, title, ylabel, scale, suffix), path)
        paths.append(path)
    return tuple(paths)


def _seed_variability_figure(summary_path, suffix=""):
    """Plot reported sample standard deviations of per-seed evaluation metrics."""
    with summary_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        return None

    panels = (
        ("win_rate_std", "Win rate", "SD (proportion)"),
        ("mean_discounted_return_std", "Discounted return", "SD (reward units)"),
        ("mean_total_reward_std", "Total reward", "SD (reward units)"),
        ("mean_steps_std", "Episode length", "SD (steps)"),
    )
    labels = [f"{row['method'].replace('_', ' ')}\n{row.get('policy_mode', '')}" for row in rows]
    figure = Figure(figsize=(12, 7.5), layout="constrained")
    figure.suptitle(
        f"Across-seed evaluation variability{suffix}\n"
        "Identical win rates across seeds produce zero standard deviation. "
        "N/A marks missing data or fewer than two seed runs."
    )
    for axis, (column, title, unit) in zip(figure.subplots(2, 2).flat, panels, strict=True):
        values = []
        for index, row in enumerate(rows):
            raw = (row.get(column) or "").strip()
            if raw.casefold() in ("", "n/a", "na", "nan") or row.get("runs") in ("0", "1"):
                axis.text(index, 0.05, "N/A", transform=axis.get_xaxis_transform(),
                          ha="center", va="bottom", color="#555555", fontsize=9)
                continue
            value = float(raw)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{summary_path}: invalid standard deviation for {column}: {raw}")
            values.append(value)
            color = ALGORITHM_COLORS[row["method"]]
            axis.bar(index, value, color=color, zorder=2)
            if value == 0:
                axis.plot(index, 0, marker="o", markersize=5, color=color,
                          clip_on=False, zorder=4)
            axis.annotate(f"{value:.4g}", xy=(index, value), xytext=(0, 6),
                          textcoords="offset points", ha="center", va="bottom", fontsize=9)
        axis.set_title(title)
        axis.set_ylabel(unit)
        axis.set_xticks(range(len(labels)), labels)
        maximum = max(values, default=0)
        axis.set_ylim(0, maximum * 1.2 if maximum else 1)
        if maximum == 0:
            axis.set_yticks([0])
        axis.grid(axis="y", alpha=0.25)
    return figure


def _save_seed_variability(root, suffix=""):
    summary_path = root / "evaluation_summary.csv"
    if summary_path.is_file():
        figure = _seed_variability_figure(summary_path, suffix)
        if figure is not None:
            _save_png(figure, root / "figures" / "seed_variability.png")


def _baseline_vs_tuned_figure(comparison_path, manifest):
    """Show the paired benchmark rewards and their recorded differences."""
    with comparison_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        return None

    metrics = ("baseline", "tuned", "delta")
    baseline, tuned, differences = (
        [float(row[f"{metric}_mean_total_reward_mean"]) for row in rows]
        for metric in metrics
    )
    labels = [f"{row['method'].replace('_', ' ')}\n{row['policy_mode']}" for row in rows]
    colors = [ALGORITHM_COLORS[row["method"]] for row in rows]
    positions = np.arange(len(rows))
    width = 0.34
    figure = Figure(figsize=(10, 7), layout="constrained")
    rewards, delta = figure.subplots(2, 1, sharex=True)

    defaults = manifest.get("baseline_defaults") or {}
    overrides = manifest.get("overrides") or {}
    selected = [(name, value) for parameters in overrides.values() for name, value in parameters.items()]
    title = "Paired benchmark: baseline vs. tuned"
    if selected and all(name in defaults and value == defaults[name] for name, value in selected):
        title += "\nSelected hyperparameters match the original defaults."
    figure.suptitle(title)

    original_bars = rewards.bar(positions - width / 2, baseline, width,
                                color=colors, alpha=0.5, label="Baseline")
    tuned_bars = rewards.bar(positions + width / 2, tuned, width, color=colors, label="Tuned")
    for bars in (original_bars, tuned_bars):
        rewards.bar_label(bars, labels=[f"{bar.get_height():.2f}" for bar in bars],
                          padding=4, fontsize=9)
    rewards.set_title("Evaluation rewards")
    rewards.set_ylabel("Mean episode reward")
    rewards.legend(loc="best")
    rewards.margins(y=0.20)

    delta.axhline(0, color="#555555", linewidth=1, zorder=2)
    delta.bar(positions, differences, width * 1.5, color=colors, zorder=3)
    for position, difference, color in zip(positions, differences, colors, strict=True):
        if difference == 0:
            delta.plot(position, 0, marker="o", markersize=5, color=color, zorder=4)
        delta.annotate(f"{difference:+.4g}" if difference else "0", (position, difference),
                       xytext=(0, 6 if difference >= 0 else -6), textcoords="offset points",
                       ha="center", va="bottom" if difference >= 0 else "top", fontsize=9)
    delta.set_title("Reward difference (tuned minus baseline)")
    delta.set_ylabel("Mean reward difference")
    delta.set_xticks(positions, labels)
    delta.margins(y=0.25)
    if not any(differences):
        delta.set_yticks([0])
    for axis in (rewards, delta):
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
    return figure


def _save_baseline_vs_tuned(root, manifest):
    comparison_path = root / "comparison_summary.csv"
    if comparison_path.is_file():
        figure = _baseline_vs_tuned_figure(comparison_path, manifest)
        if figure is not None:
            _save_png(figure, root / "figures" / "baseline_vs_tuned.png")


def generate_experiment_plots(root, *, window=100):
    """Read isolated run CSVs and export only figures supported by their data."""
    root = Path(root)
    if type(window) is not int or window < 1:
        raise ValueError("window must be a positive integer")
    config_path = root / "experiment_config.json"
    manifest = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    smoke = manifest.get("mode") == "smoke"
    suffix = " (smoke test)" if smoke else ""
    runs = root / "runs"
    if not runs.is_dir():
        children = [path for path in (root / "baseline", root / "tuned") if path.is_dir()]
        children.extend(sorted((root / "candidates").glob("*/*/runs")))
        if not children:
            raise ValueError(f"{root}: no experiment run CSVs")
        for child in children:
            generate_experiment_plots(child.parent if child.name == "runs" else child, window=window)
        (root / "figures").mkdir(exist_ok=True)
        _save_baseline_vs_tuned(root, manifest)
        return

    (root / "figures").mkdir(exist_ok=True)
    paths_by_method = {
        filename: sorted(runs.glob(f"{filename.removesuffix('_episodes.csv')}/seed_*/metrics/{filename}"))
        for filename, *_ in EPISODE_LOGS
    }
    available = [paths[0] for paths in paths_by_method.values() if paths]
    if available and any(
        len(_read_metrics(path, {"episode": int})) < window for path in available
    ):
        warnings.warn("Training budget is shorter than the smoothing window. "
                      "Use these curves only to inspect the available short runs.", stacklevel=2)
    if available:
        panels = [
            ("episode_return", "Reward", float), ("success", "Win rate (%)", _success_percent),
            ("apples", "Apples per episode", int),
        ]
        _experiment_curves(root, paths_by_method, panels, "Training learning curves",
                           "training_learning_curves.png", window, suffix)
        diagnostics = [
            ("discounted_return", "Discounted return", "discounted_return_curves"),
            ("steps", "Steps per episode", "episode_length_curves"),
            ("epsilon", "Exploration probability", "q_learning_epsilon_decay"),
            ("mean_abs_td_error", "Mean absolute TD error", "q_learning_td_error"),
            ("gradient_norm", "Gradient L2 norm", "reinforce_gradient_norm"),
            ("policy_entropy", "Policy entropy (nats)", "reinforce_policy_entropy"),
        ]
        for column, label, filename in diagnostics:
            _experiment_curves(root, paths_by_method, [(column, label, float)], label,
                               f"{filename}.png", window, suffix)
    plans = sorted(runs.glob("value_iteration/seed_*/metrics/value_iteration_residuals.csv"))
    if plans:
        figure = _value_iteration_figure(plans[0].parent)
        figure.axes[0].set_title("Value Iteration convergence" + suffix)
        _save_png(figure, root / "figures" / "value_iteration_convergence.png")
    summary_path = root / "evaluation_summary.csv"
    if summary_path.is_file():
        generate_comparison_plots(summary_path, root / "figures", suffix=suffix)
    _save_seed_variability(root, suffix)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--evaluation-summary", type=Path,
                        help="export comparisons from an existing evaluation_summary.csv")
    parser.add_argument("--metrics-dir", type=Path, default=METRICS_DIR)
    parser.add_argument("--output-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument(
        "--window",
        type=int,
        default=100,
        help="trailing mean over up to this many episodes (default: %(default)s)",
    )
    args = parser.parse_args()
    try:
        if args.evaluation_summary is None:
            paths = generate_training_plots(args.metrics_dir, args.output_dir, window=args.window)
        else:
            paths = generate_comparison_plots(args.evaluation_summary, args.output_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
