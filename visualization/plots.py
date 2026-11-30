"""Export convergence figures from the CSVs produced by training.train.

Each episode metric uses a trailing arithmetic mean for its own algorithm.
For a window of N episodes, a point averages the current episode and up to
N - 1 preceding episodes. Early points use the available observations.
Successes count as 100 and all other outcomes as 0, giving a mean in percent.
Value Iteration residuals are plotted directly, one per Bellman sweep.
"""

import argparse
import csv
from collections import deque
from pathlib import Path
from tempfile import NamedTemporaryFile

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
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


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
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
        paths = generate_training_plots(args.metrics_dir, args.output_dir, window=args.window)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
