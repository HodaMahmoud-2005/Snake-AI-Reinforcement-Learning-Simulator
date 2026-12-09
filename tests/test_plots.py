"""Tests for convergence and held-out evaluation plots."""

import csv
import errno
from pathlib import Path
from statistics import mean, stdev

import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from training.train import run_training
from visualization.plots import (
    _baseline_vs_tuned_figure,
    _comparison_figure,
    _comparison_rows,
    _save_png,
    _seed_variability_figure,
    _training_figure,
    _value_iteration_figure,
    generate_comparison_plots,
    generate_training_plots,
)


def test_training_curves_use_trailing_means_per_method(tmp_path):
    header = "episode,episode_return,success,apples\n"
    (tmp_path / "q_learning_episodes.csv").write_text(
        header + "3,70,True,3\n1,-20,False,0\n2,10,False,1\n",
        encoding="utf-8",
    )
    (tmp_path / "reinforce_episodes.csv").write_text(
        header + "1,50,True,3\n2,-20,False,0\n",
        encoding="utf-8",
    )

    figure = _training_figure(tmp_path, window=2)
    assert "Trailing mean over up to 2 episodes" in figure.texts[0].get_text()
    assert figure.axes[-1].get_xlabel() == "Training episode"

    expected = (
        ("Episode return (reward)", [-20, -5, 40], [50, 15]),
        ("Success rate (%)", [0, 0, 50], [100, 50]),
        ("Apples collected (count)", [0, 0.5, 2], [3, 1.5]),
    )
    for axis, (label, q_values, reinforce_values) in zip(figure.axes, expected, strict=True):
        assert axis.get_ylabel() == label
        q_learning, reinforce = axis.lines
        assert q_learning.get_label() == "Q-Learning"
        assert reinforce.get_label() == "REINFORCE"
        assert list(q_learning.get_xdata()) == [1, 2, 3]
        assert list(reinforce.get_xdata()) == [1, 2]
        assert list(q_learning.get_ydata()) == q_values
        assert list(reinforce.get_ydata()) == reinforce_values


def test_value_iteration_plots_raw_residuals_including_zero(tmp_path):
    (tmp_path / "value_iteration_residuals.csv").write_text(
        "iteration,residual\n1,110\n2,40\n3,0\n",
        encoding="utf-8",
    )

    figure = _value_iteration_figure(tmp_path)
    axis, = figure.axes
    line, = axis.lines
    assert axis.get_title() == "Value Iteration convergence"
    assert axis.get_xlabel() == "Bellman sweep"
    assert axis.get_ylabel() == "Maximum value change (reward units)"
    assert list(line.get_xdata()) == [1, 2, 3]
    assert list(line.get_ydata()) == [110, 40, 0]


def test_exports_two_readable_pngs_from_trainer_csvs(tmp_path):
    metrics_dir = tmp_path / "metrics"
    output_dir = tmp_path / "figures"
    for method in ("q_learning", "reinforce", "value_iteration"):
        run_training(method, episodes=3, output_dir=metrics_dir)

    paths = generate_training_plots(metrics_dir, output_dir, window=2)
    original = paths[0].read_bytes()
    assert generate_training_plots(metrics_dir, output_dir, window=1) == paths
    assert paths[0].read_bytes() != original

    assert paths == (
        output_dir / "training_learning_curves.png",
        output_dir / "value_iteration_convergence.png",
    )
    assert set(output_dir.iterdir()) == set(paths)
    for path in paths:
        with Image.open(path) as image:
            assert image.format == "PNG"
            assert image.width >= 1000
            assert image.height >= 800
            image.verify()


def test_failed_png_write_preserves_existing_file(tmp_path, monkeypatch):
    path = tmp_path / "training_learning_curves.png"
    path.write_bytes(b"original image")

    def fail_during_write(canvas, file, **kwargs):
        file.write(b"incomplete image")
        raise OSError(errno.EINVAL, "Invalid argument")

    monkeypatch.setattr(FigureCanvasAgg, "print_figure", fail_during_write)

    with pytest.raises(OSError, match="Invalid argument"):
        _save_png(Figure(), path)

    assert path.read_bytes() == b"original image"
    assert list(tmp_path.iterdir()) == [path]


def test_invalid_window_is_reported_before_reading_csvs(tmp_path):
    with pytest.raises(ValueError, match="window must be a positive integer"):
        generate_training_plots(tmp_path, tmp_path, window=0)


BENCHMARK_DIR = (Path(__file__).resolve().parents[1] / "results" / "experiments"
                 / "benchmark" / "baseline")
EXPECTED_COMPARISONS = (
    ("evaluation_comparison.png", "mean_total_reward", "Reward per episode", 1),
    ("success_rate_comparison.png", "win_rate", "Successful episodes (%)", 100),
    ("food_collected_comparison.png", "mean_apples", "Apples per episode", 1),
    ("steps_to_win_comparison.png", "mean_winning_steps", "Steps per winning episode", 1),
    ("training_time_comparison.png", "training_seconds", "Wall-clock seconds per run", 1),
)


@pytest.mark.parametrize("filename,metric,ylabel,scale", EXPECTED_COMPARISONS)
def test_comparison_means_and_sample_sd_match_held_out_seed_runs(filename, metric, ylabel, scale):
    rows = _comparison_rows(BENCHMARK_DIR / "evaluation_summary.csv")
    with (BENCHMARK_DIR / "evaluation_runs.csv").open(newline="", encoding="utf-8") as file:
        runs = list(csv.DictReader(file))
    figure = _comparison_figure(rows, metric, "Comparison", ylabel, scale)
    axis, = figure.axes
    assert axis.get_ylabel() == ylabel
    assert "±1 sample SD across training seeds" in axis.get_title()
    assert [label.get_text() for label in axis.get_xticklabels()] == [
        "Value Iteration\ngreedy (n=3)", "Q-Learning\ngreedy (n=3)",
        "REINFORCE\ngreedy (n=3)", "REINFORCE\nstochastic (n=3)",
    ]
    for index, (row, bar) in enumerate(zip(rows, axis.patches, strict=True)):
        values = [float(run[metric]) for run in runs
                  if (run["method"], run["policy_mode"]) == (row["method"], row["policy_mode"])]
        expected_mean, expected_sd = mean(values) * scale, stdev(values) * scale
        assert bar.get_height() == pytest.approx(expected_mean)
        error_bar = axis.containers[2 * index].lines[2][0]
        segment, = error_bar.get_segments()
        assert segment[:, 0] == pytest.approx([index, index])
        assert segment[:, 1] == pytest.approx([expected_mean - expected_sd, expected_mean + expected_sd])


@pytest.mark.parametrize("missing", ["", "N/A"])
def test_comparison_distinguishes_no_wins_one_winning_seed_and_zero_sd(tmp_path, missing):
    with (BENCHMARK_DIR / "evaluation_summary.csv").open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        fields = reader.fieldnames
    rows[0].update(runs_with_wins=0, mean_winning_steps_mean=missing,
                   mean_winning_steps_std=missing, win_rate_mean=0, win_rate_std=0)
    rows[1].update(runs_with_wins=1, mean_winning_steps_mean=12, mean_winning_steps_std=0,
                   win_rate_mean=0.3, win_rate_std=0.2)
    summary = tmp_path / "evaluation_summary.csv"
    with summary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    parsed = _comparison_rows(summary)
    axis, = _comparison_figure(parsed, "mean_winning_steps", "Steps", "Steps", 1).axes
    assert parsed[0]["mean_winning_steps_mean"] is None
    assert [label.get_text() for label in axis.texts][:2] == ["N/A", "12"]
    assert [bar.get_height() for bar in axis.patches] == pytest.approx([12, 41 / 3, 41 / 3])
    assert axis.containers[0].errorbar is None
    assert axis.containers[2].errorbar is not None

    axis, = _comparison_figure(parsed, "win_rate", "Success", "Percent", 100).axes
    assert [bar.get_height() for bar in axis.patches][:2] == [0, 30]
    segment, = axis.containers[2].lines[2][0].get_segments()
    assert segment[:, 1] == pytest.approx([10, 50])


@pytest.mark.parametrize("invalid", ["invalid", "-1", "inf"])
def test_comparison_rejects_invalid_standard_deviation(tmp_path, invalid):
    header, row, *_ = (BENCHMARK_DIR / "evaluation_summary.csv").read_text().splitlines()
    cells = row.split(",")
    cells[header.split(",").index("win_rate_std")] = invalid
    summary = tmp_path / "evaluation_summary.csv"
    summary.write_text(header + "\n" + ",".join(cells) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"evaluation_summary.csv:2: invalid metric value"):
        generate_comparison_plots(summary, tmp_path)


def test_comparison_requires_winning_steps_column(tmp_path):
    summary = tmp_path / "evaluation_summary.csv"
    header = (BENCHMARK_DIR / summary.name).read_text().splitlines()[0]
    summary.write_text(header.replace("mean_winning_steps_mean,", "") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns mean_winning_steps_mean"):
        generate_comparison_plots(summary, tmp_path)


def test_comparison_exports_five_pngs_without_touching_other_artifacts(tmp_path):
    existing = tmp_path / "seed_variability.png"
    existing.write_bytes(b"existing figure")
    paths = generate_comparison_plots(BENCHMARK_DIR / "evaluation_summary.csv", tmp_path)
    assert paths == tuple(tmp_path / spec[0] for spec in EXPECTED_COMPARISONS)
    assert set(tmp_path.iterdir()) == {*paths, existing}
    assert existing.read_bytes() == b"existing figure"
    for path in paths:
        with Image.open(path) as image:
            assert image.format == "PNG"
            assert image.size == (1800, 900)
            image.verify()


def test_seed_variability_distinguishes_zero_missing_and_single_seed(tmp_path):
    summary = tmp_path / "evaluation_summary.csv"
    summary.write_text(
        "method,policy_mode,runs,win_rate_std,mean_discounted_return_std,"
        "mean_total_reward_std,mean_steps_std\n"
        "value_iteration,greedy,3,0,0,0,0\n"
        "q_learning,greedy,1,0,0,0,0\n"
        "reinforce,stochastic,3,0,3.954,1.155,\n",
        encoding="utf-8",
    )

    figure = _seed_variability_figure(summary)
    wins, discounted, reward, steps = figure.axes
    assert "Identical win rates across seeds" in figure.texts[0].get_text()
    assert all(axis.get_ylim()[0] == 0 for axis in figure.axes)
    assert [text.get_text() for text in wins.texts] == ["0", "N/A", "0"]
    assert [line.get_color() for line in wins.lines] == ["#047857", "#B45309"]
    assert all(not line.get_clip_on() for line in wins.lines)
    assert [bar.get_height() for bar in discounted.patches] == [0, 3.954]
    assert [bar.get_height() for bar in reward.patches] == [0, 1.155]
    assert [text.get_text() for text in steps.texts] == ["0", "N/A", "N/A"]
    assert len(steps.lines) == 1
    assert list(wins.get_yticks()) == [0]


@pytest.mark.parametrize("selected_alpha,matches_defaults", [(0.01, True), (0.02, False)])
def test_baseline_vs_tuned_shows_actual_rewards_and_signed_differences(
    tmp_path, selected_alpha, matches_defaults
):
    comparison = tmp_path / "comparison_summary.csv"
    comparison.write_text(
        "method,policy_mode,baseline_mean_total_reward_mean,tuned_mean_total_reward_mean,"
        "delta_mean_total_reward_mean\n"
        "value_iteration,greedy,120,120,0\n"
        "q_learning,greedy,118,119,1\n"
        "reinforce,greedy,120,118,-2\n"
        "reinforce,stochastic,119.5,119.5,0\n",
        encoding="utf-8",
    )
    figure = _baseline_vs_tuned_figure(comparison, {
        "baseline_defaults": {"reinforce_alpha": 0.01},
        "overrides": {"reinforce": {"reinforce_alpha": selected_alpha}},
    })
    rewards, delta = figure.axes
    assert ("match the original defaults" in figure.texts[0].get_text()) == matches_defaults
    assert [[bar.get_height() for bar in group] for group in rewards.containers] == [
        [120, 118, 120, 119.5], [120, 119, 118, 119.5],
    ]
    assert [label.get_text() for label in delta.get_xticklabels()][-2:] == [
        "reinforce\ngreedy", "reinforce\nstochastic",
    ]
    assert [label.get_text() for label in delta.texts] == ["0", "+1", "-2", "0"]
    assert list(delta.lines[0].get_ydata()) == [0, 0]
    assert [line.get_marker() for line in delta.lines[1:]] == ["o", "o"]
