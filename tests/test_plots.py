"""Tests for training and planning convergence plots."""

import errno

import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from training.train import run_training
from visualization.plots import (
    _baseline_vs_tuned_figure,
    _save_png,
    _seed_variability_figure,
    _training_figure,
    _value_iteration_figure,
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


# TODO(SNAKE-19): Test comparison charts with held-out evaluation records,
# including methods without winning episodes.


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
