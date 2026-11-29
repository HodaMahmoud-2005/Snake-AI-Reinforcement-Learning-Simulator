"""Tests for the common training and planning entry point."""

import csv
import math

import pytest

from agents.value_iteration import EnumerationLimitError
from training.train import run_training


def test_rejects_unknown_method():
    with pytest.raises(ValueError, match="method must be"):
        run_training("unknown")


@pytest.mark.parametrize("method", ["q_learning", "reinforce"])
def test_episode_training_returns_policy_and_metrics(tmp_path, method):
    result = run_training(
        method,
        episodes=2,
        seed=123,
        output_dir=tmp_path,
    )

    assert result.method == method
    assert result.policy is not None
    assert len(result.metrics) == 2

    for metric in result.metrics:
        assert metric.method == method
        assert math.isfinite(metric.episode_return)
        assert metric.steps >= 0
        assert metric.apples >= 0
        assert math.isfinite(metric.elapsed_seconds)
        assert metric.elapsed_seconds >= 0
        assert isinstance(metric.success, bool)
        assert isinstance(metric.terminated, bool)
        assert isinstance(metric.truncated, bool)

    assert math.isfinite(result.total_elapsed_seconds)
    assert result.total_elapsed_seconds >= 0

    output_file = tmp_path / f"{method}_episodes.csv"
    assert output_file.exists()

    with output_file.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 2
    assert {
        "method", "episode", "seed", "initial_state_index",
        "episode_return", "steps", "apples", "success",
        "terminated", "truncated", "elapsed_seconds",
    }.issubset(rows[0].keys())


@pytest.mark.parametrize("method", ["q_learning", "reinforce"])
def test_training_results_are_repeatable(tmp_path, method):
    first = run_training(
        method, episodes=3, seed=17, output_dir=tmp_path / "first"
    )
    second = run_training(
        method, episodes=3, seed=17, output_dir=tmp_path / "second"
    )

    def comparable_metrics(result):
        return [
            (
                item.episode,
                item.initial_state_index,
                item.episode_return,
                item.steps,
                item.apples,
                item.success,
                item.terminated,
                item.truncated,
            )
            for item in result.metrics
        ]

    assert comparable_metrics(first) == comparable_metrics(second)


def test_value_iteration_returns_policy_and_separate_residuals(tmp_path):
    result = run_training(
        "value_iteration",
        seed=17,
        output_dir=tmp_path,
        max_states=5000,
        max_iterations=10000,
    )

    assert result.method == "value_iteration"
    assert result.policy is not None
    assert result.metrics == []
    assert result.dp_residuals is not None
    assert math.isfinite(result.total_elapsed_seconds)
    assert result.total_elapsed_seconds >= 0
    assert (tmp_path / "value_iteration_residuals.csv").exists()
    assert (tmp_path / "training_summary.csv").exists()




def test_value_iteration_respects_iteration_budget(tmp_path):
    result = run_training(
        "value_iteration",
        output_dir=tmp_path,
        max_states=5000,
        max_iterations=1,
    )

    assert result.planning_result.solution.iterations == 1
    assert result.planning_result.solution.stopping_reason == (
        "max_iterations_reached"
    )
    assert result.policy is None
    assert len(result.dp_residuals) == 1


def test_value_iteration_respects_enumeration_time_budget(tmp_path):
    with pytest.raises(EnumerationLimitError, match="max_seconds"):
        run_training(
            "value_iteration",
            output_dir=tmp_path,
            max_seconds=1e-12,
        )


def test_training_summary_keeps_all_three_methods(tmp_path):
    run_training("q_learning", episodes=1, seed=23, output_dir=tmp_path)
    run_training("reinforce", episodes=1, seed=23, output_dir=tmp_path)
    run_training(
        "value_iteration",
        seed=23,
        output_dir=tmp_path,
        max_states=5000,
        max_iterations=10000,
    )

    with (tmp_path / "training_summary.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        rows = list(csv.DictReader(file))

    assert {row["method"] for row in rows} == {
        "q_learning", "reinforce", "value_iteration"
    }
    assert len(rows) == 3
