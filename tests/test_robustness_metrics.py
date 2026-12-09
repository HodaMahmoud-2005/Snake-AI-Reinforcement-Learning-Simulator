"""Check paired seed metrics, CSV validation and report exports."""

import csv
import math

import pytest
from PIL import Image

from configs.robustness import CONDITIONS
from evaluation.evaluate import METHODS, _write_csv
from evaluation.robustness import EPISODE_FIELDS
from evaluation.robustness_metrics import aggregate_episodes, generate_metrics, read_episodes
from visualization.robustness_plots import FIGURES, comparison_figure


SEEDS = (51, 52)


@pytest.fixture
def episodes():
    rows = []
    for method in METHODS:
        for seed in SEEDS:
            for condition in CONDITIONS:
                for episode_id in (1, 2):
                    success = condition == "original" and (episode_id == 1 or seed == 52)
                    success |= condition == "starting_states" and seed == 52
                    truncated = condition == "transition_dynamics" and episode_id == 2
                    rows.append(dict(
                        algorithm=method, policy_mode="greedy", condition=condition, training_seed=seed,
                        episode_id=episode_id, evaluation_seed=100_000 + episode_id - 1,
                        start_state_id=episode_id - 1 if condition == "starting_states" else 0,
                        total_reward=120 if success else -60 if truncated else -20,
                        success=success, apples=3 if success else 0,
                        steps=13 if success else 60 if truncated else 1,
                        termination_reason="win" if success else "step_limit" if truncated else "wall_collision",
                        unseen_state_count=int(not success),
                        fallback_count=int(not success and method == "value_iteration"),
                        action_noise_count=int(condition == "transition_dynamics" and not truncated),
                    ))
    return rows


def test_metrics_use_seed_means_and_paired_sample_sd(episodes):
    seeds, summaries = aggregate_episodes(episodes, training_seeds=SEEDS, episodes=2)
    assert len(seeds) == 24
    assert len(summaries) == 12
    original, starts, noise, reward = summaries[:4]
    assert original["algorithm"] == "value_iteration"
    assert original["mean_return"] == 85
    assert original["return_sd"] == pytest.approx(70 / math.sqrt(2))
    assert original["success_rate"] == 0.75
    assert original["success_rate_sd"] == pytest.approx(0.5 / math.sqrt(2))
    assert original["return_delta"] == original["success_delta_pp"] == 0
    assert starts["mean_return"] == 50
    assert starts["return_sd"] == pytest.approx(140 / math.sqrt(2))
    assert starts["return_delta"] == -35
    assert starts["return_delta_sd"] == pytest.approx(70 / math.sqrt(2))
    assert starts["success_delta_pp"] == -25
    assert starts["success_delta_sd_pp"] == pytest.approx(50 / math.sqrt(2))
    assert [row["return_delta"] for row in seeds[2:4]] == [-70, 0]
    assert reward["mean_return"] == -20
    assert reward["success_rate"] == reward["return_sd"] == reward["success_rate_sd"] == 0
    assert noise["collision_rate"] == noise["truncation_rate"] == 0.5
    assert noise["mean_apples"] == 0
    assert noise["unseen_state_rate"] == noise["fallback_rate"] == pytest.approx(2 / 61)
    assert noise["mean_action_noise_count"] == 0.5
    assert noise["action_noise_rate"] == pytest.approx(1 / 61)
    assert starts["n_seeds"] == starts["episodes_per_seed"] == 2
    assert starts["n_episodes"] == 4


@pytest.mark.parametrize("defect,match", [
    ("missing", "Incomplete"),
    ("duplicate", "duplicate"),
    ("wrong_seed", "Unexpected"),
    ("false_win", "Inconsistent"),
])
def test_grid_and_outcome_validation(episodes, defect, match):
    if defect == "missing":
        episodes.pop()
    elif defect == "duplicate":
        episodes.append(episodes[0])
    elif defect == "wrong_seed":
        episodes[0]["training_seed"] = 53
    else:
        episodes[0]["apples"] = 2
    with pytest.raises(ValueError, match=match):
        aggregate_episodes(episodes, training_seeds=SEEDS, episodes=2)


def test_parser_rejects_missing_columns_and_malformed_values(tmp_path, episodes):
    path = tmp_path / "episodes.csv"
    _write_csv(path, episodes, EPISODE_FIELDS[:-1])
    with pytest.raises(ValueError, match="missing required episode columns"):
        read_episodes(path)
    episodes[0]["total_reward"] = "invalid"
    _write_csv(path, episodes, EPISODE_FIELDS)
    with pytest.raises(ValueError, match=r"episodes.csv:2: invalid episode row"):
        read_episodes(path)


def test_reports_and_plots_use_the_same_input(tmp_path, episodes):
    path = tmp_path / "episodes.csv"
    output = tmp_path / "report"
    _write_csv(path, episodes, EPISODE_FIELDS)
    summary = generate_metrics(path, output, training_seeds=SEEDS, episodes=2)
    with (output / "comparison_summary.csv").open(newline="", encoding="utf-8") as file:
        table = list(csv.DictReader(file))
    assert len(table) == 12
    for filename, metric, deviation, title, ylabel, scale in FIGURES:
        figure = comparison_figure(summary, metric, deviation, title, ylabel, scale)
        axis, = figure.axes
        assert "sample SD across 2" in axis.get_title()
        assert axis.get_ylabel() == ylabel
        for artist, row in zip(axis.patches, table, strict=True):
            assert artist.get_height() == pytest.approx(float(row[metric]) * scale)
        for method_index, container in enumerate(axis.containers[::2]):
            for offset, segment in enumerate(container.lines[2][0].get_segments()):
                row = table[method_index * len(CONDITIONS) + offset]
                value, sd = float(row[metric]) * scale, float(row[deviation]) * scale
                assert segment[:, 1] == pytest.approx([value - sd, value + sd])
        with Image.open(output / "figures" / filename) as image:
            assert image.format == "PNG"
            assert image.size == (1800, 900)
            image.verify()

    markdown = (output / "comparison_report.md").read_text(encoding="utf-8")
    assert "mechanically" in markdown and "| Value Iteration | Starting states | 2 | 4 |" in markdown
    first_png = (output / "figures" / "mean_return.png").read_bytes()
    episodes[0]["total_reward"] = 80
    _write_csv(path, episodes, EPISODE_FIELDS)
    updated = generate_metrics(path, output, training_seeds=SEEDS, episodes=2)
    assert updated[0]["mean_return"] == 75
    assert (output / "figures" / "mean_return.png").read_bytes() != first_png
    assert "75.00" in (output / "comparison_report.md").read_text(encoding="utf-8")


def test_stochastic_rows_are_reported_separately(tmp_path, episodes):
    secondary = [dict(row, policy_mode="stochastic") for row in episodes if row["algorithm"] == "reinforce"]
    path = tmp_path / "episodes.csv"
    _write_csv(path, episodes + secondary, EPISODE_FIELDS)
    output = tmp_path / "report"
    generate_metrics(path, output, training_seeds=SEEDS, episodes=2)
    for name, expected_mode, count in (
        ("comparison_summary.csv", "greedy", 12),
        ("stochastic_comparison_summary.csv", "stochastic", 4),
    ):
        with (output / name).open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == count
        assert {row["policy_mode"] for row in rows} == {expected_mode}
    assert (output / "figures" / "stochastic" / "mean_return.png").is_file()
