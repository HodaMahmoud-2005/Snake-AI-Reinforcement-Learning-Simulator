"""End-to-end integration tests for the SNAKE-23 command-line entry point."""

from dataclasses import replace

import pytest

from agents.q_learning import QLearningAgent
from configs.settings import GAME_CONFIG, REWARD_CONFIG, RL_CONFIG
from main import main as cli_main
from training.model_io import save_q_learning_agent


@pytest.mark.parametrize(
    "algorithm",
    ["q_learning", "reinforce", "value_iteration"],
)
def test_train_and_evaluate_smoke_for_each_algorithm(
    algorithm,
    tmp_path,
    monkeypatch,
):
    """Train, save, reload and evaluate each real algorithm."""

    import pygame

    def reject_display(*args, **kwargs):
        pytest.fail("Evaluation must not open a Pygame display.")

    monkeypatch.setattr(
        pygame.display,
        "set_mode",
        reject_display,
    )

    model_dir = tmp_path / "models"
    metrics_dir = tmp_path / "training_metrics"
    evaluation_dir = tmp_path / "evaluation"

    train_args = [
        "train",
        "--algorithm", algorithm,
        "--model-dir", str(model_dir),
        "--metrics-dir", str(metrics_dir),
        "--seed", "17",
    ]

    if algorithm == "value_iteration":
        train_args.extend(["--max-iterations", "10000"])
    else:
        train_args.extend(["--episodes", "3"])

    assert cli_main(train_args) == 0

    model_path = model_dir / f"{algorithm}.json"
    assert model_path.is_file()

    evaluate_args = [
        "evaluate",
        "--algorithm", algorithm,
        "--model-dir", str(model_dir),
        "--episodes", "2",
        "--seed", "23",
        "--output-dir", str(evaluation_dir),
    ]

    assert cli_main(evaluate_args) == 0

    assert (evaluation_dir / "evaluation_episodes.csv").is_file()
    assert (evaluation_dir / "evaluation_runs.csv").is_file()
    assert (evaluation_dir / "evaluation_summary.csv").is_file()


def test_evaluate_reports_missing_model(tmp_path, capsys):
    result = cli_main([
        "evaluate",
        "--algorithm", "q_learning",
        "--model-dir", str(tmp_path / "missing"),
        "--episodes", "2",
    ])

    captured = capsys.readouterr()

    assert result == 2
    assert "Model file not found" in captured.err


def test_evaluate_rejects_incompatible_model_configuration(
    tmp_path,
    capsys,
):
    model_dir = tmp_path / "models"
    model_dir.mkdir()

    incompatible_config = replace(
        GAME_CONFIG,
        max_steps=GAME_CONFIG.max_steps - 1,
    )

    save_q_learning_agent(
        QLearningAgent(seed=RL_CONFIG.random_seed),
        model_dir / "q_learning.json",
        game_config=incompatible_config,
        reward_config=REWARD_CONFIG,
        rl_config=RL_CONFIG,
    )

    result = cli_main([
        "evaluate",
        "--algorithm", "q_learning",
        "--model-dir", str(model_dir),
        "--episodes", "2",
        "--output-dir", str(tmp_path / "evaluation"),
    ])

    captured = capsys.readouterr()

    assert result == 2
    assert "Error:" in captured.err


def test_train_rejects_invalid_algorithm():
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["train", "--algorithm", "unknown"])

    assert exc_info.value.code == 2


def test_train_rejects_invalid_episode_count():
    with pytest.raises(SystemExit) as exc_info:
        cli_main([
            "train",
            "--algorithm", "q_learning",
            "--episodes", "0",
        ])

    assert exc_info.value.code == 2


def test_demo_mode_calls_renderer_with_requested_options(
    tmp_path,
    monkeypatch,
):
    import visualization.renderer as renderer

    captured = {}

    def fake_run_demo(
        model_dir,
        *,
        frames_per_second,
        steps_per_second,
        experiment_seed,
    ):
        captured["model_dir"] = model_dir
        captured["fps"] = frames_per_second
        captured["steps_per_second"] = steps_per_second
        captured["seed"] = experiment_seed

    monkeypatch.setattr(renderer, "run_demo", fake_run_demo)

    result = cli_main([
        "demo",
        "--model-dir", str(tmp_path),
        "--seed", "77",
        "--fps", "30",
        "--steps-per-second", "4",
    ])

    assert result == 0
    assert captured == {
        "model_dir": tmp_path,
        "fps": 30,
        "steps_per_second": 4,
        "seed": 77,
    }
