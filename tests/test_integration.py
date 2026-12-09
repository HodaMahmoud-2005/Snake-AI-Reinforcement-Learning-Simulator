"""End-to-end integration tests for the SNAKE-23 command-line entry point."""

from dataclasses import replace

import pytest

from agents.q_learning import QLearningAgent
from configs.settings import GAME_CONFIG, REWARD_CONFIG, RL_CONFIG
from main import main as cli_main
from evaluation import robustness
from training.freeze_policies import POLICIES_DIR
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


@pytest.mark.parametrize("flags", [[], ["--robustness"]])
def test_demo_commands_open_same_frozen_policy_view(flags, monkeypatch):
    import pygame
    from visualization.renderer import DemoView

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    batches = iter([[], [pygame.event.Event(pygame.QUIT)]])
    monkeypatch.setattr(pygame.event, "get", lambda: next(batches))
    draw = DemoView.draw
    observed = []

    def inspect(self, surface, session):
        observed.append((session.variant, session.policy_dir, session.training_seeds, session.training_seed))
        draw(self, surface, session)

    monkeypatch.setattr(DemoView, "draw", inspect)
    assert cli_main(["demo", *flags]) == 0
    assert observed == [("original", POLICIES_DIR, (51, 52, 53, 54, 55), 51)]


def test_robustness_help_reuses_runner_options(capsys):
    with pytest.raises(SystemExit) as error:
        cli_main(["robustness", "--help"])
    assert error.value.code == 0
    help_text = capsys.readouterr().out
    assert all(option in help_text for option in ("--policy-dir", "--output-dir", "--smoke"))
    assert "--episodes" not in help_text


def test_robustness_full_dispatch_preserves_fixed_protocol(tmp_path, monkeypatch):
    calls = []

    def record_run(policy_dir, output_dir, *, episodes):
        calls.append((policy_dir, output_dir, episodes))
        return {"episode_count": 6000, "failure_trace_count": 0}

    monkeypatch.setattr(robustness, "run_evaluation", record_run)
    output = tmp_path / "full"
    assert cli_main(["robustness", "--policy-dir", str(POLICIES_DIR), "--output-dir", str(output)]) == 0
    assert calls == [(POLICIES_DIR, output, 100)]


def test_robustness_cli_smoke_matches_module_output(tmp_path, monkeypatch):
    import pygame
    from training import freeze_policies, train

    def forbidden(*args, **kwargs):
        pytest.fail("The robustness CLI must neither train nor open a display.")

    monkeypatch.setattr(train, "run_training", forbidden)
    monkeypatch.setattr(freeze_policies, "run_training", forbidden)
    monkeypatch.setattr(pygame.display, "set_mode", forbidden)
    cli_output, module_output = tmp_path / "cli", tmp_path / "module"
    options = ["--smoke", "--policy-dir", str(POLICIES_DIR), "--output-dir"]
    assert cli_main(["robustness", *options, str(cli_output)]) == 0
    robustness.main([*options, str(module_output)])
    for name in (robustness.EPISODES_FILE, robustness.CONFIG_FILE, robustness.TRACES_FILE):
        assert (cli_output / name).read_bytes() == (module_output / name).read_bytes()
    assert len((cli_output / robustness.EPISODES_FILE).read_text().splitlines()) == 241


@pytest.mark.parametrize("arguments, message", [
    (["robustness", "--episodes", "10"], "unrecognized arguments"),
    (["robustness", "--condition", "original"], "unrecognized arguments"),
    (["demo", "--model-dir", "results/experiments/baseline", "--seed", "42"], "python main.py demo"),
    (["demo", "--experiment-dir", "results/experiments/baseline"], "python main.py demo"),
    (["demo", "--robustness", "--variant", "unknown"], "invalid choice"),
])
def test_bonus_cli_rejects_unsupported_arguments(capsys, arguments, message):
    with pytest.raises(SystemExit) as error:
        cli_main(arguments)
    assert error.value.code == 2
    assert message in capsys.readouterr().err


def test_robustness_cli_reports_missing_manifest(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        cli_main(["robustness", "--smoke", "--policy-dir", str(tmp_path),
                  "--output-dir", str(tmp_path / "output")])
    assert error.value.code == 2
    assert "manifest.json" in capsys.readouterr().err


def test_demo_forwards_separate_model_and_rng_seeds(monkeypatch):
    import visualization.renderer as renderer

    calls = []
    monkeypatch.setattr(renderer, "run_demo", lambda **options: calls.append(options))
    assert cli_main(["demo", "--variant", "transition_dynamics", "--seed", "52",
                     "--demo-seed", "100001", "--policy-dir", str(POLICIES_DIR),
                     "--fps", "30", "--steps-per-second", "4"]) == 0
    assert calls == [dict(
        frames_per_second=30, steps_per_second=4, variant="transition_dynamics",
        training_seed=52, demo_seed=100001, policy_dir=POLICIES_DIR,
    )]


def test_bonus_demo_rejects_seed_outside_verified_manifest(capsys):
    assert cli_main(["demo", "--robustness", "--seed", "42"]) == 2
    assert "Unknown frozen training seed 42" in capsys.readouterr().err
