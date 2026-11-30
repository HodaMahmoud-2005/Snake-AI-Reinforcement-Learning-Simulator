import csv
import json

import pytest

from training.experiments import main
from training.model_io import load_model
from evaluation.evaluate import make_stochastic_selector
from environment.snake_env import SnakeEnv


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_smoke_round_trip_and_plots_without_retraining(tmp_path):
    root = tmp_path / "smoke"
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "algorithms": {"q_learning": {"q_learning_alpha": 0.2}, "reinforce": {"reinforce_alpha": 0.005}},
        "max_iterations": 18,
    }))
    args = ["--mode", "smoke", "--algorithms", "value_iteration", "q_learning", "reinforce",
            "--episodes", "3", "--evaluation-episodes", "2", "--seeds", "11", "12",
            "--output-dir", str(root), "--progress-every", "2", "--moving-average", "2",
            "--save-models", "--generate-plots", "--config", str(config)]
    assert main(args) == root
    assert (root / "figures" / "training_learning_curves.png").is_file()
    evaluation = read_rows(root / "evaluation_runs.csv")
    assert len(evaluation) == 8
    plans = [row for row in evaluation if row["method"] == "value_iteration"]
    assert all(float(row["mean_discounted_return"]) == pytest.approx(67.763947193) for row in plans)
    qrun = root / "runs" / "q_learning" / "seed_11"
    episodes = qrun / "metrics" / "q_learning_episodes.csv"
    rows = read_rows(episodes)
    assert len(rows) == 3
    assert float(rows[1]["epsilon"]) < float(rows[0]["epsilon"])
    assert int(rows[-1]["cumulative_interactions"]) == sum(int(row["steps"]) for row in rows)
    assert load_model(qrun / "models" / "q_learning.json").alpha == 0.2
    rrun = root / "runs" / "reinforce" / "seed_11"
    policy, _, params = load_model(rrun / "models" / "reinforce.json", return_metadata=True)
    assert params["alpha"] == 0.005
    before = {state: list(logits) for state, logits in policy.logits.items()}
    state, _ = SnakeEnv().reset()
    sample = make_stochastic_selector(policy, 11)
    sample(state)
    assert policy.logits == before
    original = episodes.stat().st_mtime_ns
    assert main(["--mode", "plots", "--output-dir", str(root), "--moving-average", "1"]) == root
    assert episodes.stat().st_mtime_ns == original
    with pytest.raises(SystemExit):
        main(args)


def test_tune_and_paired_benchmark_cli(tmp_path):
    baseline, tuning, benchmark = [tmp_path / folder for folder in ("baseline", "tuning", "benchmark")]
    args = ["--algorithms", "reinforce", "--episodes", "2", "--evaluation-episodes", "2",
            "--progress-every", "0", "--moving-average", "2"]
    main(["--mode", "baseline", *args, "--seeds", "42", "--output-dir", str(baseline)])
    main(["--mode", "tune", *args, "--seeds", "45", "--output-dir", str(tuning)])
    config = tuning / "selected_config.json"
    assert len(read_rows(tuning / "evaluation_summary.csv")) == 4
    benchmark_args = ["--mode", "benchmark", *args, "--config", str(config),
                      "--baseline-dir", str(baseline), "--output-dir", str(benchmark)]
    with pytest.raises(SystemExit):
        main([*benchmark_args, "--seeds", "45"])
    assert not benchmark.exists()
    main([*benchmark_args, "--seeds", "48", "--save-models"])
    assert (benchmark / "historical_baseline_summary.csv").is_file()
    assert len(read_rows(benchmark / "comparison_summary.csv")) == 2
    for variant in ("baseline", "tuned"):
        run = benchmark / variant / "runs" / "reinforce" / "seed_48"
        assert (run / "models" / "reinforce.json").is_file()

def test_capped_plan_cannot_produce_a_model(tmp_path):
    config = tmp_path / "cap.json"
    config.write_text('{"max_iterations": 1}', encoding="utf-8")
    root = tmp_path / "capped"
    with pytest.raises(SystemExit):
        main(["--mode", "smoke", "--algorithms", "value_iteration",
              "--config", str(config), "--output-dir", str(root)])
    run = root / "runs" / "value_iteration" / "seed_42"
    rows = read_rows(run / "metrics" / "value_iteration_residuals.csv")
    assert len(rows) == 1
    assert rows[0]["elapsed_seconds"] == ""
    assert not (run / "models").exists()
