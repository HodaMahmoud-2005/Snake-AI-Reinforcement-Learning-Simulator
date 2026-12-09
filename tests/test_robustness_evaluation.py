"""Integration checks for the SNAKE-28 frozen-policy evaluation."""

import csv
import gzip
import json
from collections import Counter
from copy import deepcopy

import pytest

from agents import q_learning, reinforce, value_iteration
from configs.robustness import CONDITIONS, FROZEN_TRAINING_SEEDS
from evaluation import evaluate, robustness
from training import freeze_policies, train


def read_episodes(root):
    with (root / robustness.EPISODES_FILE).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def read_failures(root):
    with gzip.open(root / robustness.TRACES_FILE, "rt", encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def test_smoke_cli_is_deterministic_and_evaluation_only(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("The robustness evaluator called training, an update, or planning.")

    for module, attribute in (
        (train, "run_training"), (train, "plan_value_iteration"),
        (evaluate, "run_training"), (evaluate, "train_and_load"),
        (freeze_policies, "run_training"), (value_iteration, "plan_value_iteration"),
        (reinforce, "reinforce_update"), (q_learning.QLearningAgent, "update"),
    ):
        monkeypatch.setattr(module, attribute, forbidden)

    before = freeze_policies.verify_manifest()
    first, second = tmp_path / "first", tmp_path / "second"
    for root in (first, second):
        robustness.main(["--smoke", "--output-dir", str(root)])
    assert freeze_policies.verify_manifest() == before
    assert {path.name for path in first.iterdir()} == {
        robustness.EPISODES_FILE, robustness.TRACES_FILE, robustness.CONFIG_FILE,
    }
    for path in first.iterdir():
        assert path.read_bytes() == (second / path.name).read_bytes()

    rows = read_episodes(first)
    assert tuple(rows[0]) == robustness.EPISODE_FIELDS
    assert len(rows) == 240
    counts = Counter((row["algorithm"], int(row["training_seed"]), row["condition"]) for row in rows)
    assert counts == {(method, seed, condition): 4
                      for method in evaluate.METHODS for seed in FROZEN_TRAINING_SEEDS
                      for condition in CONDITIONS}
    for row in rows:
        index = int(row["episode_id"]) - 1
        assert int(row["evaluation_seed"]) == 100_000 + index
        assert int(row["start_state_id"]) == (index if row["condition"] == "starting_states" else 0)
        assert row["policy_mode"] == "greedy"
        assert all(value != "" for value in row.values())
    assert any(row["condition"] == "transition_dynamics" and int(row["action_noise_count"]) for row in rows)
    assert any(row["algorithm"] == "value_iteration" and int(row["fallback_count"]) for row in rows)
    assert any(row["algorithm"] != "value_iteration" and int(row["unseen_state_count"])
               and row["fallback_count"] == "0" for row in rows)

    failures = read_failures(first)
    counts = Counter(robustness._episode_key(failure["episode"]) for failure in failures)
    assert counts == Counter((row["algorithm"], int(row["training_seed"]), row["condition"],
                              int(row["episode_id"])) for row in rows if row["success"] == "False")
    examples = [next(failure for failure in failures if failure["episode"]["condition"] == condition)
                for condition in ("starting_states", "transition_dynamics")]
    for example in examples:
        assert not robustness.replay_failure(example)["success"]
    changed = deepcopy(examples[0])
    changed["trace"][0]["reward"] += 1
    with pytest.raises(ValueError, match="did not replay"):
        robustness.replay_failure(changed)


def test_policy_mutation_aborts_before_writing_output(tmp_path, monkeypatch):
    original = robustness._evaluate_episode

    def mutate(env, model, entry, condition, episode_id):
        row, trace = original(env, model, entry, condition, episode_id)
        model.clear()
        return row, trace

    monkeypatch.setattr(robustness, "_evaluate_episode", mutate)
    output = tmp_path / "aborted"
    with pytest.raises(RuntimeError, match="Frozen policy changed"):
        robustness.run_evaluation(output_dir=output, episodes=1)
    assert not output.exists()


def test_record_validator_rejects_duplicates_missing_rows_and_missing_metrics():
    rows = []
    for method in evaluate.METHODS:
        for seed in FROZEN_TRAINING_SEEDS:
            for condition in CONDITIONS:
                rows.append(dict(
                    algorithm=method, policy_mode="greedy", training_seed=seed, condition=condition,
                    episode_id=1, start_state_id=0, evaluation_seed=100_000, total_reward=120,
                    success=True, apples=3, steps=13, termination_reason="win",
                    unseen_state_count=0, fallback_count=0, action_noise_count=0,
                ))
    schedules = dict.fromkeys(CONDITIONS, 1)
    robustness._validate_records(rows, 1, schedules, set())
    with pytest.raises(ValueError, match="duplicate"):
        robustness._validate_records(rows + rows[:1], 1, schedules, set())
    with pytest.raises(ValueError, match="Incomplete"):
        robustness._validate_records(rows[1:], 1, schedules, set())
    rows[0]["total_reward"] = None
    with pytest.raises(ValueError, match="missing required metrics"):
        robustness._validate_records(rows, 1, schedules, set())
