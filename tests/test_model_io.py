import json

import pytest

from agents.q_learning import QLearningAgent
from agents.reinforce import SoftmaxPolicy
from configs.settings import Action, GameConfig
from environment.game import SnakeState
from training.model_io import (
    SCHEMA_VERSION,
    load_model,
    load_q_learning_agent,
    load_reinforce_policy,
    load_value_iteration_policy,
    save_q_learning_agent,
    save_reinforce_policy,
    save_value_iteration_policy,
)


def sample_state():
    return SnakeState(body=((1, 2), (0, 2)), food=(3, 0))


def test_q_learning_round_trip_preserves_full_state_and_parameters(tmp_path):
    agent = QLearningAgent(
        alpha=0.2, gamma=0.8, epsilon=0.4,
        epsilon_min=0.1, epsilon_decay=0.9, seed=17,
    )
    state = sample_state()
    agent.q_table[state] = [1.0, 4.0, 2.0]
    path = tmp_path / "models" / "q.json"

    save_q_learning_agent(agent, path, metadata={"run": "test"})
    loaded = load_q_learning_agent(path)

    assert loaded.q_table == agent.q_table
    assert loaded.seed == 17
    assert (loaded.alpha, loaded.gamma, loaded.epsilon) == (0.2, 0.8, 0.4)
    assert loaded.greedy_action(state) == agent.greedy_action(state)


def test_reinforce_round_trip_preserves_logits_and_action(tmp_path):
    policy = SoftmaxPolicy(seed=23, initial_logit=0.25)
    state = sample_state()
    policy.logits[state] = [-1.0, 3.0, 0.5]
    path = tmp_path / "reinforce.json"

    save_reinforce_policy(policy, path, alpha=0.03, gamma=0.9)
    loaded = load_reinforce_policy(path)

    assert loaded.logits == policy.logits
    assert loaded.seed == policy.seed
    assert loaded.initial_logit == policy.initial_logit
    assert loaded.greedy_action(state) == policy.greedy_action(state)


def test_value_iteration_round_trip_preserves_policy_actions(tmp_path):
    state = sample_state()
    policy = {state: Action.RIGHT}
    path = tmp_path / "value.json"

    save_value_iteration_policy(
        policy, path, gamma=0.9, tolerance=1e-6,
        metadata={"source": "test"},
    )
    loaded = load_value_iteration_policy(path)

    assert loaded == policy
    assert loaded[state] == Action.RIGHT


def test_generic_loader_detects_algorithm(tmp_path):
    agent = QLearningAgent(seed=5)
    path = tmp_path / "generic.json"
    save_q_learning_agent(agent, path)

    loaded = load_model(path)
    assert isinstance(loaded, QLearningAgent)


def test_loader_rejects_incompatible_game_configuration(tmp_path):
    agent = QLearningAgent()
    path = tmp_path / "q.json"
    save_q_learning_agent(agent, path)

    incompatible = GameConfig(grid_width=6)
    with pytest.raises(ValueError, match="incompatible"):
        load_q_learning_agent(path, game_config=incompatible)


def test_loader_rejects_unknown_schema_version(tmp_path):
    agent = QLearningAgent()
    path = tmp_path / "q.json"
    save_q_learning_agent(agent, path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["schema_version"] = SCHEMA_VERSION + 1
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="schema version"):
        load_q_learning_agent(path)


def test_loader_rejects_wrong_algorithm(tmp_path):
    agent = QLearningAgent()
    path = tmp_path / "q.json"
    save_q_learning_agent(agent, path)

    with pytest.raises(ValueError, match="Expected reinforce"):
        load_reinforce_policy(path)


def test_saving_rejects_non_finite_q_values(tmp_path):
    agent = QLearningAgent()
    agent.q_table[sample_state()] = [0.0, float("nan"), 1.0]

    with pytest.raises(ValueError, match="finite"):
        save_q_learning_agent(agent, tmp_path / "invalid.json")



def test_metadata_round_trip_for_all_algorithms(tmp_path):
    metadata = {"experiment": "metadata-round-trip", "seed_note": 42}

    q_path = tmp_path / "q_metadata.json"
    q_agent = QLearningAgent(seed=11)
    save_q_learning_agent(q_agent, q_path, metadata=metadata)
    loaded_q, q_metadata, q_parameters = load_q_learning_agent(
        q_path, return_metadata=True
    )
    assert isinstance(loaded_q, QLearningAgent)
    assert q_metadata == metadata
    assert q_parameters["alpha"] == q_agent.alpha

    reinforce_path = tmp_path / "reinforce_metadata.json"
    reinforce_policy = SoftmaxPolicy(seed=12)
    save_reinforce_policy(
        reinforce_policy, reinforce_path, metadata=metadata
    )
    loaded_reinforce, reinforce_metadata, reinforce_parameters = (
        load_reinforce_policy(reinforce_path, return_metadata=True)
    )
    assert isinstance(loaded_reinforce, SoftmaxPolicy)
    assert reinforce_metadata == metadata
    assert reinforce_parameters["gamma"] >= 0

    value_path = tmp_path / "value_metadata.json"
    value_policy = {sample_state(): Action.LEFT}
    save_value_iteration_policy(
        value_policy, value_path, metadata=metadata
    )
    loaded_value, value_metadata, value_parameters = (
        load_value_iteration_policy(value_path, return_metadata=True)
    )
    assert loaded_value == value_policy
    assert value_metadata == metadata
    assert value_parameters["tolerance"] > 0

@pytest.mark.parametrize("coordinate", [-1, 5, 1.25, True])
def test_rejects_invalid_state_coordinates(tmp_path, coordinate):
    agent = QLearningAgent()
    agent.values_for(sample_state())
    path = save_q_learning_agent(agent, tmp_path / "bad_coordinate.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["entries"][0]["state"]["body"][0][0] = coordinate
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="SnakeState"):
        load_q_learning_agent(path)
