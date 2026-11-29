"""Tests for the tabular Q-Learning agent."""

import copy
from dataclasses import replace

import pytest

from agents.q_learning import QLearningAgent, train_q_learning
from configs.settings import Action, GAME_CONFIG
from environment.snake_env import SnakeEnv


@pytest.fixture
def state():
    env = SnakeEnv(seed=42)
    current_state, _ = env.reset()
    return current_state


def make_agent(**overrides):
    parameters = {
        "alpha": 0.5,
        "gamma": 0.9,
        "epsilon": 0.0,
        "epsilon_min": 0.0,
        "epsilon_decay": 1.0,
        "seed": 42,
    }
    parameters.update(overrides)
    return QLearningAgent(**parameters)


def test_unseen_state_has_zero_values_without_table_mutation(state):
    agent = make_agent()

    assert agent.peek_values(state) == (0.0, 0.0, 0.0)
    assert state not in agent.q_table

    assert agent.greedy_action(state) == Action.LEFT
    assert state not in agent.q_table


def test_ordinary_td_update_bootstraps_from_next_state(state):
    agent = make_agent()
    values = agent.values_for(state)

    values[int(Action.STRAIGHT)] = 1.0
    values[int(Action.LEFT)] = 4.0

    updated_value = agent.update(
        state,
        Action.STRAIGHT,
        reward=2.0,
        next_state=state,
    )

    # target = 2 + (0.9 * 4) = 5.6
    # updated = 1 + (0.5 * (5.6 - 1)) = 3.3
    assert updated_value == pytest.approx(3.3)


def test_terminal_update_does_not_bootstrap(state):
    agent = make_agent()
    values = agent.values_for(state)

    values[int(Action.STRAIGHT)] = 1.0
    values[int(Action.LEFT)] = 100.0

    updated_value = agent.update(
        state,
        Action.STRAIGHT,
        reward=2.0,
        next_state=state,
        terminated=True,
    )

    # Terminal target = reward = 2
    assert updated_value == pytest.approx(1.5)


def test_truncated_transition_still_bootstraps(state):
    agent = make_agent()
    values = agent.values_for(state)

    values[int(Action.STRAIGHT)] = 1.0
    values[int(Action.LEFT)] = 4.0

    updated_value = agent.update(
        state,
        Action.STRAIGHT,
        reward=2.0,
        next_state=state,
        terminated=False,
        truncated=True,
    )

    assert updated_value == pytest.approx(3.3)


def test_epsilon_zero_always_selects_greedy_action(state):
    agent = make_agent(epsilon=0.0)
    values = agent.values_for(state)

    values[int(Action.LEFT)] = 1.0
    values[int(Action.STRAIGHT)] = 5.0
    values[int(Action.RIGHT)] = 2.0

    selected = [
        agent.select_action(state, explore=True)
        for _ in range(20)
    ]

    assert all(action == Action.STRAIGHT for action in selected)


def test_epsilon_one_uses_all_actions_over_repeated_selections(state):
    agent = make_agent(epsilon=1.0, seed=42)

    selected = {
        agent.select_action(state, explore=True)
        for _ in range(120)
    }

    assert selected == set(Action)


def test_epsilon_decay_respects_minimum_floor():
    agent = make_agent(
        epsilon=0.1,
        epsilon_min=0.05,
        epsilon_decay=0.5,
    )

    assert agent.decay_epsilon() == pytest.approx(0.05)
    assert agent.decay_epsilon() == pytest.approx(0.05)


def test_same_seed_produces_same_exploration_sequence(state):
    first_agent = make_agent(epsilon=1.0, seed=123)
    second_agent = make_agent(epsilon=1.0, seed=123)

    first_sequence = [
        first_agent.select_action(state)
        for _ in range(30)
    ]
    second_sequence = [
        second_agent.select_action(state)
        for _ in range(30)
    ]

    assert first_sequence == second_sequence


def test_greedy_evaluation_does_not_change_trained_agent(state):
    agent = make_agent(epsilon=0.7)
    agent.values_for(state)[int(Action.STRAIGHT)] = 3.0

    q_table_before = copy.deepcopy(agent.q_table)
    epsilon_before = agent.epsilon
    rng_state_before = agent._rng.getstate()

    action = agent.select_action(state, explore=False)

    assert action == Action.STRAIGHT
    assert agent.q_table == q_table_before
    assert agent.epsilon == epsilon_before
    assert agent._rng.getstate() == rng_state_before


def test_training_passes_truncation_flag_to_update(monkeypatch):
    config = replace(GAME_CONFIG, max_steps=1)
    env = SnakeEnv(config=config, seed=42)

    agent = make_agent(epsilon=0.0)
    initial_state, _ = env.reset()

    # Force the valid STRAIGHT action for the first transition.
    agent.values_for(initial_state)[int(Action.STRAIGHT)] = 1.0

    captured_flags = []
    original_update = agent.update

    def recording_update(
        current_state,
        action,
        reward,
        next_state,
        *,
        terminated=False,
        truncated=False,
    ):
        captured_flags.append((terminated, truncated))
        return original_update(
            current_state,
            action,
            reward,
            next_state,
            terminated=terminated,
            truncated=truncated,
        )

    monkeypatch.setattr(agent, "update", recording_update)

    logs = train_q_learning(env, agent, episodes=1)

    assert len(logs) == 1
    assert logs[0].truncated is True
    assert logs[0].terminated is False
    assert captured_flags == [(False, True)]
