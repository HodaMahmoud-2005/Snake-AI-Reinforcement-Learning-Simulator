"""Checks for the independent SNAKE-26 evaluation conditions."""

from collections import Counter
from dataclasses import replace

import pytest

from configs.robustness import CONDITIONS, STARTING_STATES_CONFIG, make_environment, validate_starting_states
from configs.settings import Action, Direction, GAME_CONFIG, REWARD_CONFIG
from environment.snake_env import ActionNoiseSnakeEnv, SnakeEnv


def test_conditions_change_only_their_named_factor():
    original, starts, dynamics, rewards = [make_environment(name) for name in CONDITIONS]
    assert type(original) is type(starts) is type(rewards) is SnakeEnv
    assert type(dynamics) is ActionNoiseSnakeEnv
    assert original.config is dynamics.config is rewards.config is GAME_CONFIG
    assert original.rewards is starts.rewards is dynamics.rewards is REWARD_CONFIG
    assert replace(starts.config, start_states=GAME_CONFIG.start_states) == GAME_CONFIG
    assert rewards.rewards == replace(REWARD_CONFIG, food=5.0)
    assert original.reset() == dynamics.reset() == rewards.reset() == SnakeEnv().reset()
    assert all(env.action_space == tuple(Action) for env in (original, starts, dynamics, rewards))


def test_alternative_starts_are_distinct_and_reachable():
    env = make_environment("starting_states")
    bodies = set()
    for index, (body, heading) in enumerate(env.config.start_states):
        state, info = env.reset(start_index=index)
        assert state.body == body
        assert state.direction == heading
        assert state.food == GAME_CONFIG.food_sequence[0]
        assert info["score"] == info["steps"] == 0
        bodies.add(body)
    assert len(bodies) == len(env.config.start_states) == 4
    assert GAME_CONFIG.initial_snake not in bodies
    assert validate_starting_states() == (11, 11, 14, 14)


@pytest.mark.parametrize(
    "body,heading,error",
    [
        (((0, 0), (0, 0)), Direction.RIGHT, "duplicate cell"),
        (((0, 0), (-1, 0)), Direction.RIGHT, "outside the grid"),
        (((1, 0), (1, 1)), Direction.UP, "on an obstacle"),
        (((2, 0), (0, 0)), Direction.RIGHT, "must be adjacent"),
        (((1, 0), (0, 0)), Direction.LEFT, "heading does not match"),
    ],
)
def test_validator_rejects_invalid_start_geometry(body, heading, error):
    config = replace(STARTING_STATES_CONFIG, start_states=((body, heading),))
    with pytest.raises(ValueError, match=error):
        validate_starting_states(config)


def test_validator_checks_win_reachability_under_live_cap():
    with pytest.raises(ValueError, match="unreachable within the step cap"):
        validate_starting_states(replace(STARTING_STATES_CONFIG, max_steps=10))
    assert validate_starting_states(replace(
        STARTING_STATES_CONFIG, start_states=STARTING_STATES_CONFIG.start_states[:1], max_steps=11
    )) == (11,)


def test_seeded_start_schedule_replays_and_covers_all_alternatives():
    def schedule(seed):
        env = make_environment("starting_states", seed=seed)
        return [env.reset()[0].body for _ in range(24)]

    assert schedule(42) == schedule(42)
    assert schedule(42) != schedule(43)
    assert set(schedule(42)) == {body for body, _ in STARTING_STATES_CONFIG.start_states}


def test_noise_replays_and_delegates_executed_actions_to_base_environment():
    noisy = make_environment("transition_dynamics")
    original = make_environment()

    def trace(seed, *, explicit_start):
        actions = []
        for episode in range(80):
            start, _ = noisy.reset(seed=seed if episode == 0 else None,
                                   start_index=0 if explicit_start else None)
            assert start == original.reset()[0]
            assert noisy.transition(start, Action.STRAIGHT) == original.transition(start, Action.STRAIGHT)
            *outcome, info = noisy.step(Action.STRAIGHT)
            assert info["requested_action"] == Action.STRAIGHT
            executed = info["executed_action"]
            *expected, expected_info = original.step(executed)
            assert outcome == expected
            assert {**expected_info, "requested_action": Action.STRAIGHT,
                    "executed_action": executed} == info
            actions.append(executed)
        return actions

    actions = trace(42, explicit_start=False)
    assert actions == trace(42, explicit_start=True)
    assert actions != trace(43, explicit_start=False)
    assert set(actions) == set(Action)


@pytest.mark.parametrize("requested", list(Action))
def test_noise_maps_twenty_equiprobable_draws_to_90_5_5(monkeypatch, requested):
    env = make_environment("transition_dynamics")
    draws = iter(range(20))

    def draw(stop):
        assert stop == 20
        return next(draws)

    monkeypatch.setattr(env._action_rng, "randrange", draw)
    executed = []
    for _ in range(20):
        env.reset()
        executed.append(env.step(requested)[-1]["executed_action"])
    assert Counter(executed) == {action: 18 if action == requested else 1 for action in Action}


def test_invalid_noisy_action_does_not_advance_episode_or_rng():
    noisy = make_environment("transition_dynamics")
    expected = make_environment("transition_dynamics")
    noisy.reset()
    expected.reset()
    with pytest.raises(ValueError, match="Action must be"):
        noisy.step(True)
    assert noisy.step(Action.STRAIGHT) == expected.step(Action.STRAIGHT)


def test_reward_shift_preserves_winning_trajectory_and_collision_penalty():
    original = make_environment()
    shifted = make_environment("reward_schedule")
    original.reset()
    shifted.reset()
    changes = []
    for action in (1, 0, 1, 2, 1, 2, 1, 2, 1, 1, 1, 0, 1):
        state, reward, terminated, truncated, info = original.step(action)
        other, new_reward, new_terminated, new_truncated, new_info = shifted.step(action)
        assert (other, new_terminated, new_truncated, new_info["success"]) == (
            state, terminated, truncated, info["success"]
        )
        if reward != new_reward:
            changes.append((reward, new_reward))
    assert new_info["success"] and new_info["score"] == 3
    assert changes == [(10, 5), (10, 5), (110, 105)]
    assert info["total_reward"] == 120
    assert new_info["total_reward"] == 105

    original.reset()
    shifted.reset()
    assert original.step(Action.LEFT) == shifted.step(Action.LEFT)
    assert original.total_reward == -20
