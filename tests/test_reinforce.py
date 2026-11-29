"""Tests for the tabular Softmax policy, trajectories and REINFORCE updates."""

import math
from dataclasses import replace

import pytest

from agents.reinforce import (
    SoftmaxPolicy,
    Trajectory,
    collect_episode,
    compute_episode_gradients,
    discounted_returns,
    log_softmax_gradient,
    reinforce_update,
    softmax,
    train_reinforce,
)
from configs.settings import GAME_CONFIG, Action
from environment import SnakeEnv, SnakeState

WINNING_ACTIONS = [1, 0, 1, 2, 1, 2, 1, 2, 1, 1, 1, 0, 1]


@pytest.fixture
def env():
    return SnakeEnv(seed=42)


@pytest.fixture
def state(env):
    return env.reset(start_index=0)[0]


class ScriptedPolicy:
    """Replays fixed actions; used to force a known real trajectory."""

    def __init__(self, actions):
        self.actions = iter(actions)

    def sample_action(self, state):
        return Action(next(self.actions))


# ==================================================
# SNAKE-16: Softmax policy
# ==================================================

def test_softmax_normalization():
    for logits in ([0, 0, 0], [1, 2, 3], [-5, 0, 5], [0.1, -0.2, 0.3]):
        probs = softmax(logits)
        assert sum(probs) == pytest.approx(1.0)
        assert all(0 < p < 1 for p in probs)


def test_softmax_known_values():
    assert softmax([0, 0, 0]) == pytest.approx([1 / 3] * 3)
    assert softmax([0, 1, 2]) == pytest.approx([0.09003057, 0.24472847, 0.66524096])


def test_softmax_numerical_stability():
    # A naive exp() overflows at 1000 and underflows at -1000.
    assert softmax([1000, 1000, 1000]) == pytest.approx([1 / 3] * 3)
    assert softmax([1000, 0, -1000]) == pytest.approx([1.0, 0.0, 0.0])
    assert softmax([-1000, -1001, -1002]) == pytest.approx(softmax([0, -1, -2]))
    assert softmax([1e6, 1e6 + 1, 1e6 + 2]) == pytest.approx(softmax([0, 1, 2]))


def test_softmax_shift_invariance():
    assert softmax([1, 2, 3]) == pytest.approx(softmax([101, 102, 103]))


@pytest.mark.parametrize("bad", [[], [float("nan"), 0, 0], [float("inf"), 0, 0]])
def test_softmax_rejects_invalid(bad):
    with pytest.raises(ValueError):
        softmax(bad)


def test_unseen_states_initialize_consistently(state):
    policy = SoftmaxPolicy(seed=1)
    other = SoftmaxPolicy(seed=2)
    assert policy.peek_logits(state) == (0.0, 0.0, 0.0) == other.peek_logits(state)
    assert policy.probabilities(state) == pytest.approx([1 / 3] * 3)
    assert policy.logits == {}  # reading must not create entries
    assert policy.logits_for(state) == [0.0, 0.0, 0.0]
    assert state in policy.logits and len(policy.logits[state]) == 3


def test_custom_initial_logit(state):
    policy = SoftmaxPolicy(initial_logit=2.5)
    assert policy.peek_logits(state) == (2.5, 2.5, 2.5)
    assert policy.probabilities(state) == pytest.approx([1 / 3] * 3)


def test_state_keys_are_full_states():
    a = SnakeState(body=((2, 2), (1, 2)), food=(3, 0))
    b = SnakeState(body=((2, 2), (1, 2)), food=(4, 2))  # same body, other food
    policy = SoftmaxPolicy()
    policy.logits_for(a)[0] = 3.0
    assert policy.peek_logits(b) == (0.0, 0.0, 0.0)
    assert policy.peek_logits(a)[0] == 3.0


def test_rejects_non_state():
    with pytest.raises(TypeError):
        SoftmaxPolicy().probabilities("not a state")


def test_sampling_reproducible_with_seed(state):
    first = SoftmaxPolicy(seed=7)
    second = SoftmaxPolicy(seed=7)
    draws_a = [first.sample_action(state) for _ in range(50)]
    draws_b = [second.sample_action(state) for _ in range(50)]
    assert draws_a == draws_b
    first.reseed(7)
    assert [first.sample_action(state) for _ in range(50)] == draws_a
    assert all(isinstance(a, Action) for a in draws_a)


def test_sampling_follows_probabilities(state):
    policy = SoftmaxPolicy(seed=0)
    policy.logits_for(state)[:] = [0.0, 2.0, 0.0]
    counts = {a: 0 for a in Action}
    for _ in range(4000):
        counts[policy.sample_action(state)] += 1
    expected = policy.probabilities(state)
    for action, p in zip(Action, expected):
        assert counts[action] / 4000 == pytest.approx(p, abs=0.03)


def test_greedy_action_and_tie_breaking(state):
    policy = SoftmaxPolicy()
    assert policy.greedy_action(state) is Action.LEFT  # exact tie -> first
    policy.logits_for(state)[:] = [0.0, 1.0, 1.0]
    assert policy.greedy_action(state) is Action.STRAIGHT
    policy.logits_for(state)[:] = [0.0, 1.0, 3.0]
    assert policy.greedy_action(state) is Action.RIGHT


def test_greedy_is_pure(state):
    policy = SoftmaxPolicy(seed=3)
    rng_before = policy._rng.getstate()
    policy.greedy_action(state)
    assert policy._rng.getstate() == rng_before
    assert policy.logits == {}


# ==================================================
# SNAKE-12: trajectories and discounted returns
# ==================================================

def test_discounted_returns_hand_calculated():
    # G2 = 3; G1 = 2 + 0.5*3 = 3.5; G0 = 1 + 0.5*3.5 = 2.75
    assert discounted_returns([1, 2, 3], gamma=0.5) == pytest.approx([2.75, 3.5, 3.0])


def test_discounted_returns_default_gamma():
    # Move, move, final apple under gamma = 0.95.
    expected = [-1 + 0.95 * (-1 + 0.95 * 110), -1 + 0.95 * 110, 110]
    assert discounted_returns([-1, -1, 110]) == pytest.approx(expected)


def test_discounted_returns_edge_cases():
    assert discounted_returns([]) == []
    assert discounted_returns([5, 5, 5], gamma=0) == [5, 5, 5]
    assert discounted_returns([1, 1, 1], gamma=1) == [3, 2, 1]
    for bad in (-0.1, 1.5, True, "0.9"):
        with pytest.raises(ValueError):
            discounted_returns([1], gamma=bad)


def test_collect_winning_episode_on_real_env(env):
    traj = collect_episode(env, ScriptedPolicy(WINNING_ACTIONS), start_index=0)
    assert len(traj) == 13
    assert traj.terminated and not traj.truncated and traj.success
    assert traj.termination_reason == "win"
    assert traj.total_reward == 120
    assert traj.rewards == (-1, -1, -1, 10, -1, -1, 10, -1, -1, -1, -1, -1, 110)
    assert traj.actions == tuple(Action(a) for a in WINNING_ACTIONS)
    assert traj.states[0] == env.reset(start_index=0)[0]
    # Each recorded state is the one the action was chosen in.
    for t in range(len(traj) - 1):
        assert env.transition(traj.states[t], traj.actions[t])[0] == traj.states[t + 1]


def test_collect_collision_episode(env):
    traj = collect_episode(env, ScriptedPolicy([0]), start_index=0)
    assert len(traj) == 1 and traj.terminated and not traj.success
    assert traj.rewards == (-20.0,)
    assert traj.termination_reason == "obstacle_collision"


def test_collect_stops_on_truncation():
    env = SnakeEnv(config=replace(GAME_CONFIG, max_steps=1))
    traj = collect_episode(env, ScriptedPolicy([1]), start_index=0)
    assert len(traj) == 1
    assert traj.truncated and not traj.terminated and not traj.success
    assert traj.termination_reason == "step_limit"
    assert traj.rewards == (-1.0,)  # no truncation penalty


def test_collection_keeps_policy_fixed(env):
    policy = SoftmaxPolicy(seed=5)
    state = env.reset(start_index=0)[0]
    policy.logits_for(state)[:] = [0.1, 0.2, 0.3]
    snapshot = {s: list(v) for s, v in policy.logits.items()}
    collect_episode(env, policy, start_index=0)
    assert policy.logits == snapshot


def test_collection_reproducible_with_seed():
    def run():
        return collect_episode(SnakeEnv(seed=1), SoftmaxPolicy(seed=11), start_index=0)

    assert run() == run()


def test_random_policy_episode_is_bounded(env):
    traj = collect_episode(env, SoftmaxPolicy(seed=0), start_index=0)
    assert 1 <= len(traj) <= GAME_CONFIG.max_steps
    assert traj.terminated or traj.truncated


# ==================================================
# SNAKE-17: gradients and the REINFORCE update
# ==================================================

def test_log_softmax_gradient_values():
    assert log_softmax_gradient([1 / 3] * 3, 1) == pytest.approx([-1 / 3, 2 / 3, -1 / 3])
    # Gradient components of log-softmax always sum to zero.
    assert sum(log_softmax_gradient(softmax([0.3, -1, 2]), 2)) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        log_softmax_gradient([0.5, 0.5], 2)


def test_log_softmax_gradient_matches_finite_difference():
    logits, action, eps = [0.4, -0.3, 1.1], 1, 1e-6
    analytic = log_softmax_gradient(softmax(logits), action)
    for i in range(3):
        up = list(logits); up[i] += eps
        down = list(logits); down[i] -= eps
        numeric = (
            math.log(softmax(up)[action])
            - math.log(softmax(down)[action])
        ) / (2 * eps)
        assert analytic[i] == pytest.approx(numeric, abs=1e-6)


def _single_step(state, action, reward):
    return Trajectory(
        states=(state,), actions=(action,), rewards=(reward,),
        terminated=True, truncated=False, success=False, termination_reason="x",
    )


def test_gradient_direction_positive_return(state):
    policy = SoftmaxPolicy()
    before = policy.probabilities(state)[Action.STRAIGHT]
    reinforce_update(policy, _single_step(state, Action.STRAIGHT, 10.0), alpha=0.1)
    assert policy.probabilities(state)[Action.STRAIGHT] > before


def test_gradient_direction_negative_return(state):
    policy = SoftmaxPolicy()
    before = policy.probabilities(state)[Action.LEFT]
    reinforce_update(policy, _single_step(state, Action.LEFT, -20.0), alpha=0.1)
    assert policy.probabilities(state)[Action.LEFT] < before


def test_update_hand_calculated(state):
    # Uniform policy, G = 3, alpha = 0.1: delta = 0.1 * 3 * [-1/3, 2/3, -1/3].
    policy = SoftmaxPolicy()
    reinforce_update(policy, _single_step(state, Action.STRAIGHT, 3.0), alpha=0.1)
    assert policy.logits[state] == pytest.approx([-0.1, 0.2, -0.1])


def test_zero_return_leaves_policy_unchanged(state):
    policy = SoftmaxPolicy()
    reinforce_update(policy, _single_step(state, Action.RIGHT, 0.0))
    assert policy.logits[state] == pytest.approx([0.0, 0.0, 0.0])


def test_discount_weight_applied_per_timestep(state):
    policy = SoftmaxPolicy()
    traj = Trajectory(
        states=(state, state), actions=(Action.STRAIGHT, Action.STRAIGHT),
        rewards=(0.0, 4.0), terminated=True, truncated=False,
        success=False, termination_reason="x",
    )
    returns = discounted_returns(traj.rewards, 0.5)  # [2.0, 4.0]
    grads = compute_episode_gradients(policy, traj, returns, gamma=0.5)
    base = [-1 / 3, 2 / 3, -1 / 3]
    # t=0 weight 2.0; t=1 weight 0.5 * 4.0 = 2.0; both on the same state.
    assert grads[state] == pytest.approx([4.0 * b for b in base])


def test_gradients_accumulate_before_update(state):
    # Two visits to one state must both use the ORIGINAL probabilities.
    policy = SoftmaxPolicy()
    traj = Trajectory(
        states=(state, state), actions=(Action.STRAIGHT, Action.STRAIGHT),
        rewards=(1.0, 1.0), terminated=True, truncated=False,
        success=False, termination_reason="x",
    )
    reinforce_update(policy, traj, alpha=1.0, gamma=1.0)
    # returns = [2, 1]; weights = [2, 1]; total weight 3 on the uniform gradient.
    assert policy.logits[state] == pytest.approx([-1.0, 2.0, -1.0])


def test_alignment_validation(state):
    policy = SoftmaxPolicy()
    traj = _single_step(state, Action.LEFT, 1.0)
    with pytest.raises(ValueError, match="equal length"):
        compute_episode_gradients(policy, traj, [1.0, 2.0])
    with pytest.raises(ValueError, match="finite"):
        compute_episode_gradients(policy, traj, [float("nan")])
    with pytest.raises(ValueError, match="alpha"):
        reinforce_update(policy, traj, alpha=0)


def test_update_logs_real_rewards_and_success(env):
    traj = collect_episode(env, ScriptedPolicy(WINNING_ACTIONS), start_index=0)
    log = reinforce_update(SoftmaxPolicy(), traj)
    assert log.episode_reward == 120 == traj.total_reward  # no hidden reward change
    assert log.success and log.terminated and not log.truncated
    assert log.steps == 13
    assert log.states_updated == 13 and log.gradient_norm > 0


def test_truncated_trajectory_uses_finite_sampled_return():
    env = SnakeEnv(config=replace(GAME_CONFIG, max_steps=2))
    traj = collect_episode(env, ScriptedPolicy([1, 1]), start_index=0)
    assert traj.truncated
    assert discounted_returns(traj.rewards, 0.95) == pytest.approx([-1 - 0.95, -1.0])
    log = reinforce_update(SoftmaxPolicy(), traj)
    assert log.truncated and log.episode_reward == -2


def test_learning_increases_winning_action_probability(env):
    policy = SoftmaxPolicy()
    traj = collect_episode(env, ScriptedPolicy(WINNING_ACTIONS), start_index=0)
    first = traj.states[0]
    before = policy.probabilities(first)[traj.actions[0]]
    for _ in range(20):
        reinforce_update(policy, traj, alpha=0.01)
    assert policy.probabilities(first)[traj.actions[0]] > before
    assert policy.greedy_action(first) is Action.STRAIGHT


def test_training_reproducible_with_seeds():
    def run():
        env = SnakeEnv(seed=1)
        policy = SoftmaxPolicy(seed=9)
        logs = train_reinforce(env, policy, episodes=25, start_index=0)
        return logs, policy.logits

    logs_a, logits_a = run()
    logs_b, logits_b = run()
    assert logs_a == logs_b
    assert logits_a == logits_b
    assert len(logs_a) == 25


def test_train_validates_episodes(env):
    with pytest.raises(ValueError):
        train_reinforce(env, SoftmaxPolicy(), episodes=-1)
    assert train_reinforce(env, SoftmaxPolicy(), episodes=0) == []
