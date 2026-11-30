"""REINFORCE policy-gradient agent (tabular Softmax policy).

SNAKE-16: tabular Softmax policy.
SNAKE-12: episode trajectory collection and discounted returns.
SNAKE-17: REINFORCE policy-gradient updates.
"""

import random
from dataclasses import dataclass
from math import exp, isfinite, log

from configs.settings import RL_CONFIG, Action
from environment.game import SnakeState
from environment.snake_env import SnakeEnv

N_ACTIONS = len(Action)
ACTIONS = tuple(Action)


# ==================================================
# SNAKE-16: tabular Softmax policy
# ==================================================

def softmax(logits):
    """Numerically stable Softmax: subtract the maximum logit first."""
    values = list(logits)
    if not values:
        raise ValueError("logits must not be empty.")
    if not all(isfinite(v) for v in values):
        raise ValueError("logits must be finite.")
    shift = max(values)
    exps = [exp(v - shift) for v in values]  # largest term is exp(0) == 1
    total = sum(exps)
    return [e / total for e in exps]


class SoftmaxPolicy:
    """Stochastic policy with three logits per full SnakeState.

    Unseen states behave as if every action had ``initial_logit`` (uniform by
    default). Reading probabilities never mutates the table; entries are
    created only when parameters are updated.
    """

    def __init__(self, seed: int | None = RL_CONFIG.random_seed, initial_logit: float = 0.0):
        if not isfinite(initial_logit):
            raise ValueError("initial_logit must be finite.")
        self.seed = seed
        self.initial_logit = float(initial_logit)
        self._rng = random.Random(seed)
        self.logits: dict[SnakeState, list[float]] = {}

    def reseed(self, seed: int | None) -> None:
        """Restart the sampling generator."""
        self.seed = seed
        self._rng = random.Random(seed)

    @staticmethod
    def _check_state(state) -> None:
        if not isinstance(state, SnakeState):
            raise TypeError("state must be a SnakeState.")

    def peek_logits(self, state: SnakeState) -> tuple[float, ...]:
        """Logits for a state without creating a table entry."""
        self._check_state(state)
        stored = self.logits.get(state)
        if stored is None:
            return (self.initial_logit,) * N_ACTIONS
        return tuple(stored)

    def logits_for(self, state: SnakeState) -> list[float]:
        """Mutable logits for a state, initialized consistently if unseen."""
        self._check_state(state)
        return self.logits.setdefault(state, [self.initial_logit] * N_ACTIONS)

    def probabilities(self, state: SnakeState) -> list[float]:
        """Valid probability distribution over LEFT, STRAIGHT, RIGHT."""
        return softmax(self.peek_logits(state))

    def sample_action(self, state: SnakeState) -> Action:
        """Sample from the policy using the seeded generator."""
        probs = self.probabilities(state)
        draw = self._rng.random()
        cumulative = 0.0
        for action, p in zip(ACTIONS, probs):
            cumulative += p
            if draw < cumulative:
                return action
        return ACTIONS[-1]  # guards against rounding at the upper edge

    def greedy_action(self, state: SnakeState) -> Action:
        """Highest-logit action; exact ties go to the first of LEFT, STRAIGHT, RIGHT.

        Does not touch the random generator or the logit table.
        """
        logits = self.peek_logits(state)
        return ACTIONS[max(range(N_ACTIONS), key=logits.__getitem__)]


# ==================================================
# SNAKE-12: trajectory collection and discounted returns
# ==================================================

@dataclass(frozen=True, slots=True)
class Trajectory:
    """One episode. states[t] is the state in which actions[t] was chosen."""

    states: tuple[SnakeState, ...]
    actions: tuple[Action, ...]
    rewards: tuple[float, ...]
    terminated: bool
    truncated: bool
    success: bool
    termination_reason: str | None

    def __len__(self) -> int:
        return len(self.rewards)

    @property
    def total_reward(self) -> float:
        return float(sum(self.rewards))


def discounted_returns(rewards, gamma: float = RL_CONFIG.gamma) -> list[float]:
    """Reward-to-go computed backwards: G_t = r_t + gamma * G_(t+1)."""
    if type(gamma) not in (int, float) or not 0 <= gamma <= 1:
        raise ValueError("gamma must satisfy 0 <= gamma <= 1.")
    returns = [0.0] * len(rewards)
    running = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        running = rewards[t] + gamma * running
        returns[t] = running
    return returns


def collect_episode(
    env: SnakeEnv,
    policy,
    *,
    start_index: int | None = None,
    seed: int | None = None,
) -> Trajectory:
    """Run one live episode, sampling from a fixed policy.

    The policy is only read (``sample_action``); parameters never change
    during collection. Stops on termination or external truncation and
    applies no reward changes.
    """
    state, _ = env.reset(seed=seed, start_index=start_index)
    states, actions, rewards = [], [], []
    info = {}
    while not env.done:
        action = policy.sample_action(state)
        next_state, reward, _, _, info = env.step(action)
        states.append(state)
        actions.append(Action(action))
        rewards.append(float(reward))
        state = next_state
    return Trajectory(
        states=tuple(states),
        actions=tuple(actions),
        rewards=tuple(rewards),
        terminated=env.terminated,
        truncated=env.truncated,
        success=bool(info["success"]),
        termination_reason=info["termination_reason"],
    )


# ==================================================
# SNAKE-17: REINFORCE policy-gradient update
# ==================================================

def log_softmax_gradient(probs, action: int) -> list[float]:
    """d log pi(a|s) / d logits = onehot(a) - probs (tabular Softmax)."""
    if not 0 <= int(action) < len(probs):
        raise ValueError("action index out of range.")
    return [(1.0 if i == int(action) else 0.0) - p for i, p in enumerate(probs)]


@dataclass(frozen=True, slots=True)
class EpisodeLog:
    """Per-episode record. Rewards are the environment's, unmodified."""

    episode_reward: float
    steps: int
    success: bool
    terminated: bool
    truncated: bool
    termination_reason: str | None
    states_updated: int
    gradient_norm: float
    discounted_return: float = 0.0
    policy_entropy: float = 0.0


def compute_episode_gradients(
    policy: SoftmaxPolicy,
    trajectory: Trajectory,
    returns,
    gamma: float = RL_CONFIG.gamma,
) -> dict[SnakeState, list[float]]:
    """Accumulate sum_t gamma^t * G_t * grad log pi(a_t|s_t) per state.

    The policy is read-only here, so every term uses the parameters that
    generated the episode. Returns are validated against the trajectory.
    """
    n = len(trajectory)
    if not (len(trajectory.states) == len(trajectory.actions) == len(returns) == n):
        raise ValueError("States, actions, rewards and returns must have equal length.")
    if not all(isfinite(g) for g in returns):
        raise ValueError("Returns must be finite.")
    if type(gamma) not in (int, float) or not 0 <= gamma <= 1:
        raise ValueError("gamma must satisfy 0 <= gamma <= 1.")

    grads: dict[SnakeState, list[float]] = {}
    for t, (state, action, g) in enumerate(zip(trajectory.states, trajectory.actions, returns)):
        direction = log_softmax_gradient(policy.probabilities(state), action)
        weight = (gamma ** t) * g
        total = grads.setdefault(state, [0.0] * N_ACTIONS)
        for i in range(N_ACTIONS):
            total[i] += weight * direction[i]
    return grads


def reinforce_update(
    policy: SoftmaxPolicy,
    trajectory: Trajectory,
    *,
    alpha: float = RL_CONFIG.reinforce_alpha,
    gamma: float = RL_CONFIG.gamma,
) -> EpisodeLog:
    """One REINFORCE step: theta += alpha * sum_t gamma^t G_t grad log pi.

    Gradients for the whole episode are accumulated first and applied once,
    so the policy stays fixed throughout. For a truncated episode G_t is the
    finite sampled return (no bootstrap, no extra penalty).
    """
    if type(alpha) not in (int, float) or not isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be positive and finite.")
    returns = discounted_returns(trajectory.rewards, gamma)
    grads = compute_episode_gradients(policy, trajectory, returns, gamma)

    entropy = {
        state: -sum(p * log(p) for p in policy.probabilities(state) if p > 0)
        for state in grads
    }
    norm_sq = 0.0
    for state, grad in grads.items():
        logits = policy.logits_for(state)
        for i in range(N_ACTIONS):
            logits[i] += alpha * grad[i]
            norm_sq += grad[i] ** 2

    return EpisodeLog(
        episode_reward=trajectory.total_reward,
        steps=len(trajectory),
        success=trajectory.success,
        terminated=trajectory.terminated,
        truncated=trajectory.truncated,
        termination_reason=trajectory.termination_reason,
        states_updated=len(grads),
        gradient_norm=norm_sq ** 0.5,
        discounted_return=returns[0] if returns else 0.0,
        policy_entropy=(sum(entropy[state] for state in trajectory.states) / len(trajectory)
                        if trajectory.states else 0.0),
    )


def train_reinforce(
    env: SnakeEnv,
    policy: SoftmaxPolicy,
    episodes: int = RL_CONFIG.training_episodes,
    *,
    alpha: float = RL_CONFIG.reinforce_alpha,
    gamma: float = RL_CONFIG.gamma,
    start_index: int | None = None,
) -> list[EpisodeLog]:
    """Train for a number of episodes and return one log entry per episode."""
    if type(episodes) is not int or episodes < 0:
        raise ValueError("episodes must be a non-negative integer.")
    logs = []
    for _ in range(episodes):
        trajectory = collect_episode(env, policy, start_index=start_index)
        logs.append(reinforce_update(policy, trajectory, alpha=alpha, gamma=gamma))
    return logs
