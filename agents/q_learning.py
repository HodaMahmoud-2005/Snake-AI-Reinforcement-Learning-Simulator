"""Tabular Q-Learning agent with epsilon-greedy exploration."""

import random
from dataclasses import dataclass
from math import isfinite

from configs.settings import RL_CONFIG, Action
from environment.game import SnakeState
from environment.snake_env import SnakeEnv


N_ACTIONS = len(Action)
ACTIONS = tuple(Action)


@dataclass(frozen=True, slots=True)
class QLearningEpisodeLog:
    """Metrics recorded after one training episode."""

    episode_reward: float
    steps: int
    success: bool
    terminated: bool
    truncated: bool
    termination_reason: str | None
    q_updates: int
    epsilon: float
    discounted_return: float = 0.0
    mean_abs_td_error: float = 0.0
    max_abs_td_error: float = 0.0


class QLearningAgent:
    """Dictionary-based Q-Learning agent.

    Each full SnakeState maps to three action values ordered as:
    LEFT, STRAIGHT, RIGHT.

    Exact greedy ties are resolved in favor of the first action.
    Unseen states have zero values and are not inserted when read.
    """

    def __init__(
        self,
        *,
        alpha: float = RL_CONFIG.q_learning_alpha,
        gamma: float = RL_CONFIG.gamma,
        epsilon: float = RL_CONFIG.epsilon_start,
        epsilon_min: float = RL_CONFIG.epsilon_min,
        epsilon_decay: float = RL_CONFIG.epsilon_decay,
        seed: int | None = RL_CONFIG.random_seed,
    ):
        self._validate_rate("alpha", alpha, lower_open=True)
        self._validate_rate("gamma", gamma)
        self._validate_rate("epsilon", epsilon)
        self._validate_rate("epsilon_min", epsilon_min)
        self._validate_rate("epsilon_decay", epsilon_decay, lower_open=True)

        if epsilon_min > epsilon:
            raise ValueError("epsilon_min cannot exceed epsilon.")

        self.last_td_error = 0.0
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)

        self.seed = seed
        self._rng = random.Random(seed)

        self.q_table: dict[SnakeState, list[float]] = {}

    @staticmethod
    def _validate_rate(
        name: str,
        value: float,
        *,
        lower_open: bool = False,
    ) -> None:
        if type(value) not in (int, float) or not isfinite(value):
            raise ValueError(f"{name} must be a finite number.")

        lower_valid = value > 0 if lower_open else value >= 0
        if not lower_valid or value > 1:
            lower = "0 <" if lower_open else "0 <="
            raise ValueError(f"{name} must satisfy {lower} {name} <= 1.")

    @staticmethod
    def _check_state(state: SnakeState) -> None:
        if not isinstance(state, SnakeState):
            raise TypeError("state must be a SnakeState.")

    @staticmethod
    def _check_action(action: int | Action) -> Action:
        try:
            return Action(action)
        except (TypeError, ValueError):
            raise ValueError("action must be LEFT, STRAIGHT, or RIGHT.") from None

    def peek_values(self, state: SnakeState) -> tuple[float, ...]:
        """Read Q-values without inserting an unseen state."""
        self._check_state(state)
        values = self.q_table.get(state)

        if values is None:
            return (0.0,) * N_ACTIONS

        return tuple(values)

    def values_for(self, state: SnakeState) -> list[float]:
        """Get mutable Q-values, initializing unseen states to zero."""
        self._check_state(state)
        return self.q_table.setdefault(state, [0.0] * N_ACTIONS)

    def greedy_action(self, state: SnakeState) -> Action:
        """Select the highest-valued action.

        Ties go to the first action: LEFT, STRAIGHT, then RIGHT.
        This method does not modify the Q-table or random generator.
        """
        values = self.peek_values(state)
        best_index = max(range(N_ACTIONS), key=values.__getitem__)
        return ACTIONS[best_index]

    def select_action(
        self,
        state: SnakeState,
        *,
        explore: bool = True,
    ) -> Action:
        """Select an epsilon-greedy action.

        With exploration enabled, choose a uniform random action with
        probability epsilon. Otherwise choose the greedy action.

        explore=False performs greedy evaluation without changing epsilon,
        Q-values, or the random generator.
        """
        self._check_state(state)

        if not explore:
            return self.greedy_action(state)

        if self._rng.random() < self.epsilon:
            return self._rng.choice(ACTIONS)

        return self.greedy_action(state)

    def update(
        self,
        state: SnakeState,
        action: int | Action,
        reward: float,
        next_state: SnakeState,
        *,
        terminated: bool = False,
        truncated: bool = False,
    ) -> float:
        """Apply one Q-Learning temporal-difference update.

        True terminal transitions use reward only.
        Nonterminal transitions bootstrap from the next state's maximum
        Q-value. External truncation is nonterminal and must bootstrap.
        """
        self._check_state(state)
        self._check_state(next_state)
        action = self._check_action(action)

        if type(reward) not in (int, float) or not isfinite(reward):
            raise ValueError("reward must be a finite number.")

        if type(terminated) is not bool:
            raise TypeError("terminated must be a bool.")
        if type(truncated) is not bool:
            raise TypeError("truncated must be a bool.")
        if terminated and truncated:
            raise ValueError("A transition cannot be both terminated and truncated.")

        values = self.values_for(state)
        action_index = int(action)
        old_value = values[action_index]

        if terminated:
            target = float(reward)
        else:
            next_values = self.peek_values(next_state)
            target = float(reward) + self.gamma * max(next_values)

        self.last_td_error = target - old_value
        new_value = old_value + self.alpha * self.last_td_error
        values[action_index] = new_value

        return new_value

    def decay_epsilon(self) -> float:
        """Decay exploration once per episode, respecting its floor."""
        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay,
        )
        return self.epsilon

    def reseed(self, seed: int | None) -> None:
        """Reset the agent's random generator."""
        self.seed = seed
        self._rng = random.Random(seed)


def train_q_learning(
    env: SnakeEnv,
    agent: QLearningAgent,
    episodes: int = RL_CONFIG.training_episodes,
    *,
    start_index: int | None = None,
) -> list[QLearningEpisodeLog]:
    """Train a Q-Learning agent through sampled environment interaction.

    The agent only observes reset() and step() results. It does not access
    the environment's transition model.

    Epsilon decays once after each completed training episode.
    """
    if not isinstance(env, SnakeEnv):
        raise TypeError("env must be a SnakeEnv.")

    if not isinstance(agent, QLearningAgent):
        raise TypeError("agent must be a QLearningAgent.")

    if type(episodes) is not int or episodes < 0:
        raise ValueError("episodes must be a non-negative integer.")

    logs: list[QLearningEpisodeLog] = []

    for _ in range(episodes):
        state, _ = env.reset(start_index=start_index)
        episode_epsilon = agent.epsilon
        q_updates = 0
        final_info = {}
        discounted_return = 0.0
        discount = 1.0
        td_sum = td_max = 0.0

        while not env.done:
            action = agent.select_action(state, explore=True)

            next_state, reward, terminated, truncated, final_info = (
                env.step(action)
            )

            agent.update(
                state,
                action,
                reward,
                next_state,
                terminated=terminated,
                truncated=truncated,
            )

            discounted_return += discount * reward
            discount *= agent.gamma
            abs_error = abs(agent.last_td_error)
            td_sum += abs_error
            td_max = max(td_max, abs_error)
            q_updates += 1
            state = next_state

        logs.append(
            QLearningEpisodeLog(
                episode_reward=float(final_info["total_reward"]),
                steps=int(final_info["steps"]),
                success=bool(final_info["success"]),
                terminated=bool(env.terminated),
                truncated=bool(env.truncated),
                termination_reason=final_info["termination_reason"],
                q_updates=q_updates,
                epsilon=episode_epsilon,
                discounted_return=discounted_return,
                mean_abs_td_error=td_sum / q_updates,
                max_abs_td_error=td_max,
            )
        )

        agent.decay_epsilon()

    return logs
