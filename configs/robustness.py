"""Named held-out Snake conditions for evaluation."""

from collections import deque
from dataclasses import replace

from configs.settings import Action, Direction, GAME_CONFIG, REWARD_CONFIG, RL_CONFIG, GameConfig, RLConfig
from environment.game import SnakeState, is_inside_grid, resolve_transition
from environment.snake_env import ActionNoiseSnakeEnv, SnakeEnv


CONDITIONS = ("original", "starting_states", "transition_dynamics", "reward_schedule")
STARTING_STATES_CONFIG = replace(
    GAME_CONFIG,
    start_states=(
        (((1, 0), (0, 0)), Direction.RIGHT),
        (((4, 1), (4, 0)), Direction.DOWN),
        (((2, 4), (3, 4)), Direction.LEFT),
        (((0, 2), (0, 3)), Direction.UP),
    ),
)
ROBUSTNESS_REWARDS = replace(REWARD_CONFIG, food=5.0)

# SNAKE-27 protocol, fixed before held-out inference.
FROZEN_TRAINING_SEEDS = (51, 52, 53, 54, 55)
FROZEN_RL_CONFIG = RLConfig(
    gamma=0.95, q_learning_alpha=0.1, epsilon_start=1.0, epsilon_min=0.05,
    epsilon_decay=0.9995, reinforce_alpha=0.01, training_episodes=10_000,
    value_iteration_tolerance=1e-5, random_seed=42,
)
FROZEN_MAX_SWEEPS = 10_000
FROZEN_POLICY_MODE = "greedy"
VALUE_ITERATION_FALLBACK = Action.STRAIGHT


def _shortest_win(state: SnakeState, config: GameConfig) -> int | None:
    """Search for a win within the live step cap without constructing a policy."""
    queue = deque([(state, 0)])
    visited = {state}
    while queue:
        state, steps = queue.popleft()
        if steps == config.max_steps:
            continue
        for action in Action:
            outcome = resolve_transition(state, action, config=config)
            if outcome.termination_reason == "win":
                return steps + 1
            if not outcome.terminated and outcome.next_state not in visited:
                visited.add(outcome.next_state)
                queue.append((outcome.next_state, steps + 1))
    return None


def validate_starting_states(config: GameConfig = STARTING_STATES_CONFIG) -> tuple[int, ...]:
    """Validate alternate starts and return shortest win lengths in schedule order."""
    if not config.start_states:
        raise ValueError("At least one alternative starting state is required.")
    env = SnakeEnv(config=config)
    win_lengths = []
    for index, (body, heading) in enumerate(config.start_states):
        prefix = f"Alternative start {index}"
        if len(body) != config.initial_snake_length or len(set(body)) != len(body):
            raise ValueError(f"{prefix}: invalid body length or duplicate cell.")
        if any(not is_inside_grid(cell, config) or cell in config.obstacles for cell in body):
            raise ValueError(f"{prefix}: body cell outside the grid or on an obstacle.")
        if any(abs(x1 - x2) + abs(y1 - y2) != 1 for (x1, y1), (x2, y2) in zip(body, body[1:])):
            raise ValueError(f"{prefix}: body cells must be adjacent.")
        if SnakeState(tuple(body), None).direction != heading:
            raise ValueError(f"{prefix}: heading does not match body.")
        state, _ = env.reset(start_index=index)
        if (state.food is None or not is_inside_grid(state.food, config)
                or state.food in body or state.food in config.obstacles):
            raise ValueError(f"{prefix}: invalid initial food placement.")
        distance = _shortest_win(state, config)
        if distance is None:
            raise ValueError(f"{prefix}: goal unreachable within the step cap.")
        win_lengths.append(distance)
    return tuple(win_lengths)


def make_environment(condition: str = "original", *, seed: int | None = RL_CONFIG.random_seed) -> SnakeEnv:
    """Construct one evaluation condition with fresh episode and RNG state."""
    if condition == "original":
        return SnakeEnv(seed=seed)
    if condition == "starting_states":
        return SnakeEnv(config=STARTING_STATES_CONFIG, seed=seed)
    if condition == "transition_dynamics":
        return ActionNoiseSnakeEnv(seed=seed)
    if condition == "reward_schedule":
        return SnakeEnv(rewards=ROBUSTNESS_REWARDS, seed=seed)
    raise ValueError(f"Unknown environment condition {condition!r}. Choose from {CONDITIONS}.")
