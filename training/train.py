"""Common training and planning entry point for the Snake AI project."""

from __future__ import annotations

import csv
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from configs.settings import GAME_CONFIG, RL_CONFIG, RLConfig
from environment.snake_env import SnakeEnv
from agents.q_learning import QLearningAgent, train_q_learning
from agents.reinforce import SoftmaxPolicy, train_reinforce
from agents.value_iteration import plan_value_iteration


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

DP_FIELDS = [
    "method", "iteration", "residual", "elapsed_seconds",
]

SUMMARY_FIELDS = [
    "method", "seed", "episodes", "total_elapsed_seconds",
]


@dataclass(frozen=True)
class EpisodeMetrics:
    method: str
    episode: int
    seed: int
    initial_state_index: int
    episode_return: float
    steps: int
    apples: int
    success: bool
    terminated: bool
    truncated: bool
    elapsed_seconds: float
    discounted_return: float = 0.0
    termination_reason: str | None = None
    cumulative_seconds: float = 0.0
    cumulative_interactions: int = 0
    epsilon: float | None = None
    q_table_size: int | None = None
    q_updates: int | None = None
    mean_abs_td_error: float | None = None
    max_abs_td_error: float | None = None
    gradient_norm: float | None = None
    policy_entropy: float | None = None
    learned_states: int | None = None
    states_updated: int | None = None


EPISODE_FIELDS = [field.name for field in fields(EpisodeMetrics)]


@dataclass
class TrainingResult:
    method: str
    policy: Any
    metrics: list[EpisodeMetrics]
    planning_result: Any = None
    dp_residuals: list[float] | None = None
    total_elapsed_seconds: float = 0.0


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_method_summary(path: Path, row: dict) -> None:
    existing = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as file:
            existing = [
                item for item in csv.DictReader(file)
                if item.get("method") != row["method"]
            ]

    existing.append(row)
    _write_csv(path, existing, SUMMARY_FIELDS)


def run_training(
    method: str,
    *,
    episodes: int | None = None,
    seed: int = RL_CONFIG.random_seed,
    config=GAME_CONFIG,
    output_dir: str | Path | None = None,
    max_states: int | None = None,
    max_seconds: float | None = None,
    max_iterations: int | None = None,
    tolerance: float | None = None,
    rl_config: RLConfig = RL_CONFIG,
    progress_every: int = 0,
) -> TrainingResult:
    """
    Run Q-Learning, REINFORCE, or Value Iteration.

    Q-Learning and REINFORCE use episode budgets.
    Value Iteration uses max_states and max_seconds for state enumeration,
    and max_iterations for Bellman sweeps. max_seconds does not cap the
    complete planning pipeline.
    Rendering is deliberately not called during timed runs.
    """
    method = method.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "qlearning": "q_learning",
        "q_learning": "q_learning",
        "reinforce": "reinforce",
        "valueiteration": "value_iteration",
        "value_iteration": "value_iteration",
        "vi": "value_iteration",
    }
    if method not in aliases:
        raise ValueError(
            "method must be 'q_learning', 'reinforce', or 'value_iteration'"
        )
    method = aliases[method]

    if type(progress_every) is not int or progress_every < 0:
        raise ValueError('progress_every must be a non-negative integer')
    metrics_dir = Path(output_dir) if output_dir is not None else METRICS_DIR
    metrics_dir.mkdir(parents=True, exist_ok=True)

    if method == "value_iteration":
        candidates = {
            "max_states": max_states,
            "max_seconds": max_seconds,
            "max_iterations": max_iterations,
            "tolerance": rl_config.value_iteration_tolerance if tolerance is None else tolerance,
            "gamma": rl_config.gamma,
        }
        kwargs = {
            key: value for key, value in candidates.items()
            if value is not None
        }

        started = time.perf_counter()
        plan = plan_value_iteration(config, **kwargs)
        elapsed = time.perf_counter() - started

        solution = getattr(plan, "solution", None)
        residuals = list(getattr(solution, "delta_history", []) or [])
        if not residuals and solution is not None:
            final_delta = getattr(solution, "final_delta", None)
            if final_delta is not None:
                residuals = [float(final_delta)]

        rows = [
            {
                "method": method,
                "iteration": index + 1,
                "residual": float(value),
                "elapsed_seconds": None,
            }
            for index, value in enumerate(residuals)
        ]
        _write_csv(
            metrics_dir / "value_iteration_residuals.csv",
            rows,
            DP_FIELDS,
        )
        _write_method_summary(
            metrics_dir / "training_summary.csv",
            {
                "method": method,
                "seed": seed,
                "episodes": 0,
                "total_elapsed_seconds": elapsed,
            },
        )

        return TrainingResult(
            method=method,
            policy=plan.policy,
            metrics=[],
            planning_result=plan,
            dp_residuals=residuals,
            total_elapsed_seconds=elapsed,
        )

    if any(value is not None for value in (max_states, max_seconds, max_iterations, tolerance)):
        raise ValueError("Planning limits apply only to Value Iteration")
    if episodes is None:
        episodes = rl_config.training_episodes
    if type(episodes) is not int or episodes < 1:
        raise ValueError("episodes must be a positive integer")

    start_states = getattr(config, "start_states", ())
    schedule_size = max(1, len(start_states))

    training_started = time.perf_counter()
    env = SnakeEnv(config=config, seed=seed)
    metrics: list[EpisodeMetrics] = []

    if method == "q_learning":
        policy = QLearningAgent(
            seed=seed, alpha=rl_config.q_learning_alpha, gamma=rl_config.gamma,
            epsilon=rl_config.epsilon_start, epsilon_decay=rl_config.epsilon_decay,
            epsilon_min=rl_config.epsilon_min,
        )
        trainer_options = {}
        trainer = train_q_learning
    else:
        policy = SoftmaxPolicy(seed=seed)
        trainer = train_reinforce
        trainer_options = dict(alpha=rl_config.reinforce_alpha, gamma=rl_config.gamma)

    interactions = 0
    try:
        for episode_number in range(1, episodes + 1):
            start_index = (episode_number - 1) % schedule_size
            started = time.perf_counter()

            logs = trainer(
                env,
                policy,
                1,
                start_index=start_index,
                **trainer_options,
            )

            elapsed = time.perf_counter() - started
            if len(logs) != 1:
                raise RuntimeError("Trainer must return one log per completed episode")
            log = logs[0]
            interactions += log.steps
            metrics.append(EpisodeMetrics(
                method=method, episode=episode_number, seed=seed,
                initial_state_index=start_index, episode_return=log.episode_reward,
                steps=log.steps, apples=env.score, success=log.success,
                terminated=log.terminated, truncated=log.truncated,
                elapsed_seconds=elapsed, discounted_return=log.discounted_return,
                termination_reason=log.termination_reason,
                cumulative_seconds=time.perf_counter() - training_started,
                cumulative_interactions=interactions,
                epsilon=getattr(log, "epsilon", None),
                q_table_size=len(policy.q_table) if method == "q_learning" else None,
                q_updates=getattr(log, "q_updates", None),
                mean_abs_td_error=getattr(log, "mean_abs_td_error", None),
                max_abs_td_error=getattr(log, "max_abs_td_error", None),
                gradient_norm=getattr(log, "gradient_norm", None),
                policy_entropy=getattr(log, "policy_entropy", None),
                learned_states=len(policy.logits) if method == "reinforce" else None,
                states_updated=getattr(log, "states_updated", None),
            ))
            if progress_every and (episode_number % progress_every == 0 or episode_number == episodes):
                print(f"{method} seed={seed}: {episode_number}/{episodes} episodes", flush=True)
    finally:
        env.close()

    total_elapsed = time.perf_counter() - training_started

    rows = [asdict(item) for item in metrics]
    _write_csv(
        metrics_dir / f"{method}_episodes.csv",
        rows,
        EPISODE_FIELDS,
    )

    _write_method_summary(
        metrics_dir / "training_summary.csv",
        {
            "method": method,
            "seed": seed,
            "episodes": episodes,
            "total_elapsed_seconds": total_elapsed,
        },
    )

    return TrainingResult(
        method=method,
        policy=policy,
        metrics=metrics,
        total_elapsed_seconds=total_elapsed,
    )


def train(
    method: str,
    **kwargs,
) -> TrainingResult:
    """Alias for the common training entry point."""
    return run_training(method, **kwargs)
