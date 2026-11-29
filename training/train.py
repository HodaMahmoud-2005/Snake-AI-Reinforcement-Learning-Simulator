"""Common training and planning entry point for the Snake AI project."""

from __future__ import annotations

import csv
import inspect
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from configs.settings import GAME_CONFIG, RL_CONFIG
from environment.snake_env import SnakeEnv
from agents.q_learning import QLearningAgent, train_q_learning
from agents.reinforce import SoftmaxPolicy, train_reinforce
from agents.value_iteration import plan_value_iteration


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

EPISODE_FIELDS = [
    "method", "episode", "seed", "initial_state_index",
    "episode_return", "steps", "apples", "success",
    "terminated", "truncated", "elapsed_seconds",
]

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


def _accepted_kwargs(function, candidates: dict) -> dict:
    """Pass only keyword arguments supported by the target API."""
    signature = inspect.signature(function)
    accepts_extra = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    if accepts_extra:
        return candidates
    return {
        key: value for key, value in candidates.items()
        if key in signature.parameters
    }


def _episode_value(log, name: str, default=None):
    if isinstance(log, dict):
        return log.get(name, default)
    return getattr(log, name, default)




def _save_episode_metrics(method: str, metrics: list[EpisodeMetrics]) -> None:
    rows = [asdict(item) for item in metrics]
    _write_csv(
        METRICS_DIR / f"{method}_episodes.csv",
        rows,
        EPISODE_FIELDS,
    )


def _save_dp_metrics(residuals: list[float], elapsed: float) -> None:
    rows = [
        {
            "method": "value_iteration",
            "iteration": index + 1,
            "residual": residual,
            "elapsed_seconds": elapsed,
        }
        for index, residual in enumerate(residuals)
    ]
    _write_csv(
        METRICS_DIR / "value_iteration_residuals.csv",
        rows,
        DP_FIELDS,
    )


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
    tolerance: float = RL_CONFIG.value_iteration_tolerance,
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

    metrics_dir = Path(output_dir) if output_dir is not None else METRICS_DIR
    metrics_dir.mkdir(parents=True, exist_ok=True)

    if method == "value_iteration":
        candidates = {
            "max_states": max_states,
            "max_seconds": max_seconds,
            "max_iterations": max_iterations,
            "tolerance": tolerance,
            "gamma": RL_CONFIG.gamma,
        }
        kwargs = {
            key: value for key, value in candidates.items()
            if value is not None
        }
        kwargs = _accepted_kwargs(plan_value_iteration, kwargs)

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
                "elapsed_seconds": elapsed,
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

    if episodes is None:
        episodes = RL_CONFIG.training_episodes
    if not isinstance(episodes, int) or episodes < 1:
        raise ValueError("episodes must be a positive integer")

    start_states = getattr(config, "start_states", ())
    schedule_size = max(1, len(start_states))

    training_started = time.perf_counter()
    env = SnakeEnv(config=config, seed=seed)
    metrics: list[EpisodeMetrics] = []

    if method == "q_learning":
        agent = QLearningAgent(seed=seed)
        policy = agent
        trainer = train_q_learning
    else:
        policy = SoftmaxPolicy(seed=seed)
        trainer = train_reinforce

    try:
        for episode_number in range(1, episodes + 1):
            start_index = (episode_number - 1) % schedule_size
            started = time.perf_counter()

            logs = trainer(
                env,
                policy,
                1,
                start_index=start_index,
            )

            elapsed = time.perf_counter() - started
            log = logs[-1]

            episode_return = _episode_value(
                log, "episode_reward", env.total_reward
            )
            steps = _episode_value(log, "steps", env.steps)
            success = _episode_value(
                log, "success", env.termination_reason == "win"
            )
            terminated = _episode_value(
                log, "terminated", env.terminated
            )
            truncated = _episode_value(
                log, "truncated", env.truncated
            )
            apples = env.score

            metrics.append(
                EpisodeMetrics(
                    method=method,
                    episode=episode_number,
                    seed=seed,
                    initial_state_index=start_index,
                    episode_return=float(episode_return),
                    steps=int(steps),
                    apples=int(apples),
                    success=bool(success),
                    terminated=bool(terminated),
                    truncated=bool(truncated),
                    elapsed_seconds=elapsed,
                )
            )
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
