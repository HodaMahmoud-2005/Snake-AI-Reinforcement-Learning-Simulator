"""Unified greedy evaluation of Value Iteration, Q-Learning and REINFORCE (SNAKE-22).

Protocol (identical for every algorithm)
----------------------------------------
* Same game rules, reward settings and start-state schedule. Evaluation episode
  ``e`` always starts from ``start_states[e % len(start_states)]``.
* ``runs`` independent training runs per method (default 5). Run ``k`` trains
  with seed ``base_seed + k``. Each trained model is evaluated on ``episodes``
  scheduled episodes (default 100). Hyperparameters come from ``configs.settings``
  and are not tuned here.
* Models are trained through ``training.train.run_training``, saved and then
  reloaded with the shared ``training.model_io`` loader; the *loaded* model is
  what gets evaluated.
* Evaluation never learns and never explores: Q-Learning and REINFORCE use
  ``greedy_action`` (no epsilon, no sampling, no table writes); Value Iteration
  looks the action up in its policy. Exact ties go to the first action in
  LEFT, STRAIGHT, RIGHT order (the tie-break of all three implementations).
* The environment is deterministic and greedy policies are deterministic, so
  repeated episodes from the same start state are identical. With the default
  single start state all 100 episodes of a run are the same; variability is
  therefore reported *across runs* (different training seeds), not within a run.
  Value Iteration does not depend on the seed, so its runs are identical and its
  across-run standard deviation of performance is 0.

Planning versus sampled learning
--------------------------------
Value Iteration reads the full transition model (BFS + cache + Bellman sweeps)
and uses zero gameplay episodes; its "training time" is total planning time.
Q-Learning and REINFORCE learn from sampled episodes only; their time is the
wall-clock time of the episode loop. Times are therefore not an equal-work
comparison and are reported as measured.

Time-limit difference
---------------------
Value Iteration solves the uncapped discounted MDP, while evaluation (like
training) applies the live 60-step truncation outside the state. Q-Learning and
REINFORCE are trained under the cap but cannot observe the remaining steps, so
REINFORCE uses finite sampled returns. Truncation adds no reward penalty.

Statistics
----------
Per-run values are means over that run's episodes. Across-run "std" is the
sample standard deviation (n-1); it is 0.0 with a single run. ``steps to win``
is the mean step count of winning episodes only; runs with no win give ``N/A``
and are excluded from that metric's mean/std.

Usage::

    python -m evaluation.evaluate                       # 5 runs x 100 episodes
    python -m evaluation.evaluate --runs 2 --episodes 20 --train-episodes 2000
"""

from __future__ import annotations

import argparse
import csv
import random
import statistics
import time
import tempfile
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Callable

from agents.value_iteration import select_action
from configs.settings import Action, GAME_CONFIG, REWARD_CONFIG, RL_CONFIG, GameConfig, RewardConfig
from environment.game import SnakeState
from environment.snake_env import SnakeEnv
from training.model_io import (
    load_model,
    save_q_learning_agent,
    save_reinforce_policy,
    save_value_iteration_policy,
)
from training.train import run_training

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

METHODS = ("value_iteration", "q_learning", "reinforce")
DEFAULT_RUNS = 5
DEFAULT_EPISODES = 100
NA = "N/A"


@dataclass(frozen=True)
class EpisodeRecord:
    method: str
    run: int
    training_seed: int
    episode: int
    initial_state_index: int
    total_reward: float
    apples: int
    success: bool
    steps: int
    terminated: bool
    truncated: bool
    termination_reason: str
    policy_mode: str = 'greedy'
    discounted_return: float = 0.0
    elapsed_seconds: float = field(default=0.0, compare=False)


@dataclass(frozen=True)
class RunRecord:
    method: str
    run: int
    training_seed: int
    episodes: int
    mean_total_reward: float
    win_rate: float
    mean_apples: float
    mean_winning_steps: float | None
    training_seconds: float
    policy_mode: str = "greedy"
    mean_discounted_return: float = 0.0
    mean_steps: float = 0.0
    collision_rate: float = 0.0
    truncation_rate: float = 0.0
    reward_std: float = 0.0
    min_reward: float = 0.0
    max_reward: float = 0.0
    evaluation_seconds: float = field(default=0.0, compare=False)
    environment_interactions: int = 0


@dataclass
class EvaluationResult:
    episodes: list[EpisodeRecord]
    runs: list[RunRecord]
    summary: list[dict]


# ==================================================
# Greedy policy adapters
# ==================================================

def make_greedy_selector(model) -> Callable[[SnakeState], object]:
    """Return a state -> Action function that neither learns nor explores."""
    if isinstance(model, dict):  # Value Iteration policy
        return lambda state: select_action(state, model)
    if hasattr(model, "greedy_action"):  # QLearningAgent, SoftmaxPolicy
        return model.greedy_action
    raise TypeError("model must be a policy dictionary or provide greedy_action().")


def make_stochastic_selector(policy, seed: int):
    """Sample with an evaluation-local PRNG and read-only probabilities."""
    rng = random.Random(seed)

    def select(state):
        return rng.choices(tuple(Action), weights=policy.probabilities(state), k=1)[0]

    return select


# ==================================================
# Episode evaluation
# ==================================================

def play_episode(env, selector, *, start_index, seed=None, gamma=RL_CONFIG.gamma, observe_step=None):
    """Run a fixed selector against an existing environment until its episode ends."""
    state, _ = env.reset(seed=seed, start_index=start_index)
    discounted_return, discount = 0.0, 1.0
    while not env.done:
        requested = selector(state)
        next_state, reward, _, _, info = env.step(requested)
        if observe_step is not None:
            observe_step(state, requested, next_state, reward, info)
        state = next_state
        discounted_return += discount * reward
        discount *= gamma
    return info, discounted_return


def evaluate_policy(
    selector: Callable[[SnakeState], object],
    *,
    method: str = "policy",
    run: int = 0,
    training_seed: int = 0,
    episodes: int = DEFAULT_EPISODES,
    config: GameConfig = GAME_CONFIG,
    rewards: RewardConfig = REWARD_CONFIG,
    gamma: float = RL_CONFIG.gamma,
    policy_mode: str = "greedy",
) -> list[EpisodeRecord]:
    """Play scheduled episodes using a fixed policy."""
    if type(episodes) is not int or episodes < 1:
        raise ValueError("episodes must be a positive integer.")
    if not config.start_states:
        raise ValueError("At least one start state is required.")

    env = SnakeEnv(config=config, rewards=rewards, seed=training_seed)
    schedule = len(config.start_states)
    records = []
    try:
        for episode in range(episodes):
            started = time.perf_counter()
            start_index = episode % schedule
            info, discounted_return = play_episode(env, selector, start_index=start_index, gamma=gamma)
            records.append(
                EpisodeRecord(
                    method=method,
                    run=run,
                    training_seed=training_seed,
                    episode=episode + 1,
                    initial_state_index=start_index,
                    total_reward=float(info["total_reward"]),
                    apples=int(info["score"]),
                    success=bool(info["success"]),
                    steps=int(info["steps"]),
                    terminated=bool(info["terminated"]),
                    truncated=bool(info["truncated"]),
                    termination_reason=str(info["termination_reason"]),
                    policy_mode=policy_mode, discounted_return=discounted_return,
                    elapsed_seconds=time.perf_counter() - started,
                )
            )
    finally:
        env.close()
    return records


# ==================================================
# Metrics
# ==================================================

def _mean(values):
    return statistics.fmean(values) if values else None


def _std(values):
    """Sample standard deviation; 0.0 for one value, None for none."""
    if not values:
        return None
    return statistics.stdev(values) if len(values) > 1 else 0.0


def summarize_run(
    records: list[EpisodeRecord], training_seconds: float
) -> RunRecord:
    """Aggregate one run's episode records."""
    if not records:
        raise ValueError("records must not be empty.")
    first = records[0]
    wins = [r.steps for r in records if r.success]
    rewards = [r.total_reward for r in records]
    return RunRecord(
        method=first.method,
        run=first.run,
        training_seed=first.training_seed,
        episodes=len(records),
        mean_total_reward=_mean([r.total_reward for r in records]),
        win_rate=sum(r.success for r in records) / len(records),
        mean_apples=_mean([r.apples for r in records]),
        mean_winning_steps=_mean(wins),
        training_seconds=float(training_seconds),
        policy_mode=first.policy_mode,
        mean_discounted_return=_mean([r.discounted_return for r in records]),
        mean_steps=_mean([r.steps for r in records]),
        collision_rate=_mean([r.terminated and not r.success for r in records]),
        truncation_rate=_mean([r.truncated for r in records]),
        reward_std=_std(rewards), min_reward=min(rewards), max_reward=max(rewards),
        evaluation_seconds=sum(r.elapsed_seconds for r in records),
        environment_interactions=sum(r.steps for r in records),
    )


SUMMARY_METRICS = (
    "mean_total_reward",
    "win_rate",
    "mean_apples",
    "mean_winning_steps",
    "training_seconds", "mean_discounted_return", "mean_steps", "collision_rate",
    "truncation_rate", "reward_std", "min_reward", "max_reward",
    "evaluation_seconds", "environment_interactions",
)


def summarize_method(runs: list[RunRecord]) -> dict:
    """Mean and across-run std of every per-run metric for one method."""
    if not runs:
        raise ValueError("runs must not be empty.")
    row = {
        "method": runs[0].method,
        "policy_mode": runs[0].policy_mode,
        "runs": len(runs),
        "episodes_per_run": runs[0].episodes,
    }
    for name in SUMMARY_METRICS:
        values = [getattr(r, name) for r in runs if getattr(r, name) is not None]
        row[f"{name}_mean"] = _mean(values)
        row[f"{name}_std"] = _std(values)
    row["runs_with_wins"] = sum(r.mean_winning_steps is not None for r in runs)
    return row


# ==================================================
# Training through the shared pipeline + shared loader
# ==================================================

def train_and_load(
    method: str,
    *,
    seed: int,
    train_episodes: int | None,
    config: GameConfig,
    workdir: Path,
):
    """Train with ``run_training``, save, reload with the shared loader.

    Returns ``(loaded_model, training_seconds)``.
    """
    result = run_training(
        method,
        episodes=train_episodes,
        seed=seed,
        config=config,
        output_dir=workdir / "training_logs",
    )
    path = workdir / f"{method}.json"
    kwargs = dict(game_config=config, reward_config=REWARD_CONFIG)

    if method == "value_iteration":
        if result.policy is None:
            raise RuntimeError(
                "Value Iteration did not converge: "
                f"{result.planning_result.solution.stopping_reason}"
            )
        save_value_iteration_policy(result.policy, path, **kwargs)
    elif method == "q_learning":
        save_q_learning_agent(result.policy, path, **kwargs)
    else:
        save_reinforce_policy(result.policy, path, **kwargs)

    return load_model(path, **kwargs), result.total_elapsed_seconds


def run_evaluation(
    methods=METHODS,
    *,
    runs: int = DEFAULT_RUNS,
    episodes: int = DEFAULT_EPISODES,
    train_episodes: int | None = None,
    base_seed: int = RL_CONFIG.random_seed,
    config: GameConfig = GAME_CONFIG,
    output_dir: str | Path | None = METRICS_DIR,
) -> EvaluationResult:
    """Train, reload and greedily evaluate every method; optionally write CSVs.

    ``train_episodes=None`` uses ``RL_CONFIG.training_episodes``. Pass
    ``output_dir=None`` to skip writing files.
    """
    if type(runs) is not int or runs < 1:
        raise ValueError("runs must be a positive integer.")
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        raise ValueError(f"Unknown methods {unknown}; choose from {METHODS}.")

    all_episodes: list[EpisodeRecord] = []
    run_rows: list[RunRecord] = []
    summary: list[dict] = []

    with tempfile.TemporaryDirectory() as tmp:
        for method in methods:
            method_runs = []
            for run in range(runs):
                seed = base_seed + run
                workdir = Path(tmp) / f"{method}_run{run}"
                workdir.mkdir(parents=True)
                model, seconds = train_and_load(
                    method,
                    seed=seed,
                    train_episodes=train_episodes,
                    config=config,
                    workdir=workdir,
                )
                records = evaluate_policy(
                    make_greedy_selector(model),
                    method=method,
                    run=run + 1,
                    training_seed=seed,
                    episodes=episodes,
                    config=config,
                )
                all_episodes.extend(records)
                method_runs.append(summarize_run(records, seconds))
            run_rows.extend(method_runs)
            row = summarize_method(method_runs)
            row["training_episodes"] = (
                0 if method == "value_iteration"
                else (train_episodes or RL_CONFIG.training_episodes)
            )
            summary.append(row)

    result = EvaluationResult(all_episodes, run_rows, summary)
    if output_dir is not None:
        write_results(result, Path(output_dir))
    return result


# ==================================================
# CSV export
# ==================================================

def _cell(value):
    return NA if value is None else value


def _write_csv(path: Path, rows: list[dict], fields_: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields_)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _cell(row.get(k)) for k in fields_})


SUMMARY_FIELDS = (
    ["method", "policy_mode", "runs", "episodes_per_run", "training_episodes"]
    + [f"{m}_{s}" for m in SUMMARY_METRICS for s in ("mean", "std")]
    + ["runs_with_wins"]
)


def write_results(result: EvaluationResult, output_dir: Path) -> None:
    """Write raw episodes, per-run aggregates and the method summary."""
    _write_csv(
        output_dir / "evaluation_episodes.csv",
        [asdict(r) for r in result.episodes],
        [f.name for f in fields(EpisodeRecord)],
    )
    _write_csv(
        output_dir / "evaluation_runs.csv",
        [asdict(r) for r in result.runs],
        [f.name for f in fields(RunRecord)],
    )
    _write_csv(output_dir / "evaluation_summary.csv", result.summary, SUMMARY_FIELDS)


# ==================================================
# Command line
# ==================================================

def main(argv=None) -> EvaluationResult:
    parser = argparse.ArgumentParser(description="Unified Snake evaluation (SNAKE-22).")
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES,
                        help="evaluation episodes per run")
    parser.add_argument("--train-episodes", type=int, default=None,
                        help="Q-Learning/REINFORCE training episodes "
                             f"(default {RL_CONFIG.training_episodes})")
    parser.add_argument("--seed", type=int, default=RL_CONFIG.random_seed)
    parser.add_argument("--output-dir", type=Path, default=METRICS_DIR)
    args = parser.parse_args(argv)

    result = run_evaluation(
        args.methods, runs=args.runs, episodes=args.episodes,
        train_episodes=args.train_episodes, base_seed=args.seed,
        output_dir=args.output_dir,
    )
    print(f"{args.runs} runs x {args.episodes} evaluation episodes per method")
    for row in result.summary:
        wins = row["mean_winning_steps_mean"]
        print(
            f"{row['method']:>16}: reward {row['mean_total_reward_mean']:.2f} "
            f"± {row['mean_total_reward_std']:.2f} | win rate "
            f"{row['win_rate_mean']:.2f} | apples {row['mean_apples_mean']:.2f} | "
            f"win steps {NA if wins is None else f'{wins:.1f}'} | "
            f"train {row['training_seconds_mean']:.3f} s"
        )
    print(f"CSV files written to {args.output_dir}")
    return result


if __name__ == "__main__":
    main()
