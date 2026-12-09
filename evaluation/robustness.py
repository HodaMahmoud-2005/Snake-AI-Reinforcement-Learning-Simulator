"""Evaluate the frozen original-game policies on all four Snake conditions."""

import argparse
import gzip
import hashlib
import io
import json
import math
import os
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from configs.robustness import (
    CONDITIONS, FROZEN_POLICY_MODE, FROZEN_RL_CONFIG, FROZEN_TRAINING_SEEDS, make_environment,
)
from configs.settings import GAME_CONFIG
from evaluation.evaluate import METHODS, _write_csv, play_episode
from evaluation.frozen_policy import FrozenGreedySelector
from training.freeze_policies import MANIFEST_NAME, POLICIES_DIR, verify_manifest
from training.model_io import load_model


OUTPUT_DIR = POLICIES_DIR.parent / "evaluation"
PRIMARY_EPISODES = 100
SMOKE_EPISODES = 4
EVALUATION_SEED_BASE = 100_000
EPISODES_FILE = "evaluation_episodes.csv"
TRACES_FILE = "failure_traces.jsonl.gz"
CONFIG_FILE = "evaluation_config.json"
EPISODE_FIELDS = (
    "algorithm", "policy_mode", "training_seed", "evaluation_seed", "condition",
    "episode_id", "start_state_id", "total_reward", "success", "apples", "steps",
    "termination_reason", "unseen_state_count", "fallback_count", "action_noise_count",
)
TERMINATION_REASONS = {"win", "wall_collision", "obstacle_collision", "self_collision", "step_limit"}


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _state_data(state):
    return {"body": [list(cell) for cell in state.body],
            "food": None if state.food is None else list(state.food)}


def _step_data(state, requested, next_state, reward, info):
    return {
        "step": info["steps"],
        "state": _state_data(state),
        "requested_action": int(requested),
        "executed_action": info.get("executed_action", int(requested)),
        "reward": reward,
        "next_state": _state_data(next_state),
        "termination_reason": info["termination_reason"],
    }


def _episode_key(row):
    return row["algorithm"], row["training_seed"], row["condition"], row["episode_id"]


def _episode_schedule(env, episode_id):
    return EVALUATION_SEED_BASE + episode_id - 1, (episode_id - 1) % len(env.config.start_states)


def _evaluate_episode(env, model, entry, condition, episode_id):
    evaluation_seed, start = _episode_schedule(env, episode_id)
    selector = FrozenGreedySelector(model)
    trace = []

    def observe(state, requested, next_state, reward, info):
        trace.append(_step_data(state, requested, next_state, reward, info))

    info, _ = play_episode(env, selector, start_index=start, seed=evaluation_seed,
                           observe_step=observe)
    row = {
        "algorithm": entry["method"], "policy_mode": entry["policy_mode"],
        "training_seed": entry["training_seed"], "evaluation_seed": evaluation_seed,
        "condition": condition, "episode_id": episode_id, "start_state_id": start,
        "total_reward": info["total_reward"], "success": info["success"], "apples": info["score"],
        "steps": info["steps"], "termination_reason": info["termination_reason"],
        "unseen_state_count": selector.unseen_count, "fallback_count": selector.fallback_count,
        "action_noise_count": sum(step["requested_action"] != step["executed_action"] for step in trace),
    }
    return row, trace


def _validate_records(rows, episodes, schedule_sizes, failure_keys=None, *,
                      methods=METHODS, training_seeds=FROZEN_TRAINING_SEEDS,
                      policy_mode=FROZEN_POLICY_MODE):
    expected = {(method, seed, condition, episode)
                for method in methods for seed in training_seeds
                for condition in CONDITIONS for episode in range(1, episodes + 1)}
    actual = set()
    failures = set()
    for row in rows:
        if set(row) != set(EPISODE_FIELDS) or any(value is None for value in row.values()):
            raise ValueError("Episode is missing required metrics.")
        key = _episode_key(row)
        method, _, condition, episode = key
        if key not in expected or key in actual:
            raise ValueError(f"Unexpected or duplicate episode: {key}")
        actual.add(key)
        if not row["success"]:
            failures.add(key)
        reason = row["termination_reason"]
        if (
            row["policy_mode"] != policy_mode
            or row["evaluation_seed"] != EVALUATION_SEED_BASE + episode - 1
            or row["start_state_id"] != (episode - 1) % schedule_sizes[condition]
            or reason not in TERMINATION_REASONS
            or row["success"] != (reason == "win")
            or row["success"] != (row["apples"] == GAME_CONFIG.apples_to_win)
            or not 0 <= row["apples"] <= GAME_CONFIG.apples_to_win
            or not 1 <= row["steps"] <= GAME_CONFIG.max_steps
            or (reason == "step_limit" and row["steps"] != GAME_CONFIG.max_steps)
            or not math.isfinite(row["total_reward"])
            or not 0 <= row["fallback_count"] <= row["unseen_state_count"] <= row["steps"]
            or (row["fallback_count"] != (row["unseen_state_count"] if method == "value_iteration" else 0))
            or not 0 <= row["action_noise_count"] <= row["steps"]
            or (condition != "transition_dynamics" and row["action_noise_count"] != 0)
        ):
            raise ValueError(f"Inconsistent episode metrics: {key}")
    if actual != expected or (failure_keys is not None and failures != failure_keys):
        raise ValueError("Incomplete episode or failure-trace coverage.")


def _model_snapshot(model):
    if isinstance(model, dict):
        return deepcopy(model)
    parameters = {name: value for name, value in vars(model).items() if name != "_rng"}
    return deepcopy(parameters), model._rng.getstate()


def replay_failure(record):
    """Replay requested actions and check the seeded execution and every transition."""
    row, recorded = record["episode"], record["trace"]
    if row["success"] or len(recorded) != row["steps"]:
        raise ValueError("A failure trace must contain every step of a failed episode.")
    env = make_environment(row["condition"], seed=row["evaluation_seed"])
    actual = []

    def observe(state, requested, next_state, reward, info):
        actual.append(_step_data(state, requested, next_state, reward, info))

    requests = iter(step["requested_action"] for step in recorded)
    try:
        info, _ = play_episode(env, lambda state: next(requests), seed=row["evaluation_seed"],
                               start_index=row["start_state_id"], observe_step=observe)
    except StopIteration as error:
        raise ValueError("Failure trace ended before the environment terminated.") from error
    finally:
        env.close()
    if (actual != recorded or info["success"] or info["total_reward"] != row["total_reward"]
            or info["score"] != row["apples"] or info["termination_reason"] != row["termination_reason"]
            or sum(step["requested_action"] != step["executed_action"] for step in actual)
            != row["action_noise_count"]):
        raise ValueError(f"Failure trace did not replay: {_episode_key(row)}")
    return info


def run_evaluation(policy_dir=POLICIES_DIR, output_dir=OUTPUT_DIR, *, episodes=PRIMARY_EPISODES):
    """Evaluate every frozen model without training, re-planning, or policy writes."""
    if type(episodes) is not int or episodes < 1:
        raise ValueError("episodes must be a positive integer")
    policy_dir, output_dir = Path(policy_dir).resolve(), Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Evaluation output already exists: {output_dir}")
    manifest_path = policy_dir / MANIFEST_NAME
    manifest_hash = _sha256(manifest_path)
    manifest = verify_manifest(policy_dir)
    rows, failure_keys, condition_configs = [], set(), {}
    trace_bytes = io.BytesIO()
    with gzip.GzipFile(fileobj=trace_bytes, mode="wb", mtime=0) as failure_file:
        for entry in manifest["policies"]:
            path = policy_dir / entry["model_path"]
            model = load_model(path, rl_config=FROZEN_RL_CONFIG)
            before = _model_snapshot(model)
            for condition in CONDITIONS:
                env = make_environment(condition, seed=EVALUATION_SEED_BASE)
                try:
                    condition_configs[condition] = {"game": asdict(env.config), "rewards": asdict(env.rewards)}
                    for episode in range(1, episodes + 1):
                        row, trace = _evaluate_episode(env, model, entry, condition, episode)
                        rows.append(row)
                        if not row["success"]:
                            failure = {"episode": row, "trace": trace}
                            replay_failure(failure)
                            failure_file.write((json.dumps(failure, separators=(",", ":")) + "\n").encode("utf-8"))
                            failure_keys.add(_episode_key(row))
                finally:
                    env.close()
            if _model_snapshot(model) != before or _sha256(path) != entry["sha256"]:
                raise RuntimeError(f"Frozen policy changed during evaluation: {path}")
    if _sha256(manifest_path) != manifest_hash or verify_manifest(policy_dir) != manifest:
        raise RuntimeError("Frozen policy manifest changed during evaluation.")
    _validate_records(rows, episodes,
                      {name: len(config["game"]["start_states"]) for name, config in condition_configs.items()},
                      failure_keys)
    try:
        reference = Path(os.path.relpath(manifest_path, output_dir)).as_posix()
    except ValueError:  # Windows allows the output and models on different drives.
        reference = manifest_path.as_uri()
    config = {
        "schema_version": 1, "policy_mode": FROZEN_POLICY_MODE,
        "run_type": "primary" if episodes >= PRIMARY_EPISODES else "smoke",
        "episodes_per_group": episodes, "episode_count": len(rows), "failure_trace_count": len(failure_keys),
        "algorithms": list(METHODS), "training_seeds": list(FROZEN_TRAINING_SEEDS),
        "conditions": condition_configs,
        "evaluation_seed_base": EVALUATION_SEED_BASE,
        "evaluation_seed_schedule": "base + episode_id - 1, shared across methods, training seeds and conditions",
        "start_state_schedule": "(episode_id - 1) % number of starts, zero-based start_state_id",
        "transition_dynamics_action_probabilities": {"requested": 0.9, "each_alternative": 0.05},
        "policy_manifest": {"path": reference, "sha256": manifest_hash},
        "unseen_state_actions": manifest["unseen_state_actions"],
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    _write_csv(output_dir / EPISODES_FILE, rows, EPISODE_FIELDS)
    (output_dir / TRACES_FILE).write_bytes(trace_bytes.getvalue())
    (output_dir / CONFIG_FILE).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8", newline="\n")
    return config


def add_arguments(parser):
    parser.add_argument("--policy-dir", type=Path, default=POLICIES_DIR,
                        help="directory containing the frozen policy manifest and models")
    parser.add_argument("--output-dir", type=Path, help="fresh directory for evaluation artifacts")
    parser.add_argument("--smoke", action="store_true",
                        help="run four episodes per group instead of the fixed 100")


def run_cli(args, parser):
    output_dir = args.output_dir or (OUTPUT_DIR.with_name("smoke") if args.smoke else OUTPUT_DIR)
    try:
        config = run_evaluation(args.policy_dir, output_dir,
                                episodes=SMOKE_EPISODES if args.smoke else PRIMARY_EPISODES)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(f"Wrote {config['episode_count']} episodes and {config['failure_trace_count']} verified failure traces to {output_dir}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    run_cli(parser.parse_args(argv), parser)


if __name__ == "__main__":
    main()
