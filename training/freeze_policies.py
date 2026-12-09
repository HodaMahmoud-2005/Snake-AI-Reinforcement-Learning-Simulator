"""Produce and verify the SNAKE-27 original-game inference artifacts."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from configs.robustness import (
    FROZEN_MAX_SWEEPS, FROZEN_POLICY_MODE, FROZEN_RL_CONFIG, FROZEN_TRAINING_SEEDS,
    VALUE_ITERATION_FALLBACK,
)
from configs.settings import GAME_CONFIG, REWARD_CONFIG
from evaluation.evaluate import METHODS
from training.model_io import (
    load_model, save_q_learning_agent, save_reinforce_policy, save_value_iteration_policy,
)
from training.train import run_training


POLICIES_DIR = Path(__file__).resolve().parents[1] / "results" / "robustness" / "policies"
MANIFEST_NAME = "manifest.json"
PERSISTED_ATTRIBUTES = {
    "q_learning": ("seed", "alpha", "gamma", "epsilon", "epsilon_min", "epsilon_decay", "q_table"),
    "reinforce": ("seed", "initial_logit", "logits"),
}


def _protocol():
    return {
        "schema_version": 1,
        "environment": "original",
        "game": asdict(GAME_CONFIG),
        "rewards": asdict(REWARD_CONFIG),
        "hyperparameters": asdict(FROZEN_RL_CONFIG),
        "methods": list(METHODS),
        "training_seeds": list(FROZEN_TRAINING_SEEDS),
        "value_iteration_max_sweeps": FROZEN_MAX_SWEEPS,
        "policy_mode": FROZEN_POLICY_MODE,
        "unseen_state_actions": {
            "value_iteration": VALUE_ITERATION_FALLBACK.name,
            "q_learning": "LEFT",
            "reinforce": "LEFT",
        },
    }


def _entry(method, seed):
    planned = method == "value_iteration"
    return {
        "method": method,
        "training_seed": seed,
        "training_episodes": 0 if planned else FROZEN_RL_CONFIG.training_episodes,
        "model_path": f"{method}/seed_{seed}.json",
        "policy_mode": FROZEN_POLICY_MODE,
    }


def _load_options():
    return {"game_config": GAME_CONFIG, "reward_config": REWARD_CONFIG, "rl_config": FROZEN_RL_CONFIG}


def _verify_entry(root, entry, expected):
    path = root / expected["model_path"]
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if any(entry.get(key) != value for key, value in expected.items()) or entry.get("sha256") != digest:
        raise ValueError(f"{path}: manifest entry or SHA-256 mismatch.")
    payload = json.loads(content)
    if not isinstance(payload, dict) or not isinstance(payload.get("metadata"), dict):
        raise ValueError(f"{path}: invalid model provenance.")
    metadata = payload.get("metadata", {})
    method = expected["method"]
    if (payload.get("algorithm") != method or payload.get("seed") != expected["training_seed"]
            or not payload.get("entries")
            or any(metadata.get(key) != value for key, value in expected.items() if key != "model_path")
            or metadata.get("environment") != "original"):
        raise ValueError(f"{path}: invalid model provenance.")
    if method == "value_iteration":
        sweeps = entry.get("planning_sweeps")
        if (type(sweeps) is not int or not 1 <= sweeps <= FROZEN_MAX_SWEEPS
                or metadata.get("planning_sweeps") != sweeps or metadata.get("converged") is not True):
            raise ValueError(f"{path}: invalid planning provenance.")
    return load_model(path, **_load_options())


def verify_manifest(root=POLICIES_DIR):
    """Check coverage, provenance, hashes and compatibility of every artifact."""
    root = Path(root)
    manifest = json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))
    protocol = json.loads(json.dumps(_protocol()))
    if not isinstance(manifest, dict) or any(manifest.get(key) != value for key, value in protocol.items()):
        raise ValueError("Frozen policy manifest does not match the original-game protocol.")
    expected = {(method, seed): _entry(method, seed)
                for method in METHODS for seed in FROZEN_TRAINING_SEEDS}
    entries = manifest.get("policies", [])
    if not isinstance(entries, list) or any(
        not isinstance(entry, dict) or not isinstance(entry.get("method"), str)
        or type(entry.get("training_seed")) is not int for entry in entries
    ):
        raise ValueError("Invalid frozen policy manifest entries.")
    indexed = {(entry["method"], entry["training_seed"]): entry for entry in entries}
    if len(entries) != len(indexed) or set(indexed) != set(expected):
        raise ValueError("Frozen policy manifest must contain every method and seed exactly once.")
    for key, entry in indexed.items():
        _verify_entry(root, entry, expected[key])
    return manifest


def load_frozen_policy(root, manifest, method, seed, *, return_entry=False):
    """Reload one entry from a verified manifest, checking its current bytes."""
    for entry in manifest["policies"]:
        if (entry["method"], entry["training_seed"]) == (method, seed):
            policy = _verify_entry(Path(root), entry, _entry(method, seed))
            return (policy, entry.copy()) if return_entry else policy
    raise ValueError(f"No frozen policy for {method}, training seed {seed}.")


def _save_policy(root, result, entry):
    method = entry["method"]
    path = root / entry["model_path"]
    policy = result.policy
    if policy is None or len(result.metrics) != entry["training_episodes"]:
        raise RuntimeError(f"{path}: training or planning did not complete.")
    metadata = {key: value for key, value in entry.items() if key != "model_path"}
    metadata["environment"] = "original"
    options = _load_options()
    if method == "value_iteration":
        entry["planning_sweeps"] = len(result.dp_residuals)
        metadata.update(planning_sweeps=entry["planning_sweeps"],
                        converged=result.planning_result.solution.converged)
        save_value_iteration_policy(
            policy, path, seed=entry["training_seed"], gamma=FROZEN_RL_CONFIG.gamma,
            tolerance=FROZEN_RL_CONFIG.value_iteration_tolerance,
            converged=metadata["converged"], metadata=metadata, **options,
        )
    elif method == "q_learning":
        save_q_learning_agent(policy, path, metadata=metadata, **options)
    else:
        save_reinforce_policy(policy, path, metadata=metadata, **options)
    entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    loaded = _verify_entry(root, entry, _entry(method, entry["training_seed"]))
    matches = loaded == policy if method == "value_iteration" else all(
        getattr(loaded, name) == getattr(policy, name) for name in PERSISTED_ATTRIBUTES[method]
    )
    if not matches:
        raise RuntimeError(f"{path}: saved policy failed its round trip.")


def freeze_policies(destination=POLICIES_DIR):
    """Train or plan only on the original game and publish a verified new set."""
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f"Frozen policy output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".freeze-") as temporary:
        workspace = Path(temporary)
        # The published directory needs the normal permissions of its parent.
        staged = workspace.with_name(workspace.name + "-policies")
        staged.mkdir()
        try:
            policies = []
            for method in METHODS:
                for seed in FROZEN_TRAINING_SEEDS:
                    entry = _entry(method, seed)
                    print(f"Freezing {method}, seed {seed}", flush=True)
                    planning = {"max_iterations": FROZEN_MAX_SWEEPS} if method == "value_iteration" else {}
                    result = run_training(
                        method, seed=seed, episodes=FROZEN_RL_CONFIG.training_episodes,
                        config=GAME_CONFIG, rl_config=FROZEN_RL_CONFIG,
                        output_dir=workspace / "metrics" / method / str(seed), **planning,
                    )
                    _save_policy(staged, result, entry)
                    policies.append(entry)
            manifest = {**_protocol(), "policies": policies}
            (staged / MANIFEST_NAME).write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n",
            )
            verify_manifest(staged)
            staged.rename(destination)
        finally:
            if staged.exists():
                staged.rename(workspace / "policies")
    return destination
