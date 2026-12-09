"""Versioned JSON persistence for Snake policies and tabular agents."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from configs.settings import (
    GAME_CONFIG, RL_CONFIG, REWARD_CONFIG, Action,
    GameConfig, RLConfig, RewardConfig,
)
from environment.game import SnakeState
from agents.q_learning import QLearningAgent, N_ACTIONS
from agents.reinforce import SoftmaxPolicy


SCHEMA_VERSION = 1
SUPPORTED_ALGORITHMS = {"q_learning", "reinforce", "value_iteration"}


def _encode(value: Any) -> Any:
    if isinstance(value, Enum):
        return {"__enum__": type(value).__name__, "name": value.name}
    if is_dataclass(value):
        return {key: _encode(item) for key, item in asdict(value).items()}
    if isinstance(value, (tuple, list)):
        return [_encode(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _encode(item) for key, item in value.items()}
    if value is None or isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Model values must be finite.")
        return value
    raise TypeError(f"Unsupported serialized value: {type(value).__name__}")


def _decode_state(data: dict, config: GameConfig) -> SnakeState:
    def point(value):
        if (not isinstance(value, list) or len(value) != 2
                or any(type(coord) is not int for coord in value)):
            raise ValueError
        x, y = value
        if not (0 <= x < config.grid_width and 0 <= y < config.grid_height):
            raise ValueError
        return x, y

    try:
        body = tuple(point(value) for value in data["body"])
        food_data = data["food"]
        food = None if food_data is None else point(food_data)
        if not body or len(set(body)) != len(body):
            raise ValueError
        return SnakeState(body=body, food=food)
    except (KeyError, TypeError, ValueError):
        raise ValueError("Invalid serialized SnakeState.") from None


def _state_to_data(state: SnakeState, config: GameConfig) -> dict:
    if not isinstance(state, SnakeState):
        raise TypeError("Policy keys must be SnakeState instances.")
    data = {
        "body": [list(point) for point in state.body],
        "food": None if state.food is None else list(state.food),
    }
    _decode_state(data, config)
    return data


def _config_data(game_config, reward_config, rl_config) -> dict:
    return {
        "game": _encode(game_config),
        "rewards": _encode(reward_config),
        "reinforcement_learning": _encode(rl_config),
    }


def _write(path, algorithm, config, parameters, entries, seed, metadata):
    if algorithm not in SUPPORTED_ALGORITHMS:
        raise ValueError(f"Unsupported algorithm: {algorithm}")
    payload = {
        "schema_version": SCHEMA_VERSION,
        "algorithm": algorithm,
        "artifact_type": "inference",
        "configuration": config,
        "parameters": _encode(parameters),
        "seed": seed,
        "metadata": _encode(metadata or {}),
        "entries": entries,
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    temporary_file = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=destination.parent, suffix=".tmp", delete=False
    )
    temporary_path = Path(temporary_file.name)
    try:
        with temporary_file:
            temporary_file.write(content)
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)
    return destination


def _read(path, expected_algorithm, game_config, reward_config, rl_config):
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read model file: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError("Invalid model document.")
    if type(payload.get("schema_version")) is not int or payload["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported model schema version.")
    if payload.get("algorithm") != expected_algorithm:
        raise ValueError(
            f"Expected {expected_algorithm}, got {payload.get('algorithm')!r}."
        )
    expected = _config_data(game_config, reward_config, rl_config)
    if payload.get("configuration") != expected:
        raise ValueError("Model configuration is incompatible with the requested configuration.")
    if not isinstance(payload.get("entries"), list):
        raise ValueError("Invalid model entries.")
    if payload.get("artifact_type", "inference") != "inference":
        raise ValueError("Unsupported model artifact type.")
    if "seed" not in payload or (payload["seed"] is not None and type(payload["seed"]) is not int):
        raise ValueError("Invalid model seed.")
    if not isinstance(payload.get("metadata"), dict):
        raise ValueError("Invalid model metadata.")
    _encode(payload)
    if not isinstance(payload.get("parameters"), dict):
        raise ValueError("Invalid model parameters.")
    return payload


def _validate_vector(values, label):
    if not isinstance(values, list) or len(values) != N_ACTIONS:
        raise ValueError(f"{label} must contain exactly {N_ACTIONS} action values.")
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
        raise ValueError(f"{label} must contain finite numbers.")
    return [float(value) for value in values]


def _loaded_result(model, payload, return_metadata):
    if return_metadata:
        return model, payload.get("metadata", {}), payload["parameters"]
    return model


def save_q_learning_agent(
    agent: QLearningAgent,
    path,
    *,
    game_config: GameConfig = GAME_CONFIG,
    reward_config: RewardConfig = REWARD_CONFIG,
    rl_config: RLConfig = RL_CONFIG,
    metadata: dict | None = None,
):
    if not isinstance(agent, QLearningAgent):
        raise TypeError("agent must be a QLearningAgent.")
    entries = [
        {"state": _state_to_data(state, game_config), "values": _validate_vector(values, "Q-values")}
        for state, values in agent.q_table.items()
    ]
    parameters = {
        "alpha": agent.alpha,
        "gamma": agent.gamma,
        "epsilon": agent.epsilon,
        "epsilon_min": agent.epsilon_min,
        "epsilon_decay": agent.epsilon_decay,
    }
    return _write(
        path, "q_learning",
        _config_data(game_config, reward_config, rl_config),
        parameters, entries, agent.seed, metadata,
    )


def load_q_learning_agent(
    path,
    *,
    game_config: GameConfig = GAME_CONFIG,
    reward_config: RewardConfig = REWARD_CONFIG,
    rl_config: RLConfig = RL_CONFIG,
    return_metadata: bool = False,
):
    payload = _read(path, "q_learning", game_config, reward_config, rl_config)
    params = payload["parameters"]
    try:
        agent = QLearningAgent(
            alpha=params["alpha"],
            gamma=params["gamma"],
            epsilon=params["epsilon"],
            epsilon_min=params["epsilon_min"],
            epsilon_decay=params["epsilon_decay"],
            seed=payload.get("seed"),
        )
        table = {}
        for item in payload["entries"]:
            state = _decode_state(item["state"], game_config)
            if state in table:
                raise ValueError("Duplicate state in Q-table.")
            table[state] = _validate_vector(item["values"], "Q-values")
        agent.q_table = table
        return _loaded_result(agent, payload, return_metadata)
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid Q-Learning model: {exc}") from exc


def save_reinforce_policy(
    policy: SoftmaxPolicy,
    path,
    *,
    game_config: GameConfig = GAME_CONFIG,
    reward_config: RewardConfig = REWARD_CONFIG,
    rl_config: RLConfig = RL_CONFIG,
    alpha: float | None = None,
    gamma: float | None = None,
    metadata: dict | None = None,
):
    if not isinstance(policy, SoftmaxPolicy):
        raise TypeError("policy must be a SoftmaxPolicy.")
    entries = [
        {"state": _state_to_data(state, game_config), "logits": _validate_vector(values, "Logits")}
        for state, values in policy.logits.items()
    ]
    parameters = {
        "initial_logit": policy.initial_logit,
        "alpha": rl_config.reinforce_alpha if alpha is None else alpha,
        "gamma": rl_config.gamma if gamma is None else gamma,
    }
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in parameters.values()):
        raise ValueError("REINFORCE parameters must be finite numbers.")
    if parameters["alpha"] <= 0 or not 0 <= parameters["gamma"] <= 1:
        raise ValueError("Invalid REINFORCE alpha or gamma.")
    return _write(
        path, "reinforce",
        _config_data(game_config, reward_config, rl_config),
        parameters, entries, policy.seed, metadata,
    )


def load_reinforce_policy(
    path,
    *,
    game_config: GameConfig = GAME_CONFIG,
    reward_config: RewardConfig = REWARD_CONFIG,
    rl_config: RLConfig = RL_CONFIG,
    return_metadata: bool = False,
):
    payload = _read(path, "reinforce", game_config, reward_config, rl_config)
    params = payload["parameters"]
    try:
        if (type(params["alpha"]) not in (int, float) or params["alpha"] <= 0
                or type(params["gamma"]) not in (int, float) or not 0 <= params["gamma"] <= 1):
            raise ValueError("Invalid REINFORCE alpha or gamma.")
        policy = SoftmaxPolicy(
            seed=payload.get("seed"),
            initial_logit=params["initial_logit"],
        )
        logits = {}
        for item in payload["entries"]:
            state = _decode_state(item["state"], game_config)
            if state in logits:
                raise ValueError("Duplicate state in logits table.")
            logits[state] = _validate_vector(item["logits"], "Logits")
        policy.logits = logits
        return _loaded_result(policy, payload, return_metadata)
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid REINFORCE model: {exc}") from exc


def save_value_iteration_policy(
    policy: dict,
    path,
    *,
    game_config: GameConfig = GAME_CONFIG,
    reward_config: RewardConfig = REWARD_CONFIG,
    rl_config: RLConfig = RL_CONFIG,
    gamma: float = RL_CONFIG.gamma,
    tolerance: float = RL_CONFIG.value_iteration_tolerance,
    metadata: dict | None = None,
    converged: bool = True,
    seed: int | None = None,
):
    if converged is not True:
        raise ValueError("Cannot save a nonconverged Value Iteration policy.")
    if not isinstance(policy, dict):
        raise TypeError("Value Iteration policy must be a dictionary.")
    if type(gamma) not in (int, float) or not 0 <= gamma < 1:
        raise ValueError("gamma must satisfy 0 <= gamma < 1.")
    if type(tolerance) not in (int, float) or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be positive and finite.")
    entries = []
    for state, action in policy.items():
        if not isinstance(state, SnakeState):
            raise TypeError("Policy keys must be SnakeState instances.")
        try:
            if type(action) not in (int, Action):
                raise ValueError
            action = Action(action)
        except (TypeError, ValueError):
            raise ValueError("Policy contains an invalid action.") from None
        entries.append({"state": _state_to_data(state, game_config), "action": action.name})
    return _write(
        path, "value_iteration",
        _config_data(game_config, reward_config, rl_config),
        {"gamma": gamma, "tolerance": tolerance},
        entries, seed, metadata,
    )


def load_value_iteration_policy(
    path,
    *,
    game_config: GameConfig = GAME_CONFIG,
    reward_config: RewardConfig = REWARD_CONFIG,
    rl_config: RLConfig = RL_CONFIG,
    return_metadata: bool = False,
):
    payload = _read(path, "value_iteration", game_config, reward_config, rl_config)
    parameters = payload["parameters"]
    gamma, tolerance = parameters.get("gamma"), parameters.get("tolerance")
    if (type(gamma) not in (int, float) or not 0 <= gamma < 1
            or type(tolerance) not in (int, float) or tolerance <= 0
            or payload["metadata"].get("converged", True) is not True):
        raise ValueError("Invalid Value Iteration planning parameters.")
    policy = {}
    for item in payload["entries"]:
        try:
            state = _decode_state(item["state"], game_config)
            action = Action[item["action"]]
        except (KeyError, TypeError):
            raise ValueError("Invalid Value Iteration policy entry.") from None
        if state in policy:
            raise ValueError("Duplicate state in Value Iteration policy.")
        policy[state] = action
    return _loaded_result(policy, payload, return_metadata)


def load_model(path, **kwargs):
    """Load a model by the algorithm identifier stored in its document."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read model file: {exc}") from exc
    algorithm = payload.get("algorithm") if isinstance(payload, dict) else None
    loaders = {
        "q_learning": load_q_learning_agent,
        "reinforce": load_reinforce_policy,
        "value_iteration": load_value_iteration_policy,
    }
    if not isinstance(algorithm, str) or algorithm not in loaders:
        raise ValueError(f"Unsupported model algorithm: {algorithm!r}")
    return loaders[algorithm](path, **kwargs)
