"""Verify the frozen original-game artifacts and their inference protocol."""

from copy import deepcopy
import hashlib
import json
import shutil

import pytest

from configs.robustness import FROZEN_RL_CONFIG
from configs.settings import Action
from environment.game import SnakeState
from environment.snake_env import SnakeEnv
from evaluation.frozen_policy import FrozenGreedySelector
from training.experiments import main
from training.freeze_policies import POLICIES_DIR, verify_manifest
from training.model_io import load_model


METHODS = ("value_iteration", "q_learning", "reinforce")
SEEDS = (51, 52, 53, 54, 55)


def test_manifest_covers_locked_original_training_and_all_artifacts():
    manifest = verify_manifest()
    assert manifest["training_seeds"] == list(SEEDS)
    assert manifest["environment"] == "original"
    assert manifest["policy_mode"] == "greedy"
    assert manifest["hyperparameters"]["training_episodes"] == 10_000
    assert manifest["value_iteration_max_sweeps"] == 10_000
    entries = manifest["policies"]
    assert len(entries) == 15
    assert {(row["method"], row["training_seed"]) for row in entries} == {
        (method, seed) for method in METHODS for seed in SEEDS
    }
    assert {path.relative_to(POLICIES_DIR).as_posix() for path in POLICIES_DIR.glob("*/*.json")} == {
        row["model_path"] for row in entries
    }
    planned = [row for row in entries if row["method"] == "value_iteration"]
    assert all(row["training_episodes"] == 0 and row["planning_sweeps"] == 18 for row in planned)
    policies = [load_model(POLICIES_DIR / row["model_path"], rl_config=FROZEN_RL_CONFIG)
                for row in planned]
    assert all(policy == policies[0] for policy in policies)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("seed", SEEDS)
def test_loaded_policy_inference_preserves_parameters_tables_rng_and_artifact(method, seed):
    path = POLICIES_DIR / method / f"seed_{seed}.json"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    model = load_model(path, rl_config=FROZEN_RL_CONFIG)
    selector = FrozenGreedySelector(model)
    known, _ = SnakeEnv().reset()
    unseen = SnakeState(((1, 0), (0, 0)), (2, 2))

    if method == "value_iteration":
        snapshot = deepcopy(model)
        assert known in model and unseen not in model
        before = model[known]
        expected_fallback = Action.STRAIGHT
    else:
        snapshot = deepcopy(vars(model))
        table = model.q_table if method == "q_learning" else model.logits
        assert known in table and unseen not in table
        before = model.greedy_action(known)
        expected_fallback = Action.LEFT

    for _ in range(2):
        assert selector(known) == before
        assert selector(unseen) == expected_fallback
    assert selector.fallback_count == (2 if method == "value_iteration" else 0)
    if method == "value_iteration":
        assert model == snapshot
    else:
        assert model._rng.getstate() == snapshot.pop("_rng").getstate()
        assert {key: value for key, value in vars(model).items() if key != "_rng"} == snapshot
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("defect,pattern", [
    ("missing", "every method and seed"), ("duplicate", "every method and seed"),
    ("tampered", "SHA-256 mismatch"),
])
def test_verifier_rejects_incomplete_duplicate_or_modified_artifacts(tmp_path, defect, pattern):
    root = tmp_path / "policies"
    shutil.copytree(POLICIES_DIR, root)
    path = root / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if defect == "missing":
        manifest["policies"].pop()
    elif defect == "duplicate":
        manifest["policies"].append(manifest["policies"][0])
    else:
        artifact = root / manifest["policies"][0]["model_path"]
        with artifact.open("ab") as file:
            file.write(b" ")
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=pattern):
        verify_manifest(root)


def test_freeze_cli_rejects_overrides_and_existing_output(tmp_path, capsys):
    with pytest.raises(SystemExit, match="2"):
        main(["--mode", "freeze", "--seeds", "45", "46", "47"])
    assert "locked original-game protocol" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="2"):
        main(["--mode", "freeze", "--output-dir", str(tmp_path)])
    assert "output already exists" in capsys.readouterr().err
