# SNAKE-27 frozen policies

The [policy manifest](../results/robustness/policies/manifest.json) covers Value Iteration, Q-Learning, and tabular REINFORCE for seeds 51–55. Each of the 15 runs used the original game and reward schedule. The committed baseline used seeds 42–44, tuning used 45–47, and the paired benchmark used 48–50. This package uses fresh runs for the entire method/seed grid.

The locked configuration uses the same parameters as the original defaults and the selected benchmark configuration. Q-Learning and REINFORCE used 10,000 episodes from the original start. Both use gamma 0.95. Q-Learning uses alpha 0.1, initial epsilon 1.0, decay 0.9995, and minimum epsilon 0.05. REINFORCE uses alpha 0.01. Value Iteration used gamma 0.95, tolerance 0.00001, and a cap of 10,000 Bellman sweeps with zero gameplay episodes. Each of its five planning runs converged in 18 sweeps. Value Iteration is deterministic and ignores the recorded seed, so all five runs produced identical policy dictionaries. The files contain distinct seed metadata.

The experiment CLI uses the shared trainer and inference serializers. It saves the complete policy dictionary, Q-table, or logits for each run and checks the persisted values against the in-memory policy after reloading. The manifest records the original game and rewards, hyperparameters, per-policy training budget and mode, model paths relative to the manifest, and SHA-256 hashes of the files. The CLI publishes the verified set together and rejects an existing output directory.

## Frozen inference protocol

Use greedy actions for all three methods, following [SNAKE-22](evaluation.md). This package has no stochastic REINFORCE condition. The shared greedy methods choose the first action in LEFT, STRAIGHT, RIGHT order on ties and use no sampling or exploration.

Create a `FrozenGreedySelector` around each loaded model. On a missing Value Iteration state, it takes STRAIGHT and increments `fallback_count` once per action selection. Read the count from the selector for the interval being measured. Q-Learning reads zero Q-values for missing states and REINFORCE reads equal initial logits. Both choose LEFT by the existing tie rule. Inference does not insert states, update parameters, or re-plan. This protocol was fixed before any held-out rollout.

## Reproduce and verify

From the repository root on Windows with the existing virtual environment:

```powershell
.\.venv\Scripts\python.exe -m training.experiments --mode freeze --output-dir results/robustness/reproduced-policies
.\.venv\Scripts\python.exe -c "from training.freeze_policies import verify_manifest; print(len(verify_manifest('results/robustness/reproduced-policies')['policies']))"
.\.venv\Scripts\python.exe -m pytest -v --basetemp=".venv/pytest-temp" tests/test_frozen_policies.py
.\.venv\Scripts\python.exe -m pytest -v --basetemp=".venv/pytest-temp"
```

The artifact files are inference snapshots. The checksums verify the specific frozen files. Held-out evaluation and reporting belong to later issues.
