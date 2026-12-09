# SNAKE-28 frozen-policy evaluation

The primary run used all 15 policies in the [frozen manifest](../results/robustness/policies/manifest.json). It produced 6,000 episodes across 60 algorithm/seed/condition groups, with 100 episodes per group. Inference was greedy in all four conditions. The evaluator checked the manifest and artifact hashes before and after the run and compared every model's in-memory parameters, tables, and RNG state before and after inference.

Episode IDs are one-based. The evaluation seed is `100000 + episode_id - 1`. Every algorithm, training seed, and condition receives the same episode-indexed sequence. The zero-based start ID is `(episode_id - 1) % number_of_starts`. Each alternative start occurs exactly 25 times per primary group. The environment resets its action RNG per episode independently of the policy and training RNGs. In the noisy condition, algorithms receive the same sequence of noise draws for the steps they take. Executed actions can still differ because the requested actions differ.

The CSV records undiscounted episode reward. `unseen_state_count` counts every decision state absent from the frozen table, including repeated visits. `fallback_count` counts Value Iteration decisions that use STRAIGHT because of a missing state. Q-Learning and REINFORCE keep their existing read-only tie behavior and add only to the unseen-state count. `action_noise_count` counts steps where executed and requested actions differ. Action IDs are 0 for LEFT, 1 for STRAIGHT, and 2 for RIGHT.

## Outputs

- [Episode CSV](../results/robustness/evaluation/evaluation_episodes.csv)
- [Run configuration and manifest reference](../results/robustness/evaluation/evaluation_config.json)
- [Failure traces](../results/robustness/evaluation/failure_traces.jsonl.gz), gzip-compressed JSON Lines with one complete trace per failed episode

All 1,419 failure traces were replayed from their recorded seeds and requested actions before export. Two examples:

| Policy and episode | Condition | Replay result |
|---|---|---|
| Q-Learning, training seed 51, episode 2, evaluation seed 100001 | `starting_states`, start ID 1 | The missing-state tie rule requested LEFT. The snake hit the wall on step 1 and returned −20. |
| Value Iteration, training seed 51, episode 1, evaluation seed 100000 | `transition_dynamics`, start ID 0 | The snake collected two apples. On step 12 it requested RIGHT, noise executed LEFT, and it hit the wall. Total reward was −9. |

## Reproduction

Run from the repository root. Each command requires a fresh output directory.

```powershell
.\.venv\Scripts\python.exe -m evaluation.robustness --smoke --output-dir results/robustness/smoke
.\.venv\Scripts\python.exe -m evaluation.robustness --output-dir results/robustness/evaluation
.\.venv\Scripts\python.exe -m pytest -v --basetemp=".venv/pytest-temp" tests/test_robustness_evaluation.py tests/test_evaluate.py tests/test_frozen_policies.py
.\.venv\Scripts\python.exe -m pytest -v --basetemp=".venv/pytest-temp"
```

Use `--output-dir results/robustness/evaluation-replay` to reproduce the primary run alongside the saved outputs. To replay the two cases above:

```powershell
@'
import gzip
import json
from evaluation.robustness import OUTPUT_DIR, TRACES_FILE, replay_failure

cases = {("q_learning", "starting_states", 2), ("value_iteration", "transition_dynamics", 1)}
with gzip.open(OUTPUT_DIR / TRACES_FILE, "rt", encoding="utf-8") as traces:
    for line in traces:
        record = json.loads(line)
        episode = record["episode"]
        key = episode["algorithm"], episode["condition"], episode["episode_id"]
        if episode["training_seed"] == 51 and key in cases:
            print(key, replay_failure(record)["termination_reason"])
'@ | .\.venv\Scripts\python.exe -
```
