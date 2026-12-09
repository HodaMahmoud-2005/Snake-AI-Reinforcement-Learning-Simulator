# AIE322 optional bonus · Held-out robustness

## (a) Objective and environment shifts

We measured how policies trained or planned on the original Snake game perform when the start state, action execution, or food reward changes. Each variant changes one factor. The policies were frozen before any variant evaluation.

The original game uses a 5×5 grid, obstacles at `(1, 1)` and `(3, 3)`, and a two-cell snake with head `(1, 2)`, tail `(0, 2)`, and heading RIGHT. Preferred food cells are `(3, 0)`, `(4, 2)`, and `(0, 4)`, with a row-major first-free-cell fallback. Actions are relative LEFT, STRAIGHT, and RIGHT. Collecting three apples wins. Collisions end the episode, and surviving without a win after 60 steps truncates it without an extra penalty. Movement without growth pays −1, a collision pays −20, and an apple pays +10. The third apple also earns a +100 win bonus, for +110 on the winning step.

| Condition | Change from original |
| --- | --- |
| Original | Fixed original start, deterministic action execution and original rewards |
| Starting states | Four alternative head/tail pairs and headings, cycled in the order below |
| Action noise | Each live step executes the requested action with probability 0.90 or either alternative with probability 0.05 each |
| Reduced food reward | Apple reward decreases from +10 to +5. The win bonus remains +100, so the third apple pays +105 in total |

| Start ID | Head | Tail | Heading | Shortest valid win |
| ---: | --- | --- | --- | ---: |
| 0 | `(1, 0)` | `(0, 0)` | RIGHT | 11 steps |
| 1 | `(4, 1)` | `(4, 0)` | DOWN | 11 steps |
| 2 | `(2, 4)` | `(3, 4)` | LEFT | 14 steps |
| 3 | `(0, 2)` | `(0, 3)` | UP | 14 steps |

Start validation checked body geometry, obstacle clearance, food placement, and reachability with the shared deterministic transition rules. All four alternatives start with food at `(3, 0)`. See the [variant specification](robustness_variants.md).

## (b) Frozen policies and evaluation

The 15 checkpoints cover Value Iteration, Q-Learning, and tabular REINFORCE at training seeds 51, 52, 53, 54, and 55. Baseline, tuning, and benchmark used separate earlier seed sets. All new training and planning used the original game. Each method used discount factor 0.95.

| Method | Locked training or planning settings |
| --- | --- |
| Value Iteration | Zero gameplay episodes, tolerance 0.00001, cap of 10,000 Bellman sweeps. Each run converged in 18 sweeps. |
| Q-Learning | 10,000 episodes per seed, learning rate 0.1, initial epsilon 1.0, decay 0.9995, minimum epsilon 0.05 |
| REINFORCE | 10,000 episodes per seed, learning rate 0.01, tabular softmax with initial logits of 0 |

Every one of the 60 method/seed/condition groups ran 100 greedy episodes. The 6,000 episodes used evaluation seeds 100000–100099, one per episode ID, independently of the training RNG. The same evaluation seeds and start indices were shared across methods and training seeds. The alternate-start condition cycled through IDs 0–3, giving each start 25 episodes per group. Action noise independently reseeded its live-action generator at each episode reset. The action-noise settings never entered the planning model.

Inference made no policy updates, exploratory actions, or new plans. Exact greedy ties favor LEFT, then STRAIGHT, then RIGHT. At an unseen state, Q-Learning reads zero Q-values and REINFORCE reads equal initial logits, so both take LEFT. Value Iteration uses the fixed STRAIGHT fallback. Unseen-state visits and planner fallbacks are counted separately. Checkpoint SHA-256 hashes, model tables, parameters, and policy RNG states matched before and after evaluation. See the [policy manifest](../results/robustness/policies/manifest.json) and [evaluation configuration](../results/robustness/evaluation/evaluation_config.json).

## (c) Results and ranking

Each row contains 500 episodes across five training seeds. Entries are means ± one sample standard deviation across seed means. Return is the undiscounted sum of episode rewards. Success is the fraction of episodes that collect three apples. A change subtracts the original result for the same method and seed, then averages those paired differences. Success changes are in percentage points (pp).

| Algorithm | Condition | Return ± SD | Success ± SD | Return change ± SD | Success change ± SD (pp) |
| --- | --- | ---: | ---: | ---: | ---: |
| Value Iteration | Original | 120.00 ± 0.00 | 100.00% ± 0.00 pp | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Value Iteration | Starting states | 120.00 ± 0.00 | 100.00% ± 0.00 pp | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Value Iteration | Action noise | 39.41 ± 0.00 | 40.00% ± 0.00 pp | −80.59 ± 0.00 | −60.00 ± 0.00 |
| Value Iteration | Reduced food reward | 105.00 ± 0.00 | 100.00% ± 0.00 pp | −15.00 ± 0.00 | 0.00 ± 0.00 |
| Q-Learning | Original | 120.00 ± 0.00 | 100.00% ± 0.00 pp | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Q-Learning | Starting states | 84.90 ± 0.22 | 75.00% ± 0.00 pp | −35.10 ± 0.22 | −25.00 ± 0.00 |
| Q-Learning | Action noise | 44.40 ± 3.60 | 43.60% ± 3.29 pp | −75.60 ± 3.60 | −56.40 ± 3.29 |
| Q-Learning | Reduced food reward | 105.00 ± 0.00 | 100.00% ± 0.00 pp | −15.00 ± 0.00 | 0.00 ± 0.00 |
| REINFORCE | Original | 119.60 ± 0.89 | 100.00% ± 0.00 pp | 0.00 ± 0.00 | 0.00 ± 0.00 |
| REINFORCE | Starting states | 21.30 ± 15.21 | 30.00% ± 11.18 pp | −98.30 ± 14.99 | −70.00 ± 11.18 |
| REINFORCE | Action noise | 21.51 ± 6.70 | 27.60% ± 4.77 pp | −98.09 ± 6.28 | −72.40 ± 4.77 |
| REINFORCE | Reduced food reward | 104.60 ± 0.89 | 100.00% ± 0.00 pp | −15.00 ± 0.00 | 0.00 ± 0.00 |

![Mean undiscounted return with seed SD](../results/robustness/figures/mean_return.png)

![Success rate with seed SD](../results/robustness/figures/success_rate.png)

![Paired return changes with seed SD](../results/robustness/figures/return_change.png)

![Paired success-rate changes with seed SD](../results/robustness/figures/success_change.png)

Rank methods by observed success within each condition and show observed return separately. Here, `>` means a higher measured mean and `=` means a tie.

| Condition | Success ranking | Return ranking |
| --- | --- | --- |
| Original | Value Iteration = Q-Learning = REINFORCE | Value Iteration = Q-Learning > REINFORCE |
| Starting states | Value Iteration > Q-Learning > REINFORCE | Value Iteration > Q-Learning > REINFORCE |
| Action noise | Q-Learning > Value Iteration > REINFORCE | Q-Learning > Value Iteration > REINFORCE |
| Reduced food reward | Value Iteration = Q-Learning = REINFORCE | Value Iteration = Q-Learning > REINFORCE |

For robustness across shifts, use the equally weighted mean of each variant's success rate divided by that method's original success rate. All methods started at 100%, so this measures observed retention on a common scale. Value Iteration retained **80.00%**, Q-Learning **72.87%**, and REINFORCE **52.53%**. Value Iteration ranks highest under this criterion and also when averaging only start and action shifts (70.00%, 59.30%, and 28.80%, respectively). Its advantage comes from retaining 100% success on the four alternate starts. Original-game success alone leaves all three methods tied.

The start shift exposed differences in state coverage and default actions. Value Iteration used its fallback on 1.92% of decisions and still won every episode. Q-Learning and REINFORCE encountered unseen states on 2.48% and 7.75% of decisions, with collision rates of 25% and 70%. Under action noise the ranking flipped at the top. Q-Learning averaged 2.08 apples and collided in 56.40% of episodes, compared with Value Iteration's 1.97 apples and 60.00% collision rate. These diagnostics describe the observed outcomes. They do not isolate a causal advantage of Q-Learning or establish a statistically reliable lead from a 3.60 pp gap.

Under reduced food reward, each method still averaged three apples, with the same mean episode length and 100% success. The −15 return change per method follows directly from collecting three apples worth five fewer points each. See the [full diagnostic tables](../results/robustness/comparison_report.md), [per-seed CSV](../results/robustness/metrics_by_seed.csv), and [comparison CSV](../results/robustness/comparison_summary.csv).

## (d) Two replayed failure cases

**Q-Learning, starting states.** Training seed 51, evaluation seed 100001, episode 2, start ID 1. The initial body was `[(4, 1), (4, 0)]`, heading DOWN, with food at `(3, 0)`. The state was unseen, so equal zero Q-values resolved to LEFT. Requested LEFT and executed LEFT point east from the current heading. The attempted head cell was `(5, 1)`, outside the grid. The episode ended in a wall collision on step 1, with zero apples and return −20. The failure occurs despite a validated 11-step route from this start.

**Value Iteration, action noise.** Training seed 51, evaluation seed 100000, episode 1, start ID 0. The initial body was `[(1, 2), (0, 2)]`, heading RIGHT, with food at `(3, 0)`. At step 7, noise changed requested STRAIGHT to executed RIGHT. At step 12, the head was at `(4, 4)`, heading DOWN, with food at `(0, 4)`. Noise changed requested RIGHT to executed LEFT, taking the head east toward `(5, 4)` and causing a wall collision. The episode collected two apples, returned −9, and had zero unseen states or fallbacks. This failure was an action execution error on a known state.

Both cases were replayed from the [1,419 recorded failure traces](../results/robustness/evaluation/failure_traces.jsonl.gz). The [trace replay command](robustness_evaluation.md#reproduction) selects both cases by method, condition, training seed, and episode ID.

## (e) Limitations and reproducibility

- The deterministic baseline repeats one start trajectory for each fixed greedy policy. Its 100 episodes per seed measure that trajectory repeatedly.
- Value Iteration is deterministic and produced identical policies in all five planning runs. Under the shared action-noise seeds its zero across-seed SD means those policies reproduced the same outcomes. Individual noisy episodes still vary.
- Tabular state coverage and the fixed fallback or tie-break influence performance on new states. These results apply to this board, these starts, this noise rate, and the specified inference rules. They do not establish improved generalization.
- Reward scales differ in the reward variant, so use apples, success, episode length, and collision rates alongside return.
- The five training seeds and 100 shared evaluation seeds provide a finite sample. Error bars describe between-training-seed variation and do not measure uncertainty across boards or independently sampled evaluation schedules.

### Commands

Run from the repository root in PowerShell. Use Python 3.12.5 and the pinned [requirements](../requirements.txt). The setup block creates a virtual environment when absent. The run block writes to a fresh directory under `.venv` so it preserves the submitted artifacts.

```powershell
if (-not (Test-Path .\.venv\Scripts\python.exe)) { py -3.12 -m venv .venv }
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check

$repro = Join-Path '.venv' ('snake-30-' + [guid]::NewGuid().ToString('N'))
.\.venv\Scripts\python.exe -m training.experiments --mode freeze --output-dir "$repro/policies"
.\.venv\Scripts\python.exe -m evaluation.robustness --policy-dir "$repro/policies" --output-dir "$repro/evaluation"
.\.venv\Scripts\python.exe -m evaluation.robustness_metrics --input "$repro/evaluation/evaluation_episodes.csv" --output-dir "$repro"

.\.venv\Scripts\python.exe -m pytest -v --basetemp=".venv/pytest-temp" tests/test_robustness_variants.py tests/test_frozen_policies.py tests/test_robustness_evaluation.py tests/test_robustness_metrics.py
.\.venv\Scripts\python.exe -m pytest -v --basetemp=".venv/pytest-temp"
```

To check the reproduced artifacts in the same PowerShell session:

```powershell
@'
import csv
import sys
from pathlib import Path
from training.freeze_policies import verify_manifest

expected, reproduced = Path("results/robustness"), Path(sys.argv[1])
assert verify_manifest(expected / "policies") == verify_manifest(reproduced / "policies")
print("15 policy checksums match")
for name in (
    "evaluation/evaluation_config.json",
    "evaluation/evaluation_episodes.csv",
    "evaluation/failure_traces.jsonl.gz",
    "metrics_by_seed.csv", "comparison_summary.csv", "comparison_report.md",
    "figures/mean_return.png", "figures/success_rate.png",
    "figures/return_change.png", "figures/success_change.png",
):
    assert (expected / name).read_bytes() == (reproduced / name).read_bytes(), name
    print("Matches:", name)
with (reproduced / "evaluation/evaluation_episodes.csv").open(newline="") as file:
    assert sum(1 for _ in csv.DictReader(file)) == 6000
print("Verified reproduction in", reproduced)
'@ | .\.venv\Scripts\python.exe - "$repro"
```

The source data are the [primary episode CSV](../results/robustness/evaluation/evaluation_episodes.csv), [evaluation configuration](../results/robustness/evaluation/evaluation_config.json), and [frozen manifest](../results/robustness/policies/manifest.json). Use the output under `evaluation/` for the report. The smoke and replay runs are separate checks.

## Unified CLI and Pygame demonstration

The demo opens the robustness interface in the **Original** control condition and uses the verified frozen-policy manifest. Both launch commands below open the same interface. The `train` and `evaluate` commands continue to use the original game.

```powershell
.\.venv\Scripts\python.exe main.py demo
.\.venv\Scripts\python.exe main.py demo --robustness
.\.venv\Scripts\python.exe main.py demo --variant transition_dynamics --seed 51 --demo-seed 100000 --policy-dir results/robustness/policies
```

Select **Original**, **Starting States**, **Action Noise**, or **Food Reward** at the top of the window, then choose a frozen training seed from the manifest. The three algorithm buttons also respond to **1–3**. **Start** loads the selected policy. **Pause** or **Space** pauses playback without advancing the environment RNG. **Start** or **Space** resumes. **Reset** or **R** returns to Ready with cleared counters and the same demo RNG seed. In Starting States, entering the condition loads ID 0 immediately. **Reset**, **R**, and **Next Start State** each advance through IDs 0–3 and wrap back to 0. Seed and method selection restart playback at the current start. The other conditions keep the original start on every reset. **Esc** quits.

The demo uses greedy checkpoints from `results/robustness/policies/manifest.json`; `--policy-dir` selects a different verified frozen manifest directory. `--seed` selects the training seed (51 by default), and `--demo-seed` controls the environment RNG (100000 by default). At unseen states the frozen Value Iteration policy takes STRAIGHT and counts a fallback. Q-Learning and REINFORCE retain their LEFT tie-break without inserting table entries. The panel shows requested and executed actions in Action Noise and active reward values in Food Reward. Legacy demo arguments `--model-dir` and `--experiment-dir` produce an error with the supported launch command. A missing, incompatible, or modified frozen artifact shows **Model unavailable**. Restore the file and retry; the demo does not write models or evaluation results.

The live policy inspector shows the verified loaded seed, checkpoint filename, and shortened SHA-256. Its current-state preview highlights the greedy action and shows Q-values or REINFORCE probabilities where applicable. Requested and executed actions refer to the last step. Inspecting a state consumes no RNG draws and does not add to the unseen-state or fallback counters. See the [frozen-policy seed audit](frozen_policy_audit.md) for measured agreement and differences.

This earlier Windows SDL capture shows the action-noise readout before the mode buttons were removed. At step 7, the seed-51 Value Iteration policy requested STRAIGHT and the seeded environment executed RIGHT. This is a single playback example.

![Paused bonus demo with a recorded action mismatch](images/issue-31-robustness-demo.png)

The unified evaluation command uses the same runner as `python -m evaluation.robustness`. A smoke run evaluates four episodes per group. The full protocol evaluates 100 episodes per group, or 6,000 total. Use fresh output directories for both so the official `results/robustness/evaluation` remains available for the report.

```powershell
.\.venv\Scripts\python.exe main.py robustness --smoke --policy-dir results/robustness/policies --output-dir results/robustness/demo_cli_smoke
.\.venv\Scripts\python.exe main.py robustness --policy-dir results/robustness/policies --output-dir results/robustness/demo_cli_full
.\.venv\Scripts\python.exe -m pytest -v --basetemp=".venv/pytest-temp" tests/test_integration.py tests/test_game_ui.py tests/test_robustness_evaluation.py tests/test_robustness_variants.py
.\.venv\Scripts\python.exe -m pytest -v --basetemp=".venv/pytest-temp"
```
