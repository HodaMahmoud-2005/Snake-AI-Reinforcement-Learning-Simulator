# My starving snake

AIE322 Advanced Machine Learning project at Alamein International University. Three reinforcement-learning methods play the same Snake game: **Value Iteration**, **Q-Learning**, and **REINFORCE**. The repository includes a deterministic game, headless training and evaluation, reproducible experiments, a Pygame policy demo, and a bonus study of how frozen policies respond to changes in the environment.

| I want to… | Start here |
| --- | --- |
| Watch a trained policy play | [Launch the demo](#launch-the-demo) |
| Train all three methods and inspect their outputs | [Train and evaluate](#train-and-evaluate) |
| Recreate report figures | [Generate figures](#generate-figures) |
| Understand the experimental results | [What the experiments found](#what-the-experiments-found) |
| Run the checks | [Tests and troubleshooting](#tests-and-troubleshooting) |

## Setup on Windows

Open PowerShell in the repository root. Windows and Python 3.13.0 were used for the verification run described below. The application dependencies include Pygame for the desktop demo, Matplotlib, NumPy and Pillow for plots and their checks, and pytest for the test suite. Install the pinned dependencies before running in a fresh environment.

```powershell
git clone https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator.git
Set-Location Snake-AI-Reinforcement-Learning-Simulator
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The examples below use `python`. Activate the virtual environment with `.\.venv\Scripts\Activate.ps1`, or substitute `.\.venv\Scripts\python.exe` for `python` in every command. The executable form also works when PowerShell blocks activation scripts. The commands were exercised using the available Windows environment. A separate check of the pinned installation was blocked by DNS resolution for the Python package download host, so a clean install could not be independently verified during this run.

## Launch the demo

```powershell
python main.py demo
python main.py demo --variant transition_dynamics --seed 51 --demo-seed 100000
```

Both commands use the checked-in [frozen-policy manifest](results/robustness/policies/manifest.json). No training is needed to open the demo. The first command opens **Original** by default. The second opens **Action Noise** with a specific checkpoint and environment seed. `python main.py demo --help` lists additional options, including `--policy-dir` for a different verified manifest directory, `--fps` (default 60), and `--steps-per-second` (default 5). The policy seed chooses a trained checkpoint. The demo seed controls environment randomness during playback.

- Choose **Value Iteration**, **Q-Learning**, or **REINFORCE** using the buttons or keys **1–3**. Choose a checkpoint seed and an environment condition.
- Use **Start** to load and play the policy, **Pause** to hold the current state, and **Space** to start, pause, or resume. Use **Reset** or **R** to clear the counters. In **Starting States**, reset also cycles through the four alternate starts. Press **Esc** to quit.
- The stats panel shows score, apples, last and cumulative reward, steps, and status. The policy inspector shows the loaded checkpoint and its greedy action. Action Noise also shows the last requested and executed actions.
- The board and statistics reflect the live environment. Playback reads saved policies without updating their parameters. See the [current controls and demo examples](docs/robustness.md#unified-cli-and-pygame-demonstration).

## Game rules and environment

The original board is **5 × 5**. Coordinates are zero-based `(x, y)` with the origin in the top-left. The snake starts with head `(1, 2)`, tail `(0, 2)`, and a rightward heading. Obstacles occupy `(1, 1)` and `(3, 3)`. Preferred food cells are `(3, 0)`, `(4, 2)`, and `(0, 4)`. If a preferred cell is unavailable, placement chooses the first free cell in row-major order.

The state stores the ordered body and active food. Body geometry determines the heading, and body length determines apples collected. Actions are relative turns `LEFT=0`, `STRAIGHT=1`, and `RIGHT=2`. The head advances one cell each step. The body grows when food is collected, and ordinary moves release the tail cell. Hitting a wall, obstacle, or body segment ends the episode.

| Event | Reward |
| --- | ---: |
| Ordinary move | −1 |
| First or second apple | +10 |
| Third apple and win | +110 |
| Collision | −20 |
| Reaching 60 steps without a terminal event | Last transition reward, with no extra penalty |

A win or collision is a true terminal event. The live 60-step limit is a truncation. The original transition model is deterministic. The [environment design](docs/deterministic_transition.md), [rules](docs/environment_rules.md) and [diagrams](docs/environment_diagrams.md) explain edge cases.

![Original board and its fixed obstacles](results/figures/environment_map.png)

## Learning methods and configuration

| Method | How it works | Main defaults |
| --- | --- | --- |
| [Value Iteration](docs/value_iteration.md) | Enumerates reachable states, builds a transition model, applies synchronous Bellman sweeps, and chooses greedy actions from the converged values. | Discount 0.95, tolerance 1e−5, 10,000-sweep experiment cap |
| [Q-Learning](docs/q_learning.md) | Learns a Q-table using epsilon-greedy interaction and a one-step temporal-difference update. It bootstraps through a time-limit truncation. | Discount 0.95, learning rate 0.1, epsilon 1.0 → 0.05 with decay 0.9995 |
| [REINFORCE](docs/reinforce.md) | Samples trajectories from a tabular softmax policy, computes discounted reward-to-go, and updates logits by policy gradient after each episode. | Discount 0.95, learning rate 0.01 |

The sampled learners default to 10,000 training episodes. Value Iteration has access to the transition model and plans without gameplay training episodes. Its planning model excludes the live rollout cap. REINFORCE uses returns from the recorded trajectory, including a finite sampled return when a rollout truncates. Shared defaults live in [`configs/settings.py`](configs/settings.py), and bonus variants live in [`configs/robustness.py`](configs/robustness.py).

## Train and evaluate

Run from the repository root. The timestamped directory keeps new models and CSVs separate from the results shipped with the project.

```powershell
$run = Join-Path $env:TEMP ('snake-repro-' + (Get-Date -Format 'yyyyMMdd-HHmmssfff'))
python main.py train --algorithm value_iteration --max-iterations 10000 --seed 42 --model-dir "$run/models" --metrics-dir "$run/training"
python main.py train --algorithm q_learning --episodes 10000 --seed 42 --model-dir "$run/models" --metrics-dir "$run/training"
python main.py train --algorithm reinforce --episodes 10000 --seed 42 --model-dir "$run/models" --metrics-dir "$run/training"
python main.py evaluate --algorithm q_learning --model-dir "$run/models" --episodes 100 --seed 42 --output-dir "$run/evaluation"
```

- `train` writes one versioned JSON artifact per method and emits the learner episode metrics or planner residuals, along with a training summary. Omitting the directory options uses `models/` and `results/metrics/`.
- `evaluate` takes an algorithm and its saved artifact, resolved from `--model-dir` or supplied with `--model`. It keeps the policy fixed and writes episode, run, and summary CSVs. Use separate output directories when evaluating different runs. The [evaluation protocol](docs/evaluation.md) explains the policy and aggregation rules.
- The JSON format records policy entries, parameters, configuration, and metadata. It supports inference. Exact restart of a partially completed training run would also require saving the training RNG and progress state.
- `models/` at the repository root is ignored. Published experiment and frozen checkpoints are tracked under `results/`. The GUI's manifest-based playback uses the frozen checkpoint set.

For a multi-seed workflow use `python -m training.experiments --help`. That module runs `smoke`, `baseline`, `tune`, `benchmark`, `plots`, and `freeze`. The [experiment pipeline](reports/experiment_pipeline.md) records the original experiment budgets, seed partitions, output layout, and benchmark commands. Use the current demo commands above when reproducing the GUI.

## Generate figures

After running the three training commands above in the same PowerShell session:

```powershell
python -m visualization.plots --metrics-dir "$run/training" --output-dir "$run/learning-figures" --window 100
python -m visualization.plots --evaluation-summary results/experiments/benchmark/baseline/evaluation_summary.csv --output-dir "$run/comparison-figures"
```

The first command plots episode return, win rate, and mean apples with a trailing average of up to 100 episodes. It plots Value Iteration's maximum Bellman value change separately by sweep without smoothing. Use `--window 1` for raw episode values. The second command renders comparison figures from the tracked benchmark summary, including steps to win and wall-clock training or planning time. [Training figure guide](docs/issue-18-learning-curves.md) · [Measured comparisons](reports/algorithm_comparison.md)

The historic two-episode sample logs contain zero wins and zero apples. Use the longer training run above or the [published baseline figures](results/experiments/baseline/figures/) to examine training trends.

## Evaluate robustness

This optional study freezes all three methods on the original game and evaluates the same checkpoints under isolated changes. The four conditions are the original game, four alternate starts, 10% action substitution, and food reward reduced from +10 to +5 with the +100 win bonus retained. See the [variant specification](docs/robustness_variants.md).

```powershell
$bonus = Join-Path $env:TEMP ('snake-robustness-' + (Get-Date -Format 'yyyyMMdd-HHmmssfff'))
python main.py robustness --smoke --output-dir "$bonus/smoke"
python main.py robustness --output-dir "$bonus/evaluation"
python -m evaluation.robustness_metrics --input "$bonus/evaluation/evaluation_episodes.csv" --output-dir "$bonus/analysis"
```

The smoke run checks 240 episodes. The full protocol evaluates 6,000 episodes across three methods, five frozen seeds, four conditions, and 100 episodes per group. The metrics command requires the full protocol. To chart the published results without a new evaluation, pass `results/robustness/evaluation/evaluation_episodes.csv` as the input. See the [frozen policy protocol](docs/frozen_policies.md), [evaluation and trace replay](docs/robustness_evaluation.md), and [bonus study](docs/robustness.md).

## What the experiments found

On the original benchmark with training seeds 48–50, all three greedy policies won every rollout. Value Iteration and Q-Learning averaged 120 reward and 13 winning steps. REINFORCE averaged 119.33 reward and 13.67 winning steps. Each method collected three apples per episode. Greedy rollouts on the original board repeat for a fixed policy. The independent training seed is the unit used for across-run variability. [Benchmark CSV](results/experiments/benchmark/baseline/evaluation_summary.csv)

In the separately seeded robustness study, alternate-start win rates were 100% for Value Iteration, 75% for Q-Learning, and 30% for REINFORCE. Under action noise the rates were 40%, 43.6%, and 27.6%, respectively. These shifts show how performance depends on the environment. The 5 × 5 board, tabular representation, and small seed counts bound the conclusions. [Robustness results](docs/robustness.md#c-results-and-ranking)

## Repository map

| Location | Purpose |
| --- | --- |
| [`main.py`](main.py) | Unified `train`, `evaluate`, `robustness`, and `demo` commands |
| [`configs/`](configs/) and [`environment/`](environment/) | Game and learning defaults, variant configurations, state, transitions, and live environment |
| [`agents/`](agents/) | Three from-scratch implementations |
| [`training/`](training/) | Training API, model serialization, experiment pipeline, and frozen policy export |
| [`evaluation/`](evaluation/) | Fixed-policy evaluation, robustness scoring, and failure-trace replay |
| [`visualization/`](visualization/) and [`assets/`](assets/) | Pygame, branded artwork and licensed font, plots, and environment diagrams |
| [`tests/`](tests/) | Algorithm, environment, model, CLI, evaluation, plot, and UI checks |
| [`results/`](results/) | Published experiment tables, figures, diagnostics, and frozen policies |
| [`docs/`](docs/) and [`reports/`](reports/) | Technical documentation, evidence, and experiment reports |

## Tests and troubleshooting

```powershell
python -B -m pytest -q -p no:cacheprovider --basetemp .pytest_tmp_new
```

A short test output path helps avoid Windows path-length errors in nested tuning experiments. Use a dedicated directory for `--basetemp` because pytest replaces that directory. If plotting reports an image replacement error, close the image viewer or choose a fresh `--output-dir`. If the demo reports **Model unavailable**, check the selected manifest, checkpoint files, and expected hashes. For script and argument errors, use `python main.py --help` or the subcommand's `--help`.

## Team and further reading

| Member | Work evidenced in the repository |
| --- | --- |
| Hany | Shared environment and deterministic transitions, rules and verification. [Environment tests and diagrams](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/commit/4aab0e4) |
| Hoda | Value Iteration and the experiment and robustness integration. [Planning implementation](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/commit/1b52830) · [Robustness integration](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/pull/49) |
| Basmala | Q-Learning, training, model serialization, and CLI integration. [Training and Q-Learning](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/pull/36) · [Unified CLI](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/pull/42) |
| Jowairya | REINFORCE, trajectory handling, and evaluation. [REINFORCE](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/pull/34) · [Evaluation](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/pull/37) |
| Mohamed | Training and algorithm-comparison plots, Pygame demo and branding, README, and final report. [Curves](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/pull/38) · [Demo](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/pull/39) · [Comparison evidence](reports/algorithm_comparison.md#snake-19-report-figures) |

Read the [complete study guide](docs/COMPLETE_PROJECT_GUIDE_EN.md), the [experiment reports](reports/), and the [contribution evidence](docs/contribution_log.md). The [final report issue](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/issues/25) tracks `docs/final_report.md` and submission readiness.
