# Experiment pipeline

## Audit and original results

The checkout was on `main`, tracking `origin/main`. Four empty package initializers were already deleted in the working tree. The audit preserved them in that state. The original `main.py` was empty and the renderer already exposed the working Pygame CLI. The environment has one approved default start and an external 60-step cap. The initial suite passed 240 tests, with one Pygame dependency deprecation warning.

The tracked training CSVs each contain exactly two data rows, and `training_summary.csv` records two episodes for both learners at seed 42. Q-Learning recorded −20 and −20. REINFORCE recorded −22 and −20. Every one of those episodes ended with zero apples and no win. The existing plotter reads those files and uses their episode indices. Issue #18's documentation calls the checked-in data a plotting sample. Relevant train and plot tests use temporary directories, and `test_integration.py` was a TODO-only file. The two-row input explains the two-point plot. The original generation command and its authoring session were unavailable, so attribution to a particular command or test cannot be established. The tracked evaluation CSV is a separate five-seed, 10,000-episode-per-seed artifact with 100% greedy wins for all three methods and mean rewards of 120, 120 and 119.6 respectively.

A fresh pre-change reference used the original training and greedy evaluation APIs with seeds 42–44, 10,000 episodes per learner and 100 evaluation episodes per seed. Its per-seed logs and evaluation table are under `results/experiments/original/`. The enriched baseline re-ran the same seeds and budgets, reproduced the original greedy results and training interaction counts, and added discounted returns and stochastic REINFORCE evaluation.

Confirmed pipeline defects were repeated total planning time on every residual row, forward-argument filtering that could silently drop options, and state decoding that coerced invalid coordinates. These are addressed in training and model I/O. The original evaluator also described scheduled episodes as held-out and overstated the equivalence of REINFORCE's finite sampled objective with the uncapped planning objective. The environment tests and independent planner regression supplied no evidence requiring changes to gameplay or Value Iteration mathematics.

## Configuration and selection

| Parameter | Original and selected |
|---|---:|
| Gamma | 0.95 |
| Q-Learning alpha | 0.1 |
| Starting epsilon | 1.0 |
| Epsilon decay | 0.9995 |
| Minimum epsilon | 0.05 |
| REINFORCE alpha | 0.01 |
| Value Iteration tolerance | 1e-5 |
| Value Iteration sweep cap | 10,000 |

The Q-Learning search evaluates alpha (0.05, 0.1, 0.2), then epsilon decay (0.999, 0.9995, 0.9998), then minimum epsilon (0.01, 0.05, 0.1). Each stage varies one parameter around the preceding winner. Each distinct configuration is trained once per seed. REINFORCE evaluates vanilla learning rates 0.001, 0.005, 0.01, and 0.02. The candidate score compares higher mean win rate first, higher mean discounted return second, and lower sample standard deviation of win rate third. Exact ties keep the incumbent. The score uses greedy Q-Learning and stochastic REINFORCE on tuning seeds 45–47. Selected parameters are stored in `tuning/selected_config.json`. Benchmark seeds 48–50 are independent of the tuning seeds. The benchmark trains both variants on identical benchmark seeds and includes the historical baseline summary when supplied.

## Responsibilities and outputs

- `configs/settings.py` keeps environment and RL defaults and defines experiment defaults. Hany reviews shared configuration.
- `agents/q_learning.py`, `training/train.py`, `training/model_io.py`, and `main.py` cover Q-Learning diagnostics, training, model persistence, and the GUI entry point. Basmala reviews these and the orchestration.
- `agents/reinforce.py` and `evaluation/evaluate.py` cover REINFORCE diagnostics and evaluation. Jowairya reviews both.
- `agents/value_iteration.py` supplies planning and optimal policies. Hoda reviews the regression evidence and treatment of planner timings and sweep metrics.
- `visualization/plots.py` and `visualization/renderer.py` own charts and playback. Mohamed reviews plotting, smoke labeling, and model path integration.
- `training/experiments.py` orchestrates the existing modules and writes manifests and comparisons. `tests/test_experiments.py` exercises the workflow in temporary directories. `tests/test_model_io.py` covers malformed coordinates.

Each experiment records its mode, seeds, budgets, configuration and platform in `experiment_config.json`. It exports top-level training and evaluation summaries and a Markdown report. Per-seed CSVs and inference models live in `runs/<method>/seed_<seed>/metrics/` and `runs/<method>/seed_<seed>/models/`. The tuning run has one directory per distinct candidate. The benchmark has `baseline/` and `tuned/` variants and a shared `comparison_summary.csv`. Figures land under each dataset's `figures/`. The generated experiment tree is Git-ignored and preserved locally. Model JSON records the actual hyperparameters and budget in metadata and parameters. Inference loads restore policy decisions and parameters. Exact training continuation would require RNG and progress state.

Learning uses sampled, capped episodes and carries parameters and RNG state across resets. Q-Learning bootstraps on truncation. REINFORCE uses finite sampled returns. Value Iteration solves the discounted uncapped model and records sweeps separately, with total planning time covering state enumeration, cache construction, sweeps and policy extraction. Experiments and evaluation run headlessly. Evaluation uses fixed policies and the common approved start schedule. REINFORCE stochastic evaluation has its own seeded RNG. Timings measure wall-clock time, depend on machine load and include diagnostic computation during training. Seed standard deviations use the sample formula. With one deterministic start and three seeds, the measurements describe this board and protocol.

## PowerShell

Run from the repository root. Use a fresh output directory for each new run. The commands below use a new timestamp so they can be repeated without replacing the completed experiments.

```powershell
$run = "results/experiments/repro-$(Get-Date -Format 'yyyyMMdd-HHmmssfff')"
python -m pytest -v
python -m agents.value_iteration
python -m training.experiments --mode smoke --algorithms value_iteration q_learning reinforce --episodes 10 --evaluation-episodes 5 --seeds 42 --output-dir "$run/smoke" --save-models --generate-plots
python -m training.experiments --mode baseline --algorithms value_iteration q_learning reinforce --episodes 10000 --evaluation-episodes 100 --seeds 42 43 44 --progress-every 500 --moving-average 100 --output-dir "$run/baseline" --save-models --generate-plots
python -m training.experiments --mode tune --algorithms q_learning reinforce --episodes 10000 --evaluation-episodes 100 --seeds 45 46 47 --progress-every 500 --output-dir "$run/tuning"
python -m training.experiments --mode benchmark --algorithms value_iteration q_learning reinforce --episodes 10000 --evaluation-episodes 100 --seeds 48 49 50 --config "$run/tuning/selected_config.json" --baseline-dir "$run/baseline" --output-dir "$run/benchmark" --save-models --generate-plots
python -m training.experiments --mode plots --output-dir "$run/benchmark" --moving-average 100
python main.py --experiment-dir "$run/benchmark/tuned" --seed 48
```

To play the models already generated during this audit:

```powershell
python main.py --experiment-dir results/experiments/benchmark/tuned --seed 48
```

The standalone renderer still accepts `--model-dir` for three JSON files in a flat directory. See [the measured comparison](../reports/algorithm_comparison.md).
