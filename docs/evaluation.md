# Unified Evaluation Framework (SNAKE-22)

Code: `evaluation/evaluate.py` · Tests: `tests/test_evaluate.py` · Output: `results/metrics/`

Run: `python -m evaluation.evaluate` (5 runs x 100 greedy episodes per method; training seeds 42..46).
Tests: `python -m pytest tests/test_evaluate.py -v`

## Protocol
- Same rules, rewards, start-state schedule (`episode % len(start_states)`) and hyperparameters (`configs/settings.py`) for all methods.
- Each run trains via `training.train.run_training`, saves and reloads through `training.model_io`; the loaded model is evaluated.
- Greedy only: no learning, no epsilon, no sampling. Exact ties -> first of LEFT, STRAIGHT, RIGHT.
- The environment and greedy policies are deterministic, so with the single default start state the 100 episodes of a run are identical. Variability is measured across runs. Value Iteration ignores the seed, so its runs are identical (std 0).

## Metrics
Per run: mean total reward, win rate, mean apples, mean steps of winning episodes, training/planning time. Across runs: mean and sample std (n-1). Runs without a win give `N/A` for winning steps.

## Outputs
`evaluation_episodes.csv` (raw), `evaluation_runs.csv` (per run), `evaluation_summary.csv` (per method, incl. actual run/episode/training counts).

## Planning vs sampled learning, and the time limit
Value Iteration uses the full transition model and zero gameplay episodes (time = total planning time). Q-Learning/REINFORCE learn from sampled episodes only. Times are not equal-work. VI solves the uncapped MDP; evaluation applies the 60-step truncation (no penalty) to every method.

## Experiment evaluation

The unified experiment runner evaluates Value Iteration and Q-Learning greedily, and records separate greedy and stochastic REINFORCE rows. Stochastic evaluation draws from the fixed Softmax distribution with its own seeded generator. All three reuse the approved start schedule, currently one deterministic state. Across-seed variability describes independent training runs. Success, full and discounted rewards, apples, steps, collisions, truncations, runtime and environment interactions are recorded. Value Iteration plans on the uncapped model while REINFORCE updates from finite sampled episodes. The legacy evaluation CLI retains its greedy protocol. See [Experiment pipeline](experiment_pipeline.md).
