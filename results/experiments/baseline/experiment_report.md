# Baseline experiment

Training seeds [42, 43, 44]. Evaluation uses the approved deterministic start schedule.

| Method | Mode | Win rate | Mean reward | Discounted return |
|---|---|---:|---:|---:|
| value_iteration | greedy | 100.0% | 120.00 | 67.76 |
| q_learning | greedy | 100.0% | 120.00 | 67.76 |
| reinforce | greedy | 100.0% | 120.00 | 67.76 |
| reinforce | stochastic | 99.7% | 119.58 | 67.53 |
