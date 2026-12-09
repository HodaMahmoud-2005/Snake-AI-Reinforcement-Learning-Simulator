# Snake algorithm comparison

## Protocol and original artifacts

Each learning run used 10,000 training episodes. Evaluation used 100 episodes per policy mode and seed. All methods used the same 5×5 board, rewards and cyclic schedule over the single approved start. Greedy evaluation repeats a deterministic trajectory for a fixed model. REINFORCE stochastic evaluation independently samples the learned policy. Value Iteration uses an uncapped deterministic transition model, with the 60-step cap applied only to the live evaluation rollouts.

The checked-in two-episode training curves depict unsuccessful plotting-sample episodes. A pre-change run re-established the original baseline before instrumenting the pipeline. Across seeds 42, 43 and 44, all nine greedy runs won 100/100 and averaged reward 120, three apples and 13 steps. Original mean training or planning times were 0.0225 s for Value Iteration, 0.6433 s for Q-Learning and 1.1931 s for REINFORCE.

The independent planner regression returned 381 reachable states and 1,143 transitions (385 terminal, 758 nonterminal). With gamma 0.95, it converged after 18 sweeps at residual zero, produced a policy covering all 381 states, and selected STRAIGHT at the initial state. Initial value and live discounted return were both 67.763947193. The rollout reached three apples in 13 steps for reward 120.

## Instrumented baseline, seeds 42–44

Entries are means across three seeds. Parenthetical values are sample standard deviations across seed means.

| Method and policy | Win rate | Reward | Discounted return | Training or planning time |
|---|---:|---:|---:|---:|
| Value Iteration greedy | 100% | 120.00 (0.00) | 67.764 (0.000) | 0.0244 s |
| Q-Learning greedy | 100% | 120.00 (0.00) | 67.764 (0.000) | 0.8236 s |
| REINFORCE greedy | 100% | 120.00 (0.00) | 67.764 (0.000) | 1.6824 s |
| REINFORCE stochastic | 99.67% (0.58 pp) | 119.58 (0.73) | 67.530 (0.406) | same trained models |

The stochastic runs on seeds 42, 43 and 44 won 100%, 100% and 99%, respectively. All other baseline runs won every evaluation. Winning episodes took 13 steps on average across all four policy rows.

| Baseline training metric | Q-Learning | REINFORCE |
|---|---:|---:|
| Mean interactions per seed | 105,505 | 121,124 |
| First-win episode by seed | 1,112 / 819 / 1,625 | 960 / 936 / 917 |
| Interactions through first win by seed | 5,288 / 3,755 / 8,565 | 5,583 / 3,588 / 5,136 |
| Training reward across all episodes | 55.09 | 102.31 |
| Training win rate across all episodes | 52.78% | 87.17% |
| Win rate over the final 100 training episodes | 85.67% | 100% |

The observed first win used fewer interactions on average for REINFORCE on these seeds, although one Q-Learning seed reached a win with fewer interactions than its paired REINFORCE run. The Q-Learning policy still explored during training, including the final window. Value Iteration used zero sampled training steps and 1,143 cached planning transitions.

## Tuning, seeds 45–47

The coordinate-wise Q-Learning search ran seven distinct configurations. Every candidate achieved 100% greedy wins and mean discounted return 67.764, so the incumbent remained alpha 0.1, epsilon start 1.0, decay 0.9995 and minimum 0.05. Gamma stayed at 0.95.

| REINFORCE alpha | Stochastic win rate | Mean discounted return | Win-rate seed SD |
|---:|---:|---:|---:|
| 0.001 | 93.33% | 62.786 | 4.73 pp |
| 0.005 | 99.67% | 67.503 | 0.58 pp |
| 0.010 | 100.00% | 64.912 | 0.00 pp |
| 0.020 | 66.67% | 38.509 | 57.74 pp |

Selection prioritized win rate, then discounted return, then lower win-rate variability. It selected the original 0.01. The 0.005 candidate had higher discounted return on these seeds and would be preferred under a discounted-return-first criterion. The benchmark used the prespecified win-rate-first winner.

## Paired benchmark, seeds 48–50

### SNAKE-19 report figures

The comparison charts use the [benchmark baseline evaluation summary](../results/experiments/benchmark/baseline/evaluation_summary.csv). This is the original-defaults arm of the paired benchmark on three training seeds (48, 49, and 50), held out from tuning on seeds 45–47. The [benchmark manifest](../results/experiments/benchmark/experiment_config.json) records 10,000 training episodes per seed for each learning agent and 100 evaluation episodes per seed and policy mode. Value Iteration used planning and zero training episodes.

Evaluation ran without policy updates on the fixed 5×5 board with one approved start, a fixed food sequence, and a 60-step limit. Value Iteration and Q-Learning were evaluated greedily. The same trained REINFORCE model per seed was evaluated by greedy action selection and by sampling its policy with a seeded RNG. The two modes share training times. The deterministic greedy rollouts repeat for a fixed policy, so the episode count does not increase the number of independent training seeds.

Bars show the arithmetic mean of per-seed metrics from `evaluation/evaluate.py`. Reward is the undiscounted episode total, success is the percentage of episodes won, and food is apples collected per episode. Steps to win averages successful episodes within each seed, then averages the seed means for seeds with wins. A method with no wins is labeled N/A. Timing is measured in wall-clock seconds for the training loop or for Value Iteration planning, including transition-model construction and Bellman sweeps. Error bars show plus or minus one sample standard deviation across contributing seeds, with success-rate deviations expressed in percentage points. A zero deviation appears as a single cap. With fewer than two contributing seeds, the chart omits the error bar.

From the repository root, reproduce the PNGs and run the checks using the recorded data:

```powershell
python -m visualization.plots --evaluation-summary results/experiments/benchmark/baseline/evaluation_summary.csv --output-dir results/figures
python -m pytest tests/test_plots.py tests/test_evaluate.py -q
python -m pytest -q
```

SNAKE-19 contribution evidence for Mohamed (@vexon-016) includes the chart exporter in `visualization/plots.py`, checks against the recorded seed runs in `tests/test_plots.py`, and five report PNGs under `results/figures/`.

Verification returned 37 passing focused tests and 270 passing tests in the full suite. The full run reported one `pygame` dependency deprecation warning.

The selected configurations matched the defaults. Both variants were trained on the same benchmark seeds and evaluated under the same protocol. Rewards, discounted returns, win rates and training interaction counts matched between variants.

| Method and policy | Baseline → selected win rate | Baseline → selected reward | Discounted return (seed SD) | Training/planning time baseline → selected |
|---|---:|---:|---:|---:|
| Value Iteration greedy | 100% → 100% | 120.00 → 120.00 | 67.764 (0.000) | 0.0227 → 0.0221 s |
| Q-Learning greedy | 100% → 100% | 120.00 → 120.00 | 67.764 (0.000) | 0.7214 → 0.7084 s |
| REINFORCE greedy | 100% → 100% | 119.33 → 119.33 | 65.481 (3.954) | 1.2298 → 1.2470 s |
| REINFORCE stochastic | 100% → 100% | 119.33 → 119.33 | 65.481 (3.954) | same trained models |

REINFORCE's per-seed rewards were 118, 120 and 120 (sample SD 1.155). Seed 48 won in 15 steps and seeds 49 and 50 won in 13. Training first wins arrived at episodes 838, 8,174 and 2,147, corresponding to 5,010, 27,161 and 6,186 interactions. Q-Learning's first wins arrived at episodes 978, 1,070 and 1,449, after 4,459, 4,804 and 7,392 interactions. On these seeds Q-Learning reached its first win in fewer interactions on average. The final training window averaged 81% wins for Q-Learning and 100% for REINFORCE. Training-time differences between identical configurations reflect run-to-run timing variability.

Value Iteration found the highest measured discounted return on this model and had access to full environment dynamics. Q-Learning matched that return on every final greedy run. REINFORCE also won every benchmark evaluation, with a longer route on one seed and substantial variability in how soon it first won during training. This tuning search leaves the original defaults supported under its selection criterion. The single approved start, three seeds per phase and deterministic greedy repeats limit generalization and statistical inference. Timings are local wall-clock measurements and the instrumentation adds per-episode work. Evaluation for the sampled agents uses trained policy parameters without further updates.

## Sources and reproducibility

- [Original evaluation runs](../results/experiments/original/evaluation_runs.csv)
- [Baseline training summary](../results/experiments/baseline/training_summary.csv) and [evaluation summary](../results/experiments/baseline/evaluation_summary.csv)
- [Candidate scores](../results/experiments/tuning/evaluation_summary.csv) and [selected settings](../results/experiments/tuning/selected_config.json)
- [Benchmark comparison](../results/experiments/benchmark/comparison_summary.csv), [benchmark evaluation](../results/experiments/benchmark/evaluation_summary.csv) and [comparison figure](../results/experiments/benchmark/figures/baseline_vs_tuned.png)
- [Commands, artifact layout, and team review](../docs/experiment_pipeline.md)
