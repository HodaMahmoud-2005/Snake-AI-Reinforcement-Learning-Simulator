# Issue #18 — Reinforcement learning training curves

[Issue #18](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/issues/18) calls for report-ready training and planning convergence figures. The acceptance criteria cover episode return, windowed success rate and food collected for Q-Learning and REINFORCE, a separate Value Iteration Bellman residual plot, labels and documented smoothing, PNG exports under `results/figures/`, and plot-generation tests.

## Implementation and outputs

| File | Responsibility |
| --- | --- |
| [`visualization/plots.py`](../visualization/plots.py) | Reads the CSVs produced by the existing trainer, builds the plots with Matplotlib's headless renderer, and provides the command-line entry point. |
| [`tests/test_plots.py`](../tests/test_plots.py) | Checks axis labels, the expected moving averages, raw residuals including zero, readable PNG exports from actual trainer CSVs, and preservation of an existing export if a write fails. |
| [`training_learning_curves.png`](../results/figures/training_learning_curves.png) | Three panels compare Q-Learning and REINFORCE on episode return, success rate, and apples collected. |
| [`value_iteration_convergence.png`](../results/figures/value_iteration_convergence.png) | Plots the unsmoothed maximum absolute value change in reward units for each Bellman sweep. |

For each algorithm, the episode curves use a trailing arithmetic mean. At episode *t*, average the current and preceding observations in the window, using up to *N* episodes and dividing by the number available. The first point uses one episode. Success uses 100 for a win and 0 for any other outcome, giving the percentage of episodes won in that window. Apples are shown as the mean count per episode. The default is **100 episodes**. Set `--window 1` to display raw episode values.

## Reproduce the figures

From the repository root in PowerShell:

```powershell
python -m visualization.plots
```

The command reads the Q-Learning, REINFORCE, and Value Iteration CSVs in `results/metrics/` and writes the two PNGs to `results/figures/`. To preview raw episode values in a separate output directory:

```powershell
$previewDir = Join-Path $env:TEMP ('snake-issue-18-' + [guid]::NewGuid().ToString())
python -m visualization.plots --metrics-dir .\results\metrics --output-dir $previewDir --window 1
```

On Windows, the export writes each PNG to a temporary file in the destination directory and closes it before replacing the existing image. If rendering fails, the previous export remains intact. If Windows blocks replacement, close any application holding the image or use another `--output-dir`.

## Verification and limitations

| Windows test command | Result |
| --- | --- |
| `python -B -m pytest -q -p no:cacheprovider tests/test_plots.py` | 5 passed in 2.60 seconds |
| `python -B -m pytest -q -p no:cacheprovider` | 209 passed in 3.17 seconds |

Both commands to generate the figures above ran successfully on Windows. The default command replaced the existing figures, and the preview command produced two readable PNGs. Mohamed (`@vexon-016`) confirmed successful manual plot testing. The export tests reproduce an `Errno 22` during writing and check that the existing file survives.

The checked-in example contains **two episodes per learning algorithm**. Every recorded episode ended without a win or an apple, so success and apples overlap at zero. These sample curves are suitable for verifying plot generation. The full-length experiments now assess learning trends and compare final policies on the approved schedule. The tracked Value Iteration residual reaches zero at sweep 18 on the default planning problem.

## Contribution evidence

- [`e2258bf`](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/commit/e2258bf) added the plotting workflow, PNG exports, and tests.
- [`3dbe76d`](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/commit/3dbe76d) added safe PNG replacement and its regression test.
- The relative figure links, Windows commands, and verified test results above support the team contribution record.

## Isolated experiment figures

Experiment plots use the same trailing mean, computed for each seed before pointwise averaging. Shading shows one sample standard deviation across aligned training seeds. Training, evaluation, and Bellman residuals have separate figures. Smoke curves are labeled and short budgets trigger a warning when they are shorter than the smoothing window. The experiment plot command regenerates figures from CSVs in the selected experiment. See [Experiment pipeline](experiment_pipeline.md).

### Evaluation variability and paired rewards

`seed_variability.png` reads the sample standard deviations in each experiment's
`evaluation_summary.csv` for win rate, discounted return, total reward, and
episode length. Each panel starts at zero. A colored dot and a numeric label
mark a measured zero. `N/A` indicates a missing value or fewer than two seed
runs. An all-zero panel displays only the zero tick.

`baseline_vs_tuned.png` reads `comparison_summary.csv`. The upper panel shows
paired baseline and tuned mean evaluation rewards. The lower panel shows the
recorded tuned-minus-baseline differences, with a zero reference line and
labels for every difference. Each method and policy mode has its own group.
The benchmark manifest records the defaults and selected overrides used for
that run. The chart annotates matching hyperparameters when those values agree.

See the [benchmark comparison](../results/experiments/benchmark/figures/baseline_vs_tuned.png)
and the [benchmark tuned seed variability](../results/experiments/benchmark/tuned/figures/seed_variability.png).
