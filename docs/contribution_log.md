# Contribution evidence

## Core project and submission

| Member | Recorded contribution | Repository evidence |
| --- | --- | --- |
| Hany | Configured the original environment, implemented the deterministic transitions, and verified the game with tests and diagrams. | [Transition implementation](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/commit/6403c6f) · [Tests and diagrams](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/commit/4aab0e4) |
| Hoda | Implemented and verified Value Iteration. Led the checked-in experiment enhancements and robustness integration. | [Value Iteration](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/commit/1b52830) · [Experiment enhancements](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/pull/40) · [Robustness integration](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/pull/49) |
| Basmala | Implemented Q-Learning, shared training and model persistence, and the unified entry point. | [Learning and training](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/pull/36) · [Unified CLI and integration tests](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/pull/42) |
| Jowairya | Implemented trajectory handling and REINFORCE updates and built the shared evaluator. | [REINFORCE](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/pull/34) · [Evaluation framework](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/pull/37) |
| Mohamed | Implemented training curves, comparison charts, the Pygame demo and branding, and prepared the README and final report. | [Learning curves](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/pull/38) · [Pygame](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/pull/39) · [Comparison chart evidence](../reports/algorithm_comparison.md#snake-19-report-figures) · [README](../README.md) · [Final report](final_report.md) |

### Shared testing and presentation

- The [final report verification section](final_report.md#7-contributions-and-verification) records the full Windows test run and command smoke checks. The [team presentation guide](COMPLETE_PROJECT_GUIDE_EN.md) contains demo examples, technical revision material, and viva questions.
- The table records work attributable from Git history and the project artifacts. Each teammate should confirm their individual testing and presentation entries during final review. Rehearsal completion, peer review of the final report and README, and submission sign-off remain pending.

## Optional robustness bonus

| Backlog item | Work recorded | Evidence |
| --- | --- | --- |
| SNAKE-26 | Implemented four environments with isolated changes and validated alternate starts | [Variant configuration](../configs/robustness.py), [tests](../tests/test_robustness_variants.py), [design notes](robustness_variants.md) |
| SNAKE-27 | Froze 15 original-game policies on seeds 51–55 and fixed the greedy inference protocol | [Manifest and model hashes](../results/robustness/policies/manifest.json), [training and verification code](../training/freeze_policies.py), [policy tests](../tests/test_frozen_policies.py) |
| SNAKE-28 | Evaluated 6,000 episodes and replay-verified 1,419 failure traces | [Episode CSV](../results/robustness/evaluation/evaluation_episodes.csv), [failure traces](../results/robustness/evaluation/failure_traces.jsonl.gz), [integration tests](../tests/test_robustness_evaluation.py) |
| SNAKE-29 | Aggregated paired seed metrics and generated 12 comparisons and four plots | [Comparison CSV](../results/robustness/comparison_summary.csv), [report tables](../results/robustness/comparison_report.md), [figures](../results/robustness/figures/), [metric tests](../tests/test_robustness_metrics.py) |
| SNAKE-30 | Wrote the bonus report and verified a fresh freeze, evaluation, and analysis run | [Bonus section](robustness.md), [final-report handoff](final_report.md#submission-handoff) |
| SNAKE-31 | Exposed the existing evaluator through the unified CLI and added read-only playback of frozen policies in the Pygame demo | [CLI tests](../tests/test_integration.py), [demo tests](../tests/test_game_ui.py), [Windows playback capture and commands](robustness.md#unified-cli-and-pygame-demonstration) |

## Review and attribution

The SNAKE-30 verification ran on Windows with Python 3.12.5 and the existing pinned environment. Fresh outputs matched the 15 frozen policy hashes and reproduced the evaluation configuration, episode CSV, compressed traces, two metric CSVs, Markdown table report, and four PNGs byte for byte.

The focused bonus suite passed 46 tests and the full regression suite passed 316 tests. The report's local links and all 12 published result rows were checked against the saved files.

SNAKE-31 verification passed 72 focused integration tests and 348 full regression tests. The unified CLI smoke run produced 240 episodes and matched the module command output. A dispatch test verified the fixed 100-episode full protocol without rerunning the benchmark. The desktop smoke used scripted controls with the Windows SDL driver. The capture shows a real action mismatch, and all 514 pre-existing model and result files retained their SHA-256 hashes.

Mohamed (@vexon-016) is the final-report and README owner in the live backlog. Individual contributor attribution for the bonus implementation, teammate reproduction, peer review, and submission sign-off still need confirmation. The links above document the work and its evidence. [SNAKE-24](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/issues/24) · [SNAKE-25](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/issues/25)
