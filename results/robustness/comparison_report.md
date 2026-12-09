# Held-out robustness comparisons

Return is the undiscounted episode reward. Success is the fraction of episodes reaching three apples. Tables average within each training seed first, then report the mean and sample standard deviation (ddof=1) across seeds. Changes subtract each seed's original result from its variant result before averaging. Success changes are in percentage points (pp). The original rows show zero change by definition.

Collision and truncation rates use episodes as the denominator. Unseen-state, fallback, and changed-action rates use decisions within each seed. Each seed contributes equally to the reported means.

Reducing food reward from 10 to 5 can lower undiscounted return by 5 per apple mechanically. A frozen greedy policy can take the same actions, collect the same apples, and succeed at the same rate under the lower reward. Read return alongside success and the behavioral diagnostics.

## Primary greedy results

| Algorithm | Condition | Seeds | Episodes | Return ± SD | Success ± SD | Return change ± SD | Success change ± SD (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Value Iteration | Original | 5 | 500 | 120.00 ± 0.00 | 100.00% ± 0.00 pp | +0.00 ± 0.00 | +0.00 ± 0.00 |
| Value Iteration | Starting states | 5 | 500 | 120.00 ± 0.00 | 100.00% ± 0.00 pp | +0.00 ± 0.00 | +0.00 ± 0.00 |
| Value Iteration | Action noise | 5 | 500 | 39.41 ± 0.00 | 40.00% ± 0.00 pp | -80.59 ± 0.00 | -60.00 ± 0.00 |
| Value Iteration | Reduced food reward | 5 | 500 | 105.00 ± 0.00 | 100.00% ± 0.00 pp | -15.00 ± 0.00 | +0.00 ± 0.00 |
| Q-Learning | Original | 5 | 500 | 120.00 ± 0.00 | 100.00% ± 0.00 pp | +0.00 ± 0.00 | +0.00 ± 0.00 |
| Q-Learning | Starting states | 5 | 500 | 84.90 ± 0.22 | 75.00% ± 0.00 pp | -35.10 ± 0.22 | -25.00 ± 0.00 |
| Q-Learning | Action noise | 5 | 500 | 44.40 ± 3.60 | 43.60% ± 3.29 pp | -75.60 ± 3.60 | -56.40 ± 3.29 |
| Q-Learning | Reduced food reward | 5 | 500 | 105.00 ± 0.00 | 100.00% ± 0.00 pp | -15.00 ± 0.00 | +0.00 ± 0.00 |
| REINFORCE | Original | 5 | 500 | 119.60 ± 0.89 | 100.00% ± 0.00 pp | +0.00 ± 0.00 | +0.00 ± 0.00 |
| REINFORCE | Starting states | 5 | 500 | 21.30 ± 15.21 | 30.00% ± 11.18 pp | -98.30 ± 14.99 | -70.00 ± 11.18 |
| REINFORCE | Action noise | 5 | 500 | 21.51 ± 6.70 | 27.60% ± 4.77 pp | -98.09 ± 6.28 | -72.40 ± 4.77 |
| REINFORCE | Reduced food reward | 5 | 500 | 104.60 ± 0.89 | 100.00% ± 0.00 pp | -15.00 ± 0.00 | +0.00 ± 0.00 |

| Algorithm | Condition | Apples / episode | Steps / episode | Collision | Truncation | Unseen states / step | Fallbacks / step | Changed actions / episode | Changed actions / step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Value Iteration | Original | 3.00 | 13.00 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00 | 0.00% |
| Value Iteration | Starting states | 3.00 | 13.00 | 0.00% | 0.00% | 1.92% | 1.92% | 0.00 | 0.00% |
| Value Iteration | Action noise | 1.97 | 10.86 | 60.00% | 0.00% | 0.00% | 0.00% | 1.11 | 10.22% |
| Value Iteration | Reduced food reward | 3.00 | 13.00 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00 | 0.00% |
| Q-Learning | Original | 3.00 | 13.00 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00 | 0.00% |
| Q-Learning | Starting states | 2.25 | 10.10 | 25.00% | 0.00% | 2.48% | 0.00% | 0.00 | 0.00% |
| Q-Learning | Action noise | 2.08 | 11.32 | 56.40% | 0.00% | 0.03% | 0.00% | 1.15 | 10.15% |
| Q-Learning | Reduced food reward | 3.00 | 13.00 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00 | 0.00% |
| REINFORCE | Original | 3.00 | 13.40 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00 | 0.00% |
| REINFORCE | Starting states | 0.90 | 5.30 | 70.00% | 0.00% | 7.75% | 0.00% | 0.00 | 0.00% |
| REINFORCE | Action noise | 1.65 | 10.44 | 72.40% | 0.00% | 3.50% | 0.00% | 1.04 | 9.97% |
| REINFORCE | Reduced food reward | 3.00 | 13.40 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00 | 0.00% |
