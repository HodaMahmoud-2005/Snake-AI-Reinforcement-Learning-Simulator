# My starving snake

**Final technical report · AIE322 Advanced Machine Learning**

Alamein International University · Faculty of Computer Science and Engineering

Hany, Hoda, Basmala, Jowairya, and Mohamed

## Abstract

This project implements a 5 × 5 Snake game and compares three reinforcement-learning methods built from scratch. Value Iteration plans with the full transition model. Tabular Q-Learning and tabular REINFORCE learn from live interaction. In the benchmark, all three greedy methods won 100% of the evaluated episodes on the original board. Value Iteration and Q-Learning averaged 120 reward and 13 steps to win. REINFORCE averaged 119.33 reward and 13.67 steps. In a separate held-out robustness study, changing start states and introducing action noise exposed differences hidden by the original deterministic game. Value Iteration led on alternate starts, and Q-Learning had the highest observed success under action noise.

## 1. Objective and game

The objective is to solve one shared Snake task using dynamic programming, temporal-difference learning, and policy gradient, then compare policy performance, convergence, computational cost, and sensitivity to environment changes. A policy wins by collecting three apples before colliding or exceeding the live episode limit.

![Figure 1. The original 5 × 5 game board and initial configuration.](../results/figures/environment_map.png)

*Figure 1. Original board. The two obstacles and preferred food cells are fixed in the default configuration.*

| Component | Definition |
| --- | --- |
| State | Ordered body coordinates, head to tail, and the active food coordinate. Heading follows from the head and neck. Body length gives apples collected. Obstacles are part of the configuration. |
| Actions | Relative LEFT (0), STRAIGHT (1), and RIGHT (2). Each moves the head one cell after applying the turn. |
| Start | Head (1, 2), tail (0, 2), heading right. Obstacles are (1, 1) and (3, 3). Coordinates are zero-based (x, y) from the top-left. |
| Transition | Compute destination and check collision. On a valid ordinary move, shift the body and release the tail. Food collection grows the body. Preferred food cells are (3, 0), (4, 2), and (0, 4), with a row-major free-cell fallback. |
| Rewards | −1 for ordinary movement, −20 for collision, +10 for a nonfinal apple, and +110 for the third apple (+10 food and +100 win bonus). |
| Termination | The third apple, or a wall, obstacle, or body collision, ends the episode. The live episode cap truncates after 60 steps without an extra penalty. |

The live environment and planner share the transition rules. The planner models the discounted process without an elapsed-step component. Adding elapsed steps would expand the planning state and make the horizon explicitly finite. [Environment specification](deterministic_transition.md) · [Transition and execution diagrams](environment_diagrams.md)

## 2. Algorithms and objectives

Let $r_t$ be the reward for the action taken at step $t$, $s_t$ the state, and $d_t$ the indicator of a true terminal transition. All methods use discount $\gamma = 0.95$. Evaluation reports both the undiscounted episode reward and the discounted return.

### Value Iteration

Breadth-first search discovers reachable states under the deterministic transition rules. The planner caches one outcome per reachable state-action pair. Starting from zero values, it applies synchronous Bellman updates, using zero continuation after a terminal outcome:

$$V_{k+1}(s)=\max_a\left[r(s,a)+\gamma\left(1-d(s,a)\right)V_k(s'(s,a))\right].$$

The convergence statistic is $\Delta_k=\max_s|V_{k+1}(s)-V_k(s)|$. The solver stops at the tolerance and extracts a greedy policy by maximizing the same one-step expression. The experiments used a tolerance of $10^{-5}$ and a 10,000-sweep cap. The default model contained **381 reachable states and 1,143 transitions** and reached residual zero in **18 sweeps**. With three actions per state, each sweep is $O(|S||A|)$, and the transition cache also scales with $|S||A|$. The number of possible ordered bodies grows with board and snake size, which makes exact tabular enumeration more expensive on larger games. [Planner design and validation](value_iteration.md)

### Q-Learning

The learner chooses an exploratory action with probability $\epsilon$ and a greedy action otherwise. Each transition updates one table entry:

$$Q(s_t,a_t)\leftarrow Q(s_t,a_t)+\alpha\left[r_t+\gamma(1-d_t)\max_{a'}Q(s_{t+1},a')-Q(s_t,a_t)\right].$$

The learning rate is 0.1. Epsilon starts at 1.0, decays by a factor of 0.9995 per episode, and is floored at 0.05. The live time cap ends the training rollout but keeps the bootstrap term. The final evaluation policy uses greedy actions. [Q-Learning design and validation](q_learning.md)

### REINFORCE

For each state, a tabular softmax converts logits into action probabilities. The learner samples actions and computes reward-to-go from the completed rollout:

$$\pi_\theta(a\mid s)=\frac{\exp(\theta_{s,a})}{\sum_b\exp(\theta_{s,b})},\qquad G_t=\sum_{k=t}^{T-1}\gamma^{k-t}r_k.$$

One update uses the complete trajectory and the action probabilities from before the update:

$$\theta\leftarrow\theta+\alpha\sum_{t=0}^{T-1}\gamma^t G_t\nabla_\theta\log\pi_\theta(a_t\mid s_t).$$

The learning rate is 0.01. At truncation, the return is finite and ends at the last recorded reward. Greedy and sampled evaluation modes use the same trained logits, with a separate seeded random stream for sampled actions. [REINFORCE design and validation](reinforce.md)

## 3. Implementation and experimental protocol

The [environment](../environment/) exposes reset, step, and planning transitions. [Agent implementations](../agents/) plug into the shared [training API and model serializers](../training/). The [evaluator](../evaluation/) rolls out fixed policies and exports episode, run, and seed-aggregated summaries. [Visualization](../visualization/) renders plots and the optional Pygame demo. The [unified CLI](../main.py) exposes training, evaluation, robustness, and demo commands. Headless workflows do not need a Pygame window.

| Phase | Training seeds | Purpose |
| --- | --- | --- |
| Instrumented baseline | 42–44 | Measure original defaults and record convergence diagnostics. |
| Tuning | 45–47 | Select configurations using mean win rate, then discounted return, then lower win-rate standard deviation. Exact ties keep the incumbent. |
| Paired benchmark | 48–50 | Evaluate the original-default and selected configurations using the same seeds across both arms. |
| Frozen robustness | 51–55 | Evaluate new original-game checkpoints under four conditions without policy updates or replanning. |

Q-Learning and REINFORCE trained for 10,000 episodes per run. Value Iteration used full model access and zero gameplay training episodes. Original-game evaluations used 100 episodes per training seed and policy mode. They shared the board, rewards, start schedule, and live step cap. Value Iteration and Q-Learning were evaluated greedily. REINFORCE was evaluated with greedy and sampled actions. Benchmark seeds were held out from tuning. Original-game evaluations still use the one approved start and fixed food sequence, so repeated greedy episodes for the same model reproduce the same trajectory.

Method summaries average per-seed results. Reported SDs are sample standard deviations across seed means. Steps to win use successful episodes only. Training and planning timings are wall-clock measurements. Planning time includes enumeration and model construction. Sampled training time includes diagnostic work. [Experiment pipeline and candidate grids](../reports/experiment_pipeline.md) · [Benchmark configuration](../results/experiments/benchmark/experiment_config.json)

## 4. Original-board results

**Table 1. Benchmark baseline arm, seeds 48–50.** Values are mean ± sample SD across three seeds. Each row uses 100 evaluation episodes per seed. Win-rate SD is expressed in percentage points. REINFORCE modes share the same trained policies and training time.

| Method and policy | Win rate | Total reward | Discounted return | Apples | Winning steps | Train or plan time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Value Iteration greedy | 100% ± 0 pp | 120.00 ± 0.00 | 67.764 ± 0.000 | 3.00 ± 0.00 | 13.00 ± 0.00 | 0.0227 ± 0.0007 s |
| Q-Learning greedy | 100% ± 0 pp | 120.00 ± 0.00 | 67.764 ± 0.000 | 3.00 ± 0.00 | 13.00 ± 0.00 | 0.7214 ± 0.0296 s |
| REINFORCE greedy | 100% ± 0 pp | 119.33 ± 1.15 | 65.481 ± 3.954 | 3.00 ± 0.00 | 13.67 ± 1.15 | 1.2298 ± 0.5037 s |
| REINFORCE sampled | 100% ± 0 pp | 119.33 ± 1.15 | 65.481 ± 3.954 | 3.00 ± 0.00 | 13.67 ± 1.15 | Shared with greedy |

![Figure 2. Evaluation reward comparison from the benchmark baseline split.](../results/figures/evaluation_comparison.png)

*Figure 2. Mean total episode reward for the benchmark baseline. Error bars show sample SD across training seeds.*

![Figure 3. Q-Learning and REINFORCE learning curves from the instrumented baseline.](../results/experiments/baseline/figures/training_learning_curves.png)

*Figure 3. Training return, success, and apples over episodes in the instrumented baseline (seeds 42–44). Training action selection continues to explore or sample.*

![Figure 4. Value Iteration maximum value change by Bellman sweep.](../results/experiments/baseline/figures/value_iteration_convergence.png)

*Figure 4. Planner convergence by sweep. The default planner reached residual zero on sweep 18.*

Both Value Iteration and Q-Learning matched the best measured discounted return on the original board. Value Iteration finished fastest in this small problem with full model access. Q-Learning achieved the same shortest measured winning route using sampled experience. REINFORCE took 15 steps for one benchmark seed and 13 for the other two. The ordinary move penalty accounts for the two-point reward difference on the longer route. All three methods had the same benchmark win rate and apple count.

On the instrumented baseline, final-window training win rates were **85.67% for Q-Learning** and **100% for REINFORCE**. Q-Learning retained epsilon-greedy exploration during that window, so the training win rate and final greedy evaluation measure different behaviors. The observed first-win sample-efficiency ordering changed between the baseline and benchmark seed sets. Tuning selected the original defaults under the stated win-rate-first criterion, and both benchmark arms matched on reward, win rate, and training interactions. [Benchmark rows](../results/experiments/benchmark/baseline/evaluation_summary.csv) · [Full comparison and convergence discussion](../reports/algorithm_comparison.md)

## 5. Held-out robustness

Fifteen policies were frozen from the original environment, one per method and seed 51–55. Each policy ran 100 episodes in each condition for **6,000 episodes** in total. Alternate starts were balanced across four valid configurations. Action Noise kept the requested action with 90% probability and otherwise executed one of the other actions with equal probability. Food Reward reduced each apple reward from +10 to +5 and kept the +100 win bonus. Checkpoint hashes and in-memory policy state were checked across inference. Each of the **1,419** recorded failure traces was replayed by the evaluation pipeline.

**Table 2. Robustness success rates.** Entries are mean ± sample seed SD in percentage points across five seeds.

| Method | Original | Alternate starts | Action noise | Reduced food reward |
| --- | ---: | ---: | ---: | ---: |
| Value Iteration | 100% ± 0.00 pp | 100% ± 0.00 pp | 40.0% ± 0.00 pp | 100% ± 0.00 pp |
| Q-Learning | 100% ± 0.00 pp | 75% ± 0.00 pp | 43.6% ± 3.29 pp | 100% ± 0.00 pp |
| REINFORCE | 100% ± 0.00 pp | 30% ± 11.18 pp | 27.6% ± 4.77 pp | 100% ± 0.00 pp |

![Figure 5. Frozen-policy success rates across four conditions.](../results/robustness/figures/success_rate.png)

*Figure 5. The three original-game policy sets evaluated under isolated environment changes. Error bars show sample SD across training seeds.*

Value Iteration covered more states through planning and used a fixed STRAIGHT fallback at unseen states. The learned tables used their existing LEFT tie-break for unseen states. Both coverage and these fallback rules affect the alternate-start comparison. Under action noise, Q-Learning had the highest observed mean success at 43.6%, with only five training seeds and common episode seeds. Reducing the food reward lowered each method's mean return by 15 while preserving all wins. Three apples at five fewer reward points apiece account for the return shift. This condition measures fixed-policy playback under changed rewards. [Robustness summary CSV](../results/robustness/comparison_summary.csv) · [Full bonus report](robustness.md)

## 6. Limitations and conclusions

- The original game has one deterministic start and a fixed food schedule. Three benchmark training seeds and deterministic rollout repeats make the results specific to that setup.
- The full ordered body preserves information for collision checks and planning. Larger boards and longer snakes increase the reachable state space and the number of state-action entries to plan or learn.
- The +100 win bonus promotes reaching the goal, and the −1 movement penalty favors shorter wins. This study does not isolate the causal effects of each original reward component. The bonus measures inference under one changed reward schedule.
- Model-based planning and sampled training use different information. Wall-clock results describe this implementation and machine, and tabular convergence on this board provides no runtime estimate for larger environments.
- Robustness applies to the three specific environment shifts and the frozen inference rules. Under action noise, all methods lost more than half their original win rate. Broader evaluation would require additional layouts and starts, more seeds, and explicit controls for fallback behavior.

The project produced a shared, reproducible environment, three functioning methods, and a playable interface. On the original board, Q-Learning matched the planner's reward and route length. The alternate-start and action-noise results show where the methods differ when the environment changes.

## 7. Contributions and verification

The [team contribution log](contribution_log.md) records all five members' work with commit or PR evidence. The environment, algorithm, evaluation, visualization, and integration suites provide shared test evidence. The [complete project guide](COMPLETE_PROJECT_GUIDE_EN.md) and Pygame demo examples are available for presentation preparation. Individual rehearsal, final teammate review, and submission sign-off require team confirmation.

Documentation verification on Windows with Python 3.13.0 used source revision `d7d727c`. The full suite passed **374 tests** in 49.31 seconds with `python -B -m pytest -q -p no:cacheprovider --basetemp .pytest_tmp_new`. A short test path avoided a Windows path-length error in nested tuning artifacts. The documented training commands produced all three models and logs. The Q-Learning evaluation command then won all 100 default-board episodes with mean reward 120. The learning and benchmark comparison commands exported their PNGs. The robustness smoke ran 240 episodes. A fresh full evaluation produced 6,000 episodes and replay-verified 1,419 failure traces. The resulting 12-row comparison CSV matched the published file byte for byte. The benchmark results above use the referenced archived experiment artifacts.

## Submission handoff

| Deliverable | Evidence and status |
| --- | --- |
| Source and setup | [Repository README](../README.md) covers installation, training, evaluation, plotting, and troubleshooting. The project commands were checked in the available Windows environment. Clean installation from the pinned requirements was blocked by package-host DNS during verification. |
| Demo | Run `python main.py demo` from the repository root. The current CLI rendered a frame on the SDL dummy driver, and the project already records native Windows playback evidence. [Demo guide](issue-21-pygame-interface.md) |
| Written report | This document uses the checked-in benchmark and robustness CSVs, with figure sources and protocol links. |
| Contribution evidence | [Contribution log](contribution_log.md) records the five members and links implementation and verification evidence. Team review and submission sign-off remain pending. |

## References

1. Sutton, R. S., and Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press. [Book and author resources](http://incompleteideas.net/book/the-book-2nd.html)
2. Watkins, C. J. C. H., and Dayan, P. (1992). Q-learning. *Machine Learning*, 8, 279–292. [DOI](https://doi.org/10.1007/BF00992698)
3. Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning*, 8, 229–256. [DOI](https://doi.org/10.1007/BF00992696)
4. Alamein International University. *AIE322 Advanced Machine Learning Project Brief*, course handout supplied with the project.
