# My starving snake · Complete Project Guide

**Course:** AIE322 Advanced Machine Learning  
**Audience:** Computer Engineering students specializing in AI and preparing for a project defense.

This guide describes the local working tree of the feature/robustness-bonus branch, including uncommitted changes. It distinguishes measured results, worked examples, and conclusions. The reproduction commands near the end write to directories separate from the submission artifacts.

## Table of Contents

- [01 Repository Inspection](#01-repository-inspection)
- [02 Project Overview](#02-project-overview)
- [03 Reinforcement Learning Fundamentals](#03-reinforcement-learning-fundamentals)
- [04 Project Architecture](#04-project-architecture)
- [05 Original Snake Environment](#05-original-snake-environment)
- [06 Reward System](#06-reward-system)
- [07 Value Iteration](#07-value-iteration)
- [08 Q-Learning](#08-q-learning)
- [09 REINFORCE](#09-reinforce)
- [10 Algorithm Comparison](#10-algorithm-comparison)
- [11 Original Training and Experiments](#11-original-training-and-experiments)
- [12 Original Results and Figures](#12-original-results-and-figures)
- [13 Optional Robustness Bonus](#13-optional-robustness-bonus)
- [14 SNAKE-26 Environment Variants](#14-snake-26-environment-variants)
- [15 SNAKE-27 Frozen Policies](#15-snake-27-frozen-policies)
- [16 SNAKE-28 Robustness Evaluation](#16-snake-28-robustness-evaluation)
- [17 SNAKE-29 Robustness Metrics and Visualization](#17-snake-29-robustness-metrics-and-visualization)
- [18 Robustness Analysis and Failure Cases](#18-robustness-analysis-and-failure-cases)
- [19 SNAKE-31 Unified CLI and GUI](#19-snake-31-unified-cli-and-gui)
- [20 Live Policy Inspector](#20-live-policy-inspector)
- [21 Frozen Policy Audit](#21-frozen-policy-audit)
- [22 REINFORCE Debugging Investigation](#22-reinforce-debugging-investigation)
- [23 Development History](#23-development-history)
- [24 Testing and Reproducibility](#24-testing-and-reproducibility)
- [25 Run the Project on Windows](#25-run-the-project-on-windows)
- [26 Practical GUI Demonstrations](#26-practical-gui-demonstrations)
- [27 Limitations and Future Improvements](#27-limitations-and-future-improvements)
- [28 Viva Questions and Answers](#28-viva-questions-and-answers)
- [29 Quick Revision Sheet](#29-quick-revision-sheet)

## 01 Repository Inspection

The primary evidence is the local code, followed by the saved CSV and JSON files, checkpoints, failure traces, and repository history. See the [environment report](../reports/environment_report.md), [experiment pipeline](../reports/experiment_pipeline.md), [original algorithm comparison](../reports/algorithm_comparison.md), [frozen-policy audit](frozen_policy_audit.md), and [contribution log](contribution_log.md). The main branch records the history through SNAKE-23 and does not reflect the entire current working tree. The issue backup was absent from the working tree at review time, but its committed version is readable from HEAD. The standalone course brief, root README, final submission report, and some historical GUI screenshots were unavailable locally. The requirements below follow the available backlog and project evidence.

## 02 Project Overview

**My starving snake** compares three ways of making sequential decisions in one Snake game. The agent must collect three apples while avoiding walls, obstacles, and its own body. Snake is a useful RL environment because each move changes the body and the available escape routes. A route to the current apple may leave the snake trapped after it grows.

| Scope | Project features |
| --- | --- |
| Mandatory project work | Environment rules and MDP, three algorithms, training, model persistence, evaluation, tests, visualizations, and a unified demonstration interface |
| Optional robustness bonus | Freeze policies trained on the original environment, change one factor per variant, compare matched seeds, analyze failures, and document reproduction |
| Additional presentation and debugging | Unified frozen-policy GUI, seed and start selectors, action-noise monitoring, live policy inspector, and GUI/evaluator parity checks |

The project can train or plan through the CLI, evaluate a single checkpoint or the full robustness suite, generate metrics and figures, and play frozen policies interactively without updating them.

## 03 Reinforcement Learning Fundamentals

| Term | Meaning and implementation |
| --- | --- |
| Agent / Environment | The agent chooses an action. SnakeEnv updates the body, reward, and termination status. The GUI displays the state and sends the action to the same simulation. |
| State / Action | SnakeState(body, food) stores the ordered body and current food position. LEFT, STRAIGHT, and RIGHT are relative actions. |
| Reward / Policy | A reward measures an immediate outcome, such as −20 for a collision. A policy $\pi(a\mid s)$ selects an action through a lookup, a greedy maximum, or a Softmax distribution. |
| Episode / Terminal | An episode starts with reset and ends at a win, collision, or truncation. A true terminal state ends the future return. The step cap is imposed externally. |
| Return / Discount | $G_t=\sum_{k=t}^{T-1}\gamma^{k-t}r_{k+1}$. Here $t$ is the decision time, $T$ is the episode length, $r_{k+1}$ is the reward after action $k$, and $\gamma$ is the discount factor. The undiscounted total uses $\gamma=1$ for the same episode. |
| Exploration / Exploitation | Q-Learning uses epsilon to sometimes explore instead of taking its highest-valued action. REINFORCE samples during training. Greedy inference takes the highest value or logit without sampling. |
| Value / Q-function | $V^\pi(s)=\mathbb E_\pi[G_t\mid S_t=s]$ evaluates a state. $Q^\pi(s,a)=\mathbb E_\pi[G_t\mid S_t=s,A_t=a]$ evaluates a specified first action followed by the policy. |

An MDP consists of $\mathcal S,\mathcal A,P,R,\gamma$: states, actions, transition probabilities, rewards, and discount. $P(s'\mid s,a)$ gives the probability of the next state and $R(s,a,s')$ gives the reward. The original transition is deterministic, while action noise can replace the requested action. The body determines heading and score, and the food position identifies the current target. The live timer is absent from SnakeState, so Value Iteration plans on an uncapped model while live episodes have a cap. Model-based methods use transition rules directly; model-free methods learn from samples without constructing a transition table.

## 04 Project Architecture

```text
main.py                            train / evaluate / robustness / demo
configs/
  settings.py                      actions, directions, game, reward, RL defaults
  robustness.py                    variant factory, frozen protocol, reachability
environment/
  game.py                           SnakeState, rules, resolve_transition
  snake_env.py                      live reset/step, time cap, ActionNoiseSnakeEnv
agents/
  value_iteration.py                BFS, cached transitions, Bellman sweeps
  q_learning.py                     QLearningAgent, epsilon-greedy, TD updates
  reinforce.py                      SoftmaxPolicy, trajectory, gradient updates
training/
  train.py                          run_training, per-run logs
  model_io.py                       versioned JSON save/load
  experiments.py                    baseline/tune/benchmark/plots/freeze
  freeze_policies.py                 fixed run grid and verified manifest
evaluation/
  evaluate.py                       selectors, play_episode, records, statistics
  frozen_policy.py                   FrozenGreedySelector, read-only preview
  robustness.py                     matched rollouts, traces, artifact integrity
  robustness_metrics.py             per-seed and paired analysis
visualization/
  renderer.py                       DemoSession, DemoView, Pygame loop
  plots.py                          learning and original comparison figures
  robustness_plots.py               aggregated robustness plots
  environment_diagrams.py           board, transition and flow diagrams
assets/                            logo, Pixelify Sans, OFL
tests/                             rules, agents, artifacts, CLI and GUI parity
docs/ reports/                     design and evidence
results/experiments/               archived original-game experiment families
results/robustness/                manifest, raw episodes, traces, tables, figures
```

GameConfig, RewardConfig, and RLConfig are dataclasses with shared defaults. The trainer passes game and RL configuration to the relevant stage, and serializers record configuration with each model. The robustness loader checks the original training configuration even when the live environment changes its start or rewards.

**1. Overall system architecture**

```mermaid
flowchart LR
    C["configs/settings.py + configs/robustness.py"] --> E["SnakeEnv + game.py"]
    C --> T["run_training / training.experiments"]
    E --> T
    T --> M["training/model_io.py: JSON checkpoints"]
    M --> F["freeze_policies.py: verified manifest"]
    F --> A["evaluation/robustness.py"]
    F --> U["visualization/renderer.py"]
    A --> D["raw CSV + gzip JSONL"]
    D --> P["robustness_metrics.py + robustness_plots.py"]
```

**2. Environment and agent interaction**

```mermaid
sequenceDiagram
    participant A as Agent or selector
    participant E as SnakeEnv
    participant G as resolve_transition
    A->>E: reset(seed, start_index)
    E-->>A: SnakeState, info
    A->>E: step(action)
    E->>G: state, executed action, configs
    G-->>E: next state, reward and termination
    E-->>A: next state, reward, terminated, truncated, info
```

**3. Original training pipeline**

```mermaid
flowchart TD
    A["main.py train / training.experiments"] --> B["run_training"]
    B --> V["plan_value_iteration"]
    B --> Q["train_q_learning"]
    B --> R["train_reinforce"]
    V --> S["TrainingResult"]
    Q --> S
    R --> S
    S --> L["episode / residual CSV"]
    S --> M["save_* in model_io.py"]
    M --> E["load_model then evaluation"]
```

**4. Robustness evaluation pipeline**

```mermaid
flowchart TD
    A["verify_manifest"] --> B["load verified model and snapshot"]
    B --> C["make_environment + shared episode schedule"]
    C --> D["FrozenGreedySelector + play_episode"]
    D --> E["episode rows and failure traces"]
    E --> F["replay failures + validate grid + verify hashes"]
    F --> G["CSV + gzip JSONL + run config"]
    G --> H["aggregate_episodes: seed means and paired deltas"]
```

**5. GUI execution flow**

```mermaid
flowchart TD
    A["main.py demo"] --> B["run_demo: DemoSession + DemoView"]
    B --> C["select condition, algorithm, seed, start"]
    C --> D["Ready + inspector preview"]
    D --> E["Start or Space"]
    E --> F["advance(elapsed_ms)"]
    F --> G["SnakeEnv.step + update request/execution"]
    G --> H["DemoView.draw"]
    H --> F
    G --> I["terminal status when done"]
    H --> J["Pause / Reset / R"]
    J --> D
```

**6. Policy loading and action selection**

```mermaid
flowchart LR
    A["algorithm + training seed"] --> B["load_frozen_policy"]
    B --> C["verify path, original config and SHA-256"]
    C --> D["Value Iteration dict / QLearningAgent / SoftmaxPolicy"]
    D --> E["FrozenGreedySelector"]
    E --> F["call: request and count unseen/fallback"]
    E --> G["inspect: preview without counters or RNG"]
    F --> H["live environment, optional action noise"]
```

## 05 Original Snake Environment

The board is 5×5, with x increasing to the right and y increasing downward. The snake starts at head (1,2), tail (0,2), length 2, heading RIGHT. The body is an ordered tuple and food is a coordinate, or None after winning. SnakeState is immutable and hashable, so it can serve as a BFS key or a key in either learned table. Heading is derived from the head and neck. Obstacles are at (1,1) and (3,3). The preferred food sequence is (3,0), (4,2), then (0,4). If a preferred cell is unavailable, spawn_food chooses the first free cell in row-major order.

```text
Initial board       x: 0  1  2  3  4
 y=0                  .  .  .  F  .
 y=1                  .  #  .  .  .
 y=2                  T  H  .  .  .
 y=3                  .  .  .  #  .
 y=4                  .  .  .  .  .
H=head, T=tail, #=obstacle, F=current food
Facing RIGHT at (1,2): LEFT -> UP (1,1); STRAIGHT -> RIGHT (2,2); RIGHT -> DOWN (1,3)
Facing DOWN at (4,1): LEFT -> RIGHT (5,1); STRAIGHT -> DOWN (4,2); RIGHT -> LEFT (3,1)
```

Action IDs are LEFT=0, STRAIGHT=1, and RIGHT=2. Direction order is UP, RIGHT, DOWN, LEFT, so the new heading is (heading + action - 1) % 4. LEFT is a turn relative to the snake's heading, not a fixed westward move.

**SnakeEnv.reset()** reseeds when given a seed, then uses start_index if supplied or samples the configured start list with the environment RNG. It builds the initial body and food, validates length and heading, clears step and reward counters and flags, and returns (state, info). **SnakeEnv.step()** rejects post-terminal input, calls resolve_transition in [game.py](../environment/game.py), stores the new state, and updates the counters and termination reason. It returns (state, reward, terminated, truncated, info).

resolve_transition computes the new heading and candidate head, then checks whether the move collects food. Wall, obstacle, and self-collisions end the episode without moving into the invalid cell. On a non-growth move, the old tail cell can be legal because the tail moves. On growth, the tail stays. Score is len(body) minus the initial length. The third apple wins. A surviving episode at 60 steps is truncated. A win is absorbing in the transition model, and the live loop stops after it. See [SnakeEnv](../environment/snake_env.py) and the [environment rules](environment_rules.md).

## 06 Reward System

| Event | Original Reward | Food Reward Variant |
| --- | ---: | ---: |
| Normal movement without growth | −1 | −1 |
| Non-final apple | +10 | +5 |
| Collision | −20 | −20 |
| Win bonus component | +100 | +100 |
| Final apple step | +110 | +105 |
| Step limit extra penalty | 0 | 0 |

The transition resolver uses [RewardConfig](../configs/settings.py). The movement penalty favors shorter successful routes. Food gives feedback before the final goal, collisions make unsafe moves costly, and the win bonus rewards completing the episode. Food and collision rewards replace the ordinary movement reward. The cap adds no penalty. **Score** counts apples, **last reward** is the most recent transition reward, **cumulative reward** sums rewards, and **discounted return** weights later rewards less.

**Measured example:** Value Iteration on Original, training seed 51 and evaluation RNG seed 100000, collects three apples in 13 steps: $10(-1)+2(10)+110=120$. The matching benchmark route has discounted return about 67.763947. In Food Reward the same route gives $10(-1)+2(5)+105=105$. The Action Noise trace with the same seeds ends after 12 steps and two apples: $9(-1)+2(10)-20=-9$. See [Failure Analysis](#18-robustness-analysis-and-failure-cases).

## 07 Value Iteration

Dynamic programming reuses answers to subproblems; here each state draws on successor values. enumerate_reachable_states uses BFS from approved starts and explores each action, keeping terminal outcomes as exits rather than sweep states. build_transition_model caches the successor, reward, and terminal flag for each state-action pair. value_iteration initializes $V_0=0$ and performs synchronous Bellman sweeps:

$$
V_{k+1}(s)=\max_a \{r(s,a)+\gamma(1-d)V_k$s'$\},\qquad
\Delta_k=\max_s|V_{k+1}(s)-V_k(s)|.
$$

$k$ is the sweep number, $d=1$ denotes a terminal outcome, and $s'$ is the successor. Each new_values dictionary is computed from the preceding snapshot. The solver stops when $\Delta<10^{-5}$ or it reaches the cap. Policy extraction requires convergence and chooses the first exact maximizer in LEFT/STRAIGHT/RIGHT order. A normal move to a state valued at 20 is worth $-1+0.95(20)=18$; a terminal collision is worth −20 without a future term. The winning apple immediately pays 110.

```text
states, cached_edges = BFS(config.start_states, legal relative actions)
values = zeros(states)
repeat synchronous Bellman sweep until tolerance or cap
if converged: map each state to first maximizing action
```

The archived planner report recorded 381 reachable nonterminal states, 1,143 edges (385 terminal and 758 nonterminal), and 18 sweeps. Initial value was about 67.763947 and the first action was STRAIGHT. The planner's training_seconds measures wall-clock planning time, with zero gameplay training episodes. Its JSON stores state-to-action entries. Seeds 51–55 produced the same deterministic map. A direct select_action lookup raises KeyError on an unseen state; FrozenGreedySelector uses the fixed STRAIGHT fallback and counts it, without planning again. [Implementation](../agents/value_iteration.py)

## 08 Q-Learning

Model-free temporal-difference learning updates from a sampled reward and successor. QLearningAgent.q_table stores three values per state. values_for creates zero-valued entries for learning; peek_values returns zeros for an unseen state without inserting it. select_action uses the agent RNG to choose randomly with probability epsilon or take the greedy action. Epsilon decays after the episode.

$$
y=r+\gamma(1-d)\max_b Q(s',b),\quad
\delta=y-Q(s,a),\quad Q(s,a)\leftarrow Q(s,a)+\alpha\delta.
$$

$s,a,r,s'$ describe the transition, $b$ is a possible next action, $d$ marks true termination, and $\alpha$ is the learning rate. update records last_td_error. Wins and collisions disable bootstrapping. External truncation still bootstraps when terminated is false. Worked example: $Q=5,r=-1,\max Q'=10,\gamma=.95,\alpha=.1$ gives target 8.5, error 3.5, and updated value 5.35. A collision from the same old value instead gives target −20 and updated value 2.5.

```text
reset; repeat until done:
  choose epsilon-greedy action; step; update Q; advance state
epsilon = max(epsilon_min, epsilon * epsilon_decay)
```

The locked defaults are alpha .1, gamma .95, epsilon initially 1, decay .9995, floor .05, and 10,000 episodes. Different seeds change exploration and state visits. Different triples can still have the same argmax: [−20, 60, 55] and [−10, 80, 75] both select STRAIGHT. The JSON stores ordered values, parameters, and seed. Unseen values are (0,0,0), so the first maximizer is LEFT. Evaluation leaves the table unchanged. Training logs include epsilon, table size, TD errors, and interactions. [Implementation](../agents/q_learning.py)

## 09 REINFORCE

The policy is **tabular Softmax**, with three logits $\theta_{s,i}$ per state and no neural network:

$$
\pi_\theta$i\mid s$=\frac{\exp$\theta_{s,i}-m$}{\sum_j\exp$\theta_{s,j}-m$},\qquad m=\max_j\theta_{s,j}.
$$

$i,j$ index actions. Subtracting $m$ preserves the probabilities while avoiding overflow. For logits [0,1,2], probabilities are approximately [.0900,.2447,.6652]; equal logits produce thirds. During training, sample_action draws from cumulative probabilities using the policy RNG. Greedy inference takes the first maximum logit.

Policy gradient seeks to increase $J(\theta)=\mathbb E[G_0]$. collect_episode samples a complete trajectory with the policy fixed. discounted_returns computes $G_t=r_{t+1}+\gamma G_{t+1}$ backward. For each state and action component the update combines all visits within the episode:

$$
\theta_{s_t,i}\leftarrow\theta_{s_t,i}+
\alpha\sum_{u:s_u=s_t}\gamma^u G_u\left$\mathbf1[i=a_u]-\pi_\theta(i\mid s_u)\right$.
$$

$u$ indexes visits to the same state and $a_u$ is the sampled action. The indicator is 1 for the component corresponding to that action. compute_episode_gradients accumulates all terms before reinforce_update applies them. There is no value bootstrap or subtracted baseline. Truncation uses the finite observed return. With uniform probabilities, STRAIGHT sampled at time zero, $G=10$ and $\alpha=.01$, the logit increments are about [−.0333,+.0667,−.0333]. With a negative return the update direction reverses.

```text
sample episode -> compute discounted reward-to-go
accumulate gamma**t * G[t] * (one_hot(action[t]) - probabilities[state[t]])
update logits once per collected episode
```

Training uses alpha .01, gamma .95, and 10,000 episodes. An unseen state reads zero logits without inserting an entry. Uniform probabilities then give a greedy tie, resolved as LEFT. At alternate start ID 1 the snake faces DOWN at (4,1); its relative LEFT heads east to (5,1), causing a one-step collision. EpisodeLog includes entropy, gradient norm, and states updated. JSON stores logits, the initial logit, alpha, gamma, and seed. The original experiment runner supports greedy and stochastic evaluation; the official robustness protocol is greedy only. [Implementation](../agents/reinforce.py)

## 10 Algorithm Comparison

| Dimension | Value Iteration | Q-Learning | REINFORCE |
| --- | --- | --- | --- |
| Family | Model-based Dynamic Programming | Model-free off-policy TD | Model-free Monte Carlo Policy Gradient |
| Computes | $V^*$ and a state-to-action map | 3 Q-values per visited state | 3 logits per updated state |
| Requires | Rules and reachable transition cache | Samples from step | Complete sampled episodes |
| Exploration | Enumerates model actions | Epsilon-greedy | Softmax sampling |
| Live robustness selection | Saved action or STRAIGHT fallback | Argmax; unseen zeros give LEFT | Logit argmax; unseen uniform probabilities give LEFT |
| Memory | BFS, $S\times A$ cache, and values during planning | $3S_{visited}$ numbers and state keys | $3S_{updated}$ numbers and an episode buffer |
| Convergence and variance | Bellman tolerance and cap; deterministic for the same model | Depends on visits, updates, and seed; the fixed budget does not guarantee convergence | Noisy gradient estimator; the fixed budget does not guarantee an optimum |
| Benchmark baseline wall time | 0.0227 s planning | 0.7214 s training | 1.2298 s training |
| Original benchmark greedy | 100% wins, reward 120 | 100%, 120 | 100%, 119.33 |
| Robustness starting / noise | 100% / 40% | 75% / 43.6% | 30% / 27.6% |
| Strength | Uses all reachable transitions | Learns at each step with a simple update | Represents a stochastic policy directly |
| Limitation | State explosion and uncovered states | Sample coverage and unseen ties | Gradient variance and unseen logits |

Different methods can agree on a route because they share the same rules and rewards. Matching outcomes or trajectories do not establish that two tables are identical or that loading is wrong. Planning and sampled training also perform different work, so wall times are specific to this implementation and machine.

## 11 Original Training and Experiments

run_training normalizes method names, rejects planner options for learners, and returns a TrainingResult. For the learning agents it creates a seeded agent and environment and writes per-episode logs and a training summary. Value Iteration returns planning diagnostics without gameplay training. model_io writes versioned JSON through a temporary file and validates schema, algorithm, configurations, state encoding, numeric values, and duplicate states. The frozen manifest adds hash and seed verification. main.py evaluate loads an existing artifact. The standalone evaluation.evaluate protocol trains before evaluating and should be distinguished from frozen replay.

| Directory | Seeds | Training / planning | Evaluation and purpose |
| --- | --- | --- | --- |
| results/experiments/original/ | 42–44 | 10,000 learning episodes according to the manifest, plus VI planning | 100 greedy episodes per run; pre-instrumentation archive with its own evaluation_runs.csv and manifest |
| baseline/ | 42–44 | 10,000 learning episodes and VI planning | 100 episodes per mode; VI/Q greedy, REINFORCE greedy and stochastic |
| tuning/ | 45–47 | 10,000 learning episodes per candidate | Q greedy and REINFORCE stochastic; coordinate-wise search |
| benchmark/baseline/ and benchmark/tuned/ | 48–50 | Paired runs with 10,000 learning episodes | Same seeds in both arms and 100 episodes per mode |
| Frozen robustness | 51–55 | Trained separately on Original; 10,000 learning episodes or VI planning | Held-out evaluation with 100 greedy episodes per group |

Tuning prioritizes success rate, then discounted return, then lower across-seed win SD; a full tie keeps the incumbent. All seven reported Q candidates reached 100% greedy success; selected settings remained alpha .1, epsilon decay .9995, and minimum epsilon .05. REINFORCE selected alpha .01 for 100% stochastic success versus 99.67% at .005, even though .005 had higher discounted return (65.503 versus 64.912). Benchmark settings therefore matched the defaults. Its two REINFORCE evaluation modes share each checkpoint but stochastic evaluation uses a separate RNG. Repeated greedy episodes do not create additional training seeds. [Experiment configurations and results](../results/experiments/) · [Runner](../training/experiments.py)

## 12 Original Results and Figures

The tables use the saved CSVs. Entries are mean ± sample standard deviation across seeds; win-rate deviations are in percentage points. Winning steps exclude unsuccessful episodes, and a method with no wins should be shown as N/A. The original archive has no discounted-return column. The five comparison figures under results/figures use the benchmark baseline. The archived seed-42 planner residual reached zero at sweep 18.

### Archived original runs

| Algorithm | Seeds | Return | Win % ? pp | Apples | Win steps | Time s |
| --- | --- | --- | --- | --- | --- | --- |
| Value Iteration | 3 | 120.00 ? 0.00 | 100.00 ? 0.00 | 3.00 ? 0.00 | 13.00 ? 0.00 | 0.0225 ? 0.0001 |
| Q-Learning | 3 | 120.00 ? 0.00 | 100.00 ? 0.00 | 3.00 ? 0.00 | 13.00 ? 0.00 | 0.6433 ? 0.0197 |
| REINFORCE | 3 | 120.00 ? 0.00 | 100.00 ? 0.00 | 3.00 ? 0.00 | 13.00 ? 0.00 | 1.1931 ? 0.0062 |

### baseline

| Algorithm | Mode | Seeds | Return | Discounted | Win % ? pp | Apples | Win steps | Time s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Value Iteration | greedy | 3 | 120.00 ? 0.00 | 67.764 ? 0.000 | 100.00 ? 0.00 | 3.00 ? 0.00 | 13.00 ? 0.00 | 0.0244 ? 0.0002 |
| Q-Learning | greedy | 3 | 120.00 ? 0.00 | 67.764 ? 0.000 | 100.00 ? 0.00 | 3.00 ? 0.00 | 13.00 ? 0.00 | 0.8236 ? 0.0093 |
| REINFORCE | greedy | 3 | 120.00 ? 0.00 | 67.764 ? 0.000 | 100.00 ? 0.00 | 3.00 ? 0.00 | 13.00 ? 0.00 | 1.6824 ? 0.0275 |
| REINFORCE | stochastic | 3 | 119.58 ? 0.73 | 67.530 ? 0.406 | 99.67 ? 0.58 | 3.00 ? 0.01 | 13.00 ? 0.00 | 1.6824 ? 0.0275 |

### benchmark/baseline

| Algorithm | Mode | Seeds | Return | Discounted | Win % ? pp | Apples | Win steps | Time s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Value Iteration | greedy | 3 | 120.00 ? 0.00 | 67.764 ? 0.000 | 100.00 ? 0.00 | 3.00 ? 0.00 | 13.00 ? 0.00 | 0.0227 ? 0.0007 |
| Q-Learning | greedy | 3 | 120.00 ? 0.00 | 67.764 ? 0.000 | 100.00 ? 0.00 | 3.00 ? 0.00 | 13.00 ? 0.00 | 0.7214 ? 0.0296 |
| REINFORCE | greedy | 3 | 119.33 ? 1.15 | 65.481 ? 3.954 | 100.00 ? 0.00 | 3.00 ? 0.00 | 13.67 ? 1.15 | 1.2298 ? 0.5037 |
| REINFORCE | stochastic | 3 | 119.33 ? 1.15 | 65.481 ? 3.954 | 100.00 ? 0.00 | 3.00 ? 0.00 | 13.67 ? 1.15 | 1.2298 ? 0.5037 |

### benchmark/tuned

| Algorithm | Mode | Seeds | Return | Discounted | Win % ? pp | Apples | Win steps | Time s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Value Iteration | greedy | 3 | 120.00 ? 0.00 | 67.764 ? 0.000 | 100.00 ? 0.00 | 3.00 ? 0.00 | 13.00 ? 0.00 | 0.0221 ? 0.0008 |
| Q-Learning | greedy | 3 | 120.00 ? 0.00 | 67.764 ? 0.000 | 100.00 ? 0.00 | 3.00 ? 0.00 | 13.00 ? 0.00 | 0.7084 ? 0.0145 |
| REINFORCE | greedy | 3 | 119.33 ? 1.15 | 65.481 ? 3.954 | 100.00 ? 0.00 | 3.00 ? 0.00 | 13.67 ? 1.15 | 1.2470 ? 0.5063 |
| REINFORCE | stochastic | 3 | 119.33 ? 1.15 | 65.481 ? 3.954 | 100.00 ? 0.00 | 3.00 ? 0.00 | 13.67 ? 1.15 | 1.2470 ? 0.5063 |

### Archived planner residuals

| Run | Sweeps | First residual | Penultimate residual | Final residual |
| --- | --- | --- | --- | --- |
| 42 | 18 | 110.0 | 48.4139335516942 | 0.0 |

![Environment Map](../results/figures/environment_map.png)

**Environment Map.** X ?Y ????? ?????? ???????? ??????? ????? ????? ???????? ??????. ?????? SNAKE-05. ???? error bars? ?? layout ?? ?????. ?? agents ??????? ??? ??????.

![Environment Flowchart](../results/figures/environment_flowchart.png)

**Environment Flowchart.** ???? reset?action?collision/growth?termination ?? SNAKE-05. ???? axes ?? error bars. ??? control flow ??? agent? ????? ?? ??? ?? trajectory.

![State Transition Diagram](../results/figures/state_transition.png)

**State Transition Diagram.** ????? SNAKE-05 ????? ??????. ??????? grid coordinates. ???? error bars ??? ??????? deterministic. ?????? ?? ????? Action Noise ?? ?? reachable states.

![Training Learning Curves](../results/experiments/baseline/figures/training_learning_curves.png)

**Training Learning Curves.** Instrumented baseline seeds 42?44. X=training episode? Y panels=reward ?win % ?apples. ???? trailing mean 100 episodes ?? seed mean? ???? shading across-seed sample SD. Q exploration ?????? ???? epsilon floor? RF ???? ???? ???????. smoothing ???? fluctuations? ??????? ????? ??????? ??? frozen eval.

![Value Iteration Convergence](../results/experiments/baseline/figures/value_iteration_convergence.png)

**Value Iteration Convergence.** Baseline VI planning. X=Bellman sweep? Y=max absolute value change. residual ??? ?run ?????? ???? error bars. 18 sweeps ???? residual ???? ?? ????? ?? model ?????? ???.

![Seed Variability](../results/experiments/baseline/figures/seed_variability.png)

**Seed Variability.** Instrumented baseline. X=method/mode? Y=sample SD ???? ??? win rate ?discounted return ?total reward ?episode length. ???? bars ??????? ????? ????? seed means. Greedy ???? ??? ??? trajectory? stochastic RF ???? ??????? 3 seeds ???????.

![Baseline versus Tuned](../results/experiments/benchmark/figures/baseline_vs_tuned.png)

**Baseline versus Tuned.** Paired benchmark seeds 48?50. X=method/mode? Y=mean episode reward ?? tuned-minus-baseline reward. ???? error bars. Deltas ??? ??? selected settings ?????? ??? defaults? ??? ?? ????? ?? ?? candidates ???????.

![Average Total Reward](../results/figures/evaluation_comparison.png)

**Average Total Reward.** SNAKE-19 benchmark baseline seeds 48?50. X=method/mode? Y=mean undiscounted return. ?1 sample SD ??? seed means. VI ?Q ??? 120 ?REINFORCE 119.33 ???? route ???? ?? seed 48. ?? Original start ?????.

![Success Rate](../results/figures/success_rate_comparison.png)

**Success Rate.** SNAKE-19 benchmark baseline. X=method/mode? Y=win %. Error bars sample SD ???? percentage points. ?????? rows 100% ???? SD ??? ??? ??? fixed start? ?? ?? proof of generalization.

![Food Collected](../results/figures/food_collected_comparison.png)

**Food Collected.** SNAKE-19 benchmark baseline. X=method/mode? Y=mean apples per episode. Error bars ?1 seed SD. ?????? ????? 3? ?????? ???? ????? ?? ??? score.

![Steps to Win](../results/figures/steps_to_win_comparison.png)

**Steps to Win.** SNAKE-19 benchmark baseline. X=method/mode? Y=mean steps conditional on wins. ?1 sample SD ?? seeds ???? ???? wins. REINFORCE seed 48 ????. ?????? ??????? ???????? ????? ????? ?? success.

![Training and Planning Time](../results/figures/training_time_comparison.png)

**Training and Planning Time.** SNAKE-19 benchmark baseline. X=method/mode? Y=wall-clock seconds? ?1 sample SD. VI ???? ?? graph ???????? stochastic/greedy REINFORCE ??? ??? ???????. ???????? ?????? ??????? ???? workload.

## 13 Optional Robustness Bonus

Generalization asks whether a policy still works after the environment distribution changes. Robustness here is the performance retained under specific shifts. Perfect performance on one training board does not establish generalization. The experiment freezes the policy, changes one factor at a time, and keeps the seed schedule, episode budget, and win condition aligned. Retraining on variants would test adaptation instead. The available backlog calls for variant design, frozen artifacts, reproducible evaluation, paired metrics, and failure analysis; the standalone course brief was unavailable.

## 14 SNAKE-26 Environment Variants

| Condition | Single change | Kept fixed |
| --- | --- | --- |
| Original | No change; experimental control | Approved start, deterministic execution, original rewards |
| Starting States | Four alternate starts | Board, obstacles, food rules, rewards, action semantics |
| Transition Dynamics / Action Noise | Requested action executes with 90% probability; each alternative has 5% | Original start, rewards, win/cap, frozen policies |
| Reward Schedule / Food Reward | Food +5; final apple +105 | Movement −1, collision −20, win bonus +100, state transitions and original start |

In [configs/robustness.py](../configs/robustness.py), make_environment selects the relevant configuration or ActionNoiseSnakeEnv. validate_starting_states checks bounds, distinct adjacent body cells, heading, obstacles, and food placement. BFS then verifies that a win is possible within the cap. Minimum win lengths are 11, 11, 14, and 14 steps for IDs 0–3. This checks the environment rules without changing the frozen action map.

```text
ID 0 RIGHT (H1,0 T0,0)     ID 1 DOWN (H4,1 T4,0)
T H . F .                  . . . F T
. # . . .                  . # . . H
. . . . .                  . . . . .
. . . # .                  . . . # .
. . . . .                  . . . . .

ID 2 LEFT (H2,4 T3,4)      ID 3 UP (H0,2 T0,3)
. . . F .                  . . . F .
. # . . .                  . # . . .
. . . . .                  H . . . .
. . . # .                  T . . # .
. . H T .                  . . . . .
```

The official start schedule is (episode_id - 1) % 4, so each ID appears 25 times per method and seed. A training seed selects a checkpoint; a Start ID selects a body configuration within the condition. Alternate starts were excluded from training. State coverage depends on the entire ordered body and food position, so a familiar head cell alone is insufficient.

Action Noise uses a dedicated random.Random instance. Of 20 equally likely draws, 18 execute the request and one executes each alternative. The wrapper records both actions and calls the regular step with the executed action. A mismatch is counted only when they differ. The same seed and action prefix give reproducible execution. In a recorded failure, an otherwise safe RIGHT request became LEFT and hit a wall. Food Reward subtracts five points per apple, including the third, without changing the action sequence of a fixed policy.

## 15 SNAKE-27 Frozen Policies

freeze_policies created fresh Original runs on seeds 51–55: 10,000 episodes for each learning run and planning for VI. Five seed labels support the comparison; deterministic VI runs are not independent random learners. The manifest records schema, environment, game and reward parameters, hyperparameters, methods, seeds, greedy mode, and unseen-state actions. Each entry includes method, seed, path, training episodes, and SHA-256, plus planner sweeps for VI. verify_manifest checks the complete grid; load_frozen_policy checks the source, hash, and original configuration. File hashes can differ because of metadata even when the action map is identical.

**Seed notation:** S1–S5 are ordinal labels. The current GUI displays the actual training seeds **51, 52, 53, 54, and 55** in its pixel font. These are separate from Start IDs.

| Algorithm | Training Seed | Ordinal | Artifact | Policy Type | State Coverage | Checkpoint Metadata |
| --- | --- | --- | --- | --- | --- | --- |
| Value Iteration | 51 | S1 | [value_iteration/seed_51.json](../results/robustness/policies/value_iteration/seed_51.json) | Action map | 381 | 18 sweeps; 0 episodes; greedy |
| Value Iteration | 52 | S2 | [value_iteration/seed_52.json](../results/robustness/policies/value_iteration/seed_52.json) | Action map | 381 | 18 sweeps; 0 episodes; greedy |
| Value Iteration | 53 | S3 | [value_iteration/seed_53.json](../results/robustness/policies/value_iteration/seed_53.json) | Action map | 381 | 18 sweeps; 0 episodes; greedy |
| Value Iteration | 54 | S4 | [value_iteration/seed_54.json](../results/robustness/policies/value_iteration/seed_54.json) | Action map | 381 | 18 sweeps; 0 episodes; greedy |
| Value Iteration | 55 | S5 | [value_iteration/seed_55.json](../results/robustness/policies/value_iteration/seed_55.json) | Action map | 381 | 18 sweeps; 0 episodes; greedy |
| Q-Learning | 51 | S1 | [q_learning/seed_51.json](../results/robustness/policies/q_learning/seed_51.json) | Q-table | 327 | 10,000 episodes; greedy |
| Q-Learning | 52 | S2 | [q_learning/seed_52.json](../results/robustness/policies/q_learning/seed_52.json) | Q-table | 329 | 10,000 episodes; greedy |
| Q-Learning | 53 | S3 | [q_learning/seed_53.json](../results/robustness/policies/q_learning/seed_53.json) | Q-table | 330 | 10,000 episodes; greedy |
| Q-Learning | 54 | S4 | [q_learning/seed_54.json](../results/robustness/policies/q_learning/seed_54.json) | Q-table | 323 | 10,000 episodes; greedy |
| Q-Learning | 55 | S5 | [q_learning/seed_55.json](../results/robustness/policies/q_learning/seed_55.json) | Q-table | 348 | 10,000 episodes; greedy |
| REINFORCE | 51 | S1 | [reinforce/seed_51.json](../results/robustness/policies/reinforce/seed_51.json) | Logits table | 226 | 10,000 episodes; greedy |
| REINFORCE | 52 | S2 | [reinforce/seed_52.json](../results/robustness/policies/reinforce/seed_52.json) | Logits table | 235 | 10,000 episodes; greedy |
| REINFORCE | 53 | S3 | [reinforce/seed_53.json](../results/robustness/policies/reinforce/seed_53.json) | Logits table | 253 | 10,000 episodes; greedy |
| REINFORCE | 54 | S4 | [reinforce/seed_54.json](../results/robustness/policies/reinforce/seed_54.json) | Logits table | 242 | 10,000 episodes; greedy |
| REINFORCE | 55 | S5 | [reinforce/seed_55.json](../results/robustness/policies/reinforce/seed_55.json) | Logits table | 222 | 10,000 episodes; greedy |

## 16 SNAKE-28 Robustness Evaluation

1. run_evaluation reads the manifest and validates every artifact before use. It rejects an existing output directory.
2. For each model and condition, make_environment constructs the environment and play_episode runs the FrozenGreedySelector. Evaluation seed is 100000 + episode ID − 1; Start ID is (episode ID − 1) modulo the number of starts. Every method uses the same schedule, with environment and policy RNGs kept separate.
3. Each row records method, mode, training seed, condition, episode, return, apples, success, steps, termination, unseen decisions, fallbacks, and changed actions. The cap is 60 and a win requires three apples. VI uses STRAIGHT on a miss, while the learned agents count unseen decisions without recording VI fallbacks.
4. Each failure trace records states, requested and executed actions, rewards, and the result. replay_failure runs the recorded actions with the same RNG seed. Verification checks the expected grid, duplicates, counts, configuration, model snapshots, and hashes before and after.

| Path relative to `results/robustness/` | Responsibility |
| --- | --- |
| policies/ | Manifest and 15 inference artifacts |
| evaluation/ | Official evaluation_episodes.csv, evaluation_config.json, and failure_traces.jsonl.gz |
| smoke/ | 240 episodes, four per group; operational smoke test |
| evaluation-replay/ | 6,000 rerun rows from the same schedule; reproducibility check |
| figures/ | Four official comparison PNGs |
| comparison_report.md | Markdown tables from the same aggregation |
| comparison_summary.csv | 12 greedy method–condition summaries |
| metrics_by_seed.csv | 60 seed–method–condition summaries |

The official CSV contains $3\times5\times4\times100=6000$ episodes and the gzip contains **1,419** failure traces. Smoke and replay records are separate from the official sample. [Protocol and trace replay](robustness_evaluation.md)

## 17 SNAKE-29 Robustness Metrics and Visualization

aggregate_episodes validates the episode grid, calculates a mean per training seed, and then computes the overall mean and sample standard deviation of those seed means:

$$
\bar x=\frac1n\sum_{i=1}^n x_i,\qquad s=\sqrt{\frac{\sum_i$x_i-\bar x$^2}{n-1}},\qquad
\Delta_i=x_i^{variant}-x_i^{original}.
$$

$x_i$ is the mean for seed $i$ and $n=5$. Deltas compare the variant with Original for the same seed. Return change is in reward units and success change is $100\Delta_i$ percentage points. A drop from 100% to 40% is −60 pp. Each aggregate row contains 500 episodes, and each seed-level cell contains 100. Error bars show ±1 sample SD rather than a confidence interval. Diagnostics include collision, truncation, apples, steps, unseen states, fallbacks, and action noise.

| Algorithm | Condition | Episodes | Return ? SD | Success % ? pp | Return ? ? SD | Success ? ? SD pp |
| --- | --- | --- | --- | --- | --- | --- |
| Value Iteration | Original | 500 | 120.00 ? 0.00 | 100.00 ? 0.00 | 0.00 ? 0.00 | 0.00 ? 0.00 |
| Value Iteration | Starting States | 500 | 120.00 ? 0.00 | 100.00 ? 0.00 | 0.00 ? 0.00 | 0.00 ? 0.00 |
| Value Iteration | Action Noise | 500 | 39.41 ? 0.00 | 40.00 ? 0.00 | -80.59 ? 0.00 | -60.00 ? 0.00 |
| Value Iteration | Food Reward | 500 | 105.00 ? 0.00 | 100.00 ? 0.00 | -15.00 ? 0.00 | 0.00 ? 0.00 |
| Q-Learning | Original | 500 | 120.00 ? 0.00 | 100.00 ? 0.00 | 0.00 ? 0.00 | 0.00 ? 0.00 |
| Q-Learning | Starting States | 500 | 84.90 ? 0.22 | 75.00 ? 0.00 | -35.10 ? 0.22 | -25.00 ? 0.00 |
| Q-Learning | Action Noise | 500 | 44.40 ? 3.60 | 43.60 ? 3.29 | -75.60 ? 3.60 | -56.40 ? 3.29 |
| Q-Learning | Food Reward | 500 | 105.00 ? 0.00 | 100.00 ? 0.00 | -15.00 ? 0.00 | 0.00 ? 0.00 |
| REINFORCE | Original | 500 | 119.60 ? 0.89 | 100.00 ? 0.00 | 0.00 ? 0.00 | 0.00 ? 0.00 |
| REINFORCE | Starting States | 500 | 21.30 ? 15.21 | 30.00 ? 11.18 | -98.30 ? 14.99 | -70.00 ? 11.18 |
| REINFORCE | Action Noise | 500 | 21.51 ? 6.70 | 27.60 ? 4.77 | -98.09 ? 6.28 | -72.40 ? 4.77 |
| REINFORCE | Food Reward | 500 | 104.60 ? 0.89 | 100.00 ? 0.00 | -15.00 ? 0.00 | 0.00 ? 0.00 |

**Per-seed outcomes.** ?? ???? return / success? 100 episodes ??? ????. ??? per-seed deltas ???? diagnostics ?? [metrics_by_seed.csv](../results/robustness/metrics_by_seed.csv).

| Algorithm | Condition | 51 | 52 | 53 | 54 | 55 |
| --- | --- | --- | --- | --- | --- | --- |
| Value Iteration | Original | 120.00 / 100.00% | 120.00 / 100.00% | 120.00 / 100.00% | 120.00 / 100.00% | 120.00 / 100.00% |
| Value Iteration | Starting States | 120.00 / 100.00% | 120.00 / 100.00% | 120.00 / 100.00% | 120.00 / 100.00% | 120.00 / 100.00% |
| Value Iteration | Action Noise | 39.41 / 40.00% | 39.41 / 40.00% | 39.41 / 40.00% | 39.41 / 40.00% | 39.41 / 40.00% |
| Value Iteration | Food Reward | 105.00 / 100.00% | 105.00 / 100.00% | 105.00 / 100.00% | 105.00 / 100.00% | 105.00 / 100.00% |
| Q-Learning | Original | 120.00 / 100.00% | 120.00 / 100.00% | 120.00 / 100.00% | 120.00 / 100.00% | 120.00 / 100.00% |
| Q-Learning | Starting States | 85.00 / 75.00% | 85.00 / 75.00% | 85.00 / 75.00% | 84.50 / 75.00% | 85.00 / 75.00% |
| Q-Learning | Action Noise | 44.05 / 43.00% | 44.06 / 43.00% | 44.15 / 43.00% | 39.82 / 40.00% | 49.92 / 49.00% |
| Q-Learning | Food Reward | 105.00 / 100.00% | 105.00 / 100.00% | 105.00 / 100.00% | 105.00 / 100.00% | 105.00 / 100.00% |
| REINFORCE | Original | 120.00 / 100.00% | 120.00 / 100.00% | 118.00 / 100.00% | 120.00 / 100.00% | 120.00 / 100.00% |
| REINFORCE | Starting States | 14.50 / 25.00% | 14.75 / 25.00% | 14.00 / 25.00% | 48.50 / 50.00% | 14.75 / 25.00% |
| REINFORCE | Action Noise | 20.34 / 27.00% | 23.35 / 29.00% | 15.37 / 24.00% | 16.45 / 23.00% | 32.06 / 35.00% |
| REINFORCE | Food Reward | 105.00 / 100.00% | 105.00 / 100.00% | 103.00 / 100.00% | 105.00 / 100.00% | 105.00 / 100.00% |

![Official mean return](../results/robustness/figures/mean_return.png)

**Mean Return Comparison.** X is condition, color identifies the method, and Y is mean undiscounted reward. The bars use official episodes and show ±1 sample SD across five seeds. Food Reward can reduce return while leaving success and steps unchanged. VI's zero SD with noise reflects identical policies and a shared RNG schedule, even though individual noisy episodes differ.

![Official success rate](../results/robustness/figures/success_rate.png)

**Success Rate Comparison.** X is condition and Y is the percentage of wins. Sample SD is expressed in percentage points. All methods reach 100% on Original and Food Reward. Start shifts and changed actions separate the methods. The five labels alone do not establish inferential confidence.

![Official paired return change](../results/robustness/figures/return_change.png)

**Return Change.** X is condition, and Y is variant minus Original reward. SD is calculated from paired differences. Original is the zero reference and the −15 for Food Reward follows mechanically from the reward change. Use successful outcomes and route measures alongside this plot.

![Official paired success change](../results/robustness/figures/success_change.png)

**Success Rate Change.** X is condition and Y is change in percentage points. Error bars are the SD of matched-seed differences. VI retains success on Starting States, while noise reduces success for all three methods. These are descriptive results for this test schedule.

## 18 Robustness Analysis and Failure Cases

All methods reach 100% on Original. VI and Q return 120, while REINFORCE returns 119.60 because of seed 53. On Starting States, VI leads at 100%, followed by Q at 75% and REINFORCE at 30%. Under Action Noise, the ordering changes to Q at 43.6%, VI at 40%, and REINFORCE at 27.6%. Food Reward preserves 100% success and reduces each method's return by 15. Averaging success retention equally across the three variants gives VI 80.00%, Q 72.87%, and REINFORCE 52.53%. Removing the reward-only shift preserves that ordering at 70.00%, 59.30%, and 28.80%. REINFORCE has the largest drops on both disruptive shifts. Coverage, differing actions, and actual noise can all contribute. These are local rankings and do not establish significance for the small noise gap.

**Case 1 — Q-Learning, Starting States.** Training seed 51, evaluation RNG 100001, episode 2, start ID 1. Body [(4,1),(4,0)] faces DOWN and food is at (3,0). The unseen state gives zero Q-values and the tie resolves to LEFT. Requested and executed LEFT turn east into (5,1), causing a one-step wall collision and return −20, with no VI fallback. REINFORCE makes the same choice here from equal probabilities.

**Case 2 — Value Iteration, Action Noise.** Training seed 51, evaluation RNG 100000, episode 1, initial body [(1,2),(0,2)] facing RIGHT, food (3,0). At step 7 STRAIGHT was replaced with RIGHT. At step 12 the head was at (4,4) facing DOWN, and requested RIGHT became LEFT, sending it east into (5,4). It finished with two apples, 12 steps, return −9, and no unseen decisions or fallbacks. The failure was caused by changed execution. [Official gzip JSONL](../results/robustness/evaluation/failure_traces.jsonl.gz) · [Trace replay commands](robustness_evaluation.md#reproduction)

Unseen-state handling affects the comparison. VI's STRAIGHT fallback can survive alternate start ID 1, whereas the learners' LEFT tie-break crashes immediately. The fallback is part of the evaluated policy interface and offers no general safety guarantee. Training exploration affects coverage, but a larger table does not by itself guarantee robustness.

## 19 SNAKE-31 Unified CLI and GUI

main.py dispatches train, evaluate, robustness, and demo. Only demo imports Pygame for playback. DemoSession loads the manifest, verifies the selected artifact, resets the environment, and constructs the selector. DemoView renders the live board, the My starving snake branding, Pixelify Sans, and logo. advance(elapsed_ms) separates simulation timing from rendering, with defaults of five steps per second and 60 FPS. The dashboard reports apples, steps, rewards, RNG seed, action changes, and Ready, Running, Paused, Won, collision, step-limit, or unavailable-model status.

The robustness GUI is the single interactive interface. The legacy mode switch and model-launch path were removed, while Original remains an experimental control. demo --robustness is an alias. Demo rejects --model-dir and --experiment-dir; train and evaluate still accept --model-dir. Selecting a method or seed reloads the policy and resets playback, and Start checks the artifact again. Keys 1/2/3 select VI/Q/REINFORCE, Space starts or pauses, R resets, and Esc quits. Starting States opens at ID 0. Reset, R, and Next Start State cycle through all four starts; selecting a method or seed preserves the active Start ID. Other conditions reset to the original body. [Current CLI](../main.py) · [GUI](../visualization/renderer.py)

## 20 Live Policy Inspector

| Field | Meaning in the implementation |
| --- | --- |
| Loaded seed / model filename / SHA-256 | Artifact identity after loader verification, with the first 12 file-hash characters shown |
| Policy mode / Demo RNG seed | Greedy inference; the demo RNG controls the environment independently of training |
| Covered / Unseen / Greedy / Fallback | Current-state preview; VI uses its map or STRAIGHT, while the learning agents use argmax |
| Last requested / executed | Previous step's decision before and after the wrapper; distinct from the next preview |
| Q-values | LEFT/STRAIGHT/RIGHT values from peek_values |
| REINFORCE probabilities | Softmax of checkpoint logits; the panel shows probabilities while the checkpoint retains the logits |
| Unseen states / VI fallbacks | Counts actual decisions; every VI fallback is unseen, but an unseen decision is not necessarily a VI fallback |

inspect reads lookups, peek_values, or probabilities and computes the greedy action without sampling, advancing RNGs, incrementing counters, or inserting table entries. The last action remains visible after termination, with no next-action preview. These are the actual initial-state values for seed 51:

- **Value Iteration:** action map ???? `STRAIGHT`.
- **Q-Learning:** `Q=(-20.0, 67.763947, 59.206649)` ?????? LEFT/STRAIGHT/RIGHT? STRAIGHT ???? ????.
- **REINFORCE:** `logits=(-3.813966, 6.565156, -2.75119)`? ????? `p=(3.1e-05, 0.999879, 9e-05)`? greedy STRAIGHT.

## 21 Frozen Policy Audit

All 15 artifacts were checked for method, seed, hash, and configuration. To compare learned contents separately from metadata, the audit canonicalized the saved state entries. VI has one unique action map, Q-Learning has five distinct Q-tables, and REINFORCE has five distinct logit tables. Pairwise denominators sum the intersections of the ten seed pairs. Greedy agreement does not imply equal values or equal sampling probabilities.

| Method | Coverage for seeds 51–55 | Common to all / union | Pairwise greedy agreement on shared states | Starting States matching trajectories |
| --- | --- | ---: | ---: | ---: |
| Value Iteration | 381, 381, 381, 381, 381 | 381 / 381 | 3810 / 3810 | 1000 / 1000 |
| Q-Learning | 327, 329, 330, 323, 348 | 284 / 371 | 1984 / 3102 | 550 / 1000 |
| REINFORCE | 226, 235, 253, 242, 222 | 144 / 337 | 790 / 1866 | 500 / 1000 |

The 1,000 trajectory comparisons are ten seed pairs times 100 matched episodes. On start ID 0, Q seeds 51–54 share a route and seed 55 takes another. On ID 3, REINFORCE has four distinct routes across five seeds. Both learners can fail immediately on ID 1 by taking LEFT, while VI takes its fixed STRAIGHT fallback and wins. Matching behavior can therefore be expected even when checkpoints load correctly. [Full audit with per-condition agreement](frozen_policy_audit.md)

## 22 REINFORCE Debugging Investigation

The investigation drove the real Windows SDL interface through Start, Reset, and the selection controls and compared all 2,000 REINFORCE episodes against the official schedule. All **712 saved REINFORCE failure traces** matched step for step; they are a subset of the 1,419 official failures across all methods. Checkpoint decoding, state encoding, Softmax, and greedy mapping were checked on 1,178 saved entries. The inspector matched requested actions without changing logits or RNG. An apparent immediate stop after Start can be a real one-step terminal episode, as on alternate start ID 1.

| Condition | Seed 51 | Seed 52 | Seed 53 | Seed 54 | Seed 55 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 100% | 100% | 100% | 100% | 100% |
| Starting States | 25% | 25% | 25% | 50% | 25% |
| Action Noise | 27% | 29% | 24% | 23% | 35% |
| Food Reward | 100% | 100% | 100% | 100% | 100% |

On Original, seed 53 wins in 15 steps for return 118. Each other seed wins in 13 steps for return 120. The investigation found no runtime defect. Regression tests were added for Start, inspector behavior, and official episode parity without changing decisions. [Debugging evidence](frozen_policy_audit.md#reinforce-gui-parity-check)

## 23 Development History

These are backlog IDs, which need not match GitHub issue numbers. The table records additions and changes supported by the available evidence. The bonus is local work, so no GitHub merge is claimed without evidence.

| Backlog | Work and files | Before → after and reason | Evidence |
| --- | --- | --- | --- |
| 01 | Scaffold and dependency files | Established project structure | 81ff4ac |
| 02 | configs/settings.py and game rules | Shared configuration replaced scattered parameters | bcd2c33 |
| 03 | environment core | live deterministic board/step/reset | `53baddb` |
| 04 | environment/game.py and transition API | Shared transition rules became available to the planner without changing live state | 6403c6f |
| 05 | Environment tests, documentation, and diagrams | Verified growth through termination | 4aab0e4 |
| 06 | Reachable BFS in agents/value_iteration.py | Enumerated states from approved starts | 1b52830 bundle |
| 07 | Transition model cache | Reused deterministic outcomes between sweeps | Same bundle |
| 08 | Bellman solver | Computed values and residuals from the graph | Same bundle |
| 09 | Policy extraction and convergence | Produced an action map after convergence | Same bundle |
| 10 | VI tests and documentation | Made planner outputs verifiable | Same bundle and test_value_iteration.py |
| 11 | `agents/q_learning.py` | model-free TD agent | `4a60c15` |
| 12 | Trajectories and returns in implementation history | Added trajectory collection and discounted rewards; the archived title labels ID 12 epsilon-greedy, which is also present in Q-Learning | 1f81781 and archived title |
| 13 | training/train.py | Unified orchestration and metrics | cdf1816 |
| 14 | training/model_io.py | Versioned reusable checkpoints; SHA-256 verification came later | 49f51fb |
| 15 | Q-Learning docs and tests | Verified updates, ties, and unseen states | 40b6a85 |
| 16 | tabular Softmax | logits/probabilities/sampling | `35bb851` |
| 17 | REINFORCE update | Applied policy gradients to Monte Carlo trajectories | ba98c95 |
| 18 | visualization/plots.py | Generated convergence curves and safely saved PNGs | e2258bf, 3dbe76d |
| 19 | Comparison figures and plot tests | Built report figures for five metrics from saved CSVs | [SNAKE-19](../reports/algorithm_comparison.md#snake-19-report-figures) |
| 20 | REINFORCE docs and tests | Verified returns and updates | e1becbb |
| 21 | visualization/renderer.py, UI tests, and assets | Added Pygame saved-policy playback, branding, and directional eyes | caf179a, 6666c5b |
| 22 | `evaluation/evaluate.py` | unified eval records | `7649332` |
| 23 | main.py and integration tests | Unified the project CLI | e2464be, merged in 2866930 |
| 24 | README and handoff scope | Requested an execution guide; no root README is present locally | Backlog and local command documentation |
| 25 | Final submission scope | Core assembly and contribution sign-off; this guide does not establish submission | Backlog and [contribution record](contribution_log.md) |
| 26 | `configs/robustness.py`, env wrapper, variant tests | one-factor conditions + reachability | [Variant evidence](robustness_variants.md) |
| 27 | training/freeze_policies.py, selector, and manifest tests | Verified the integrity and mapping of 15 checkpoints | [Freeze evidence](frozen_policies.md) |
| 28 | evaluation/robustness.py, tests, and raw artifacts | Recorded 6,000 matched rollouts and replayed failures | [Evaluation evidence](robustness_evaluation.md) |
| 29 | `evaluation/robustness_metrics.py`, plots, tests | per-seed and paired tables/figures | [Output](../results/robustness/comparison_report.md) |
| 30 | docs/robustness.md and contribution evidence | Analyzed rankings, failures, and reproducibility | [Bonus report](robustness.md) |
| 31 | `main.py` + renderer and CLI/GUI tests | robustness headless dispatch + unified frozen GUI | [Unified GUI](robustness.md#unified-cli-and-pygame-demonstration) |

**Debug milestones.** The earlier pipeline audit recorded three tool issues: total planning time repeated on each residual row, argument filtering that could drop options, and a decoder that coerced invalid coordinates. The current pipeline separates run time from residual history, forwards supported options, and rejects invalid coordinates. The enriched baseline reproduced the greedy outcomes of the archive on seeds 42–44. The audit found no reason to change movement rules or Bellman mathematics. [Pipeline audit](../reports/experiment_pipeline.md#audit-and-original-results)

The Starting States GUI used to pass the same Start ID on every reset. Reset, R, and Next Start State now wrap through the starts and render the actual environment state. The official evaluator already used its own correct schedule of 25 episodes per ID per group. The seed audit found no checkpoint-reuse defect. The live inspector exposes loading and previews. Legacy modes were removed while Original remains a condition. REINFORCE parity checks explained the unseen LEFT failures without changing the policy. The five comparison figures use the saved CSVs.

## 24 Testing and Reproducibility

**Unit tests** cover transitions, environment behavior, settings, BFS and Bellman convergence, TD updates, Softmax, and policy gradients. **Integration tests** cover model encoding and rejected inputs, training metrics, evaluation, CLI dispatch, and experiments. **Regression tests** cover isolated variants, frozen manifests, evaluation scheduling and traces, paired metrics, plotting, the GUI inspector, seed switching, and parity with official REINFORCE episodes.

Deterministic tests fix starts, seeds, and actions for repeatability without replacing training-variability analysis. Some tests train small disposable fixtures; they do not retrain official checkpoints or write official results. --basetemp confines pytest temporary files to a known directory. On Windows, permissions or open files can cause access errors. Keep important files outside that directory because pytest may clear it.

**Latest verification:** ??? run ???? 371 passed ?3 ????? PermissionError ????? ????? temporary fixtures ?? test_evaluate.py. ????? ??? basetemp ?? --tb=short ??????? ????: **374 passed in 44.54 s**. ???? ????? ?????????? ?? artifacts ???????.

## 25 Run the Project on Windows

Open the repository in VS Code with code . if available. Use the existing virtual environment; if it is missing, create it with Python 3.12. Verification used Python 3.12.5. Install requirements only when needed. If PowerShell policy blocks activation, invoke the virtual environment's Python by its full path.

```powershell
code .
if $-not (Test-Path .\.venv\Scripts\python.exe)$ { py -3.12 -m venv .venv }
# When packages are missing
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\Activate.ps1
python main.py demo
python main.py demo --robustness
python main.py demo --help
```

Use --variant transition_dynamics for Action Noise. The following commands load frozen policies for inference. Smoke and full runs write to fresh folders, and metrics and plots read CSV data into scratch output folders. In the GUI, choose an algorithm, training seed, and condition, and use Next Start State to repeat a scenario.

```powershell
python main.py demo --variant transition_dynamics --seed 51 --demo-seed 100000
$work = Join-Path '.venv' ('snake-review-' + [guid]::NewGuid().ToString('N'))
python main.py robustness --policy-dir results/robustness/policies --smoke --output-dir "$work/smoke"
python main.py robustness --policy-dir results/robustness/policies --output-dir "$work/evaluation"
python -m evaluation.robustness_metrics --input "$work/evaluation/evaluation_episodes.csv" --output-dir "$work/analysis"
python -m visualization.plots --evaluation-summary results/experiments/benchmark/baseline/evaluation_summary.csv --output-dir "$work/original-figures"
python -m pytest -v --basetemp=".venv/pytest-temp"
```

To view existing plots, open results/figures or results/robustness/figures in VS Code. Headless robustness evaluation writes raw episodes, traces, and configuration; analysis writes the two CSV summaries and PNGs. python -m evaluation.robustness is equivalent to main robustness, and python -m visualization.renderer opens the same GUI. --policy-dir points to the manifest directory; --seed chooses the training seed and --demo-seed chooses the environment RNG. --fps and --steps-per-second control playback. Robustness accepts policy-dir, output-dir, and smoke, with 100 official or four smoke episodes per group. Legacy demo --model-dir and --experiment-dir are rejected. Single-model evaluate accepts model or model-dir, algorithm, episodes, seed, and output-dir.

```powershell
# Load an existing benchmark model only
python main.py evaluate --algorithm q_learning --model results/experiments/benchmark/baseline/runs/q_learning/seed_48/models/q_learning.json --episodes 100 --seed 48 --output-dir "$work/single-evaluation"
# Training examples, only if you deliberately want new artifacts
python main.py train --algorithm q_learning --episodes 10000 --seed 51 --model-dir "$work/new-models" --metrics-dir "$work/new-training"
python main.py train --algorithm value_iteration --max-iterations 10000 --model-dir "$work/new-planner" --metrics-dir "$work/new-planning"
```

training.experiments --mode supports smoke, baseline, tune, benchmark, plots, and freeze. Benchmark requires --config for the selected settings. Plots needs an existing experiment directory passed as --output-dir and can write inside it, so use a copy if archived bytes must be preserved. Freeze creates new artifacts under a locked seed protocol. It is unnecessary when reproducing evaluation from saved checkpoints. The older standalone evaluation.evaluate trains first; main.py evaluate loads an existing artifact.

## 26 Practical GUI Demonstrations

Open Original or select a condition from the top row. All scenarios use greedy playback and demo RNG 100000 unless stated otherwise. Reset advances the Start ID in Starting States. Check the inspector and actual loaded seed before pressing Start.

| Demo | Algorithm / Training Seed | Condition / Start | Verified behavior and what to explain |
| --- | --- | --- | --- |
| Successful baseline | VI 51, Q 51, REINFORCE 51 | Original / 0 | Each takes 13 steps for return 120. Different learning mechanisms can produce the same reward. |
| Seed similarity | VI 51 then 55 | Original or same Starting States ID | Same action map; metadata can produce different file hashes. |
| Real trajectory change | Q 51 then 55 | Starting States / 0 | Routes diverge even though both can win. Compare actions and positions. |
| All four starts | VI 51 | Starting States / 0→1→2→3→0 | Use Next Start State or R; compare head and heading in the inspector. |
| Immediate unseen failure | REINFORCE 51 | Starting States / 1 | Uniform probabilities and a relative LEFT produce a one-step wall collision. |
| Fixed fallback | VI 51 | Starting States / 1 | Unseen and STRAIGHT; one fallback and a 13-step win. |
| Action replacement | VI 51 | Action Noise / 0, RNG 100000 | STRAIGHT becomes RIGHT at step 7; RIGHT becomes LEFT at step 12 and causes a wall collision. |
| Same behavior, lower return | VI 51 | Original then Food Reward / 0 | Both win in 13 steps; return drops from 120 to 105 because each apple pays five fewer points. |
| Compare inspectors | Q 51 then REINFORCE 51 | Original / 0 | Q shows unnormalized values; REINFORCE shows Softmax probabilities. Preview and last executed action are different fields. |
| REINFORCE seed route | REINFORCE 51 then 53 | Original / 0 | 13 steps and return 120 versus 15 steps and return 118; both win. |

## 27 Limitations and Future Improvements

**Current limits.** The small original grid has one deterministic start. Ordered body and food keys grow quickly with board size. Learned tables have incomplete coverage, and unseen-state rules affect performance. Training sampling and action noise introduce variability. Greedy robustness does not assess stochastic REINFORCE. Reward units differ in the reward-only variant. Five training seeds are a limited sample, and identical VI maps with zero SD do not guarantee performance elsewhere. Logging and wall times depend on the machine. The evidence covers this board and these shifts.

**Future work only.** Test larger boards and more diverse training starts with separate held-out splits. Compare greedy and stochastic policies with uncertainty estimates. Include remaining time if planning for a finite-horizon objective, or investigate local features for function approximation while checking whether they preserve Markov information. Deep RL may improve scalability but needs controlled evaluation and compute. Test safer fallbacks separately from the already reported fixed fallback.

## 28 Viva Questions and Answers

### Environment and fundamentals

1. **Why use Snake?** Movement changes the body and escape routes, so the problem is sequential and involves delayed rewards even on a small grid.
2. **What does the agent optimize?** Expected discounted return. The rewards favor collecting three apples quickly without colliding.
3. **What is in a state?** The head-to-tail body order and current food position determine the deterministic transition.
4. **Why omit a separate heading field?** The first two body coordinates determine heading. Storing it independently risks inconsistency.
5. **Why include food in the state?** The same body and action can produce different growth and reward if the food moves.
6. **How is score computed?** Current length minus two, because each apple adds one cell.
7. **Does LEFT always mean west?** It is relative to the heading. From DOWN, a left turn increases x.
8. **Why is reverse unavailable?** The action space explicitly contains only three relative moves.
9. **Can moving into the old tail collide?** The cell can be legal on a non-growth step because the tail vacates it. On growth it stays.
10. **What if preferred food is on the body?** spawn_food chooses the first free cell in row-major order to preserve determinism.
11. **When does an episode begin and end?** It begins at reset and ends at a win, collision, or external truncation.
12. **Why is the time limit outside the planning MDP?** The live wrapper owns the timer. Include remaining time in the state to optimize a fixed finite horizon explicitly.
13. **What is the difference between P and R?** P specifies successor probabilities; R assigns transition rewards.
14. **Why is movement rewarded with −1?** Longer routes accumulate more penalty when their other outcomes are equal.
15. **Why is the final apple worth +110 rather than +109?** The step pays food plus the win bonus. The ordinary movement penalty is a separate outcome.
16. **How do 13 steps yield 120?** Ten normal moves, two nonfinal apples, and one final apple give −10 + 20 + 110.
17. **Are success and return the same?** Success is binary. A longer winning route can reduce return while preserving success.
18. **Why is the discounted return lower here?** The delayed win bonus receives less weight. The measured route gives about 67.764 instead of 120.

### Algorithms and mathematics

19. **Why is VI model-based?** It evaluates each action using the transition and reward model without sampled training.
20. **Why use BFS from approved starts?** It limits the computed table to reachable configurations instead of enumerating illegal or unreachable tuples.
21. **Why cache transitions?** Edges stay fixed across sweeps, so caching avoids repeating the rule calculation for each value update.
22. **What is synchronous versus in-place updating?** A synchronous sweep reads a fixed previous value table, so a newly computed value cannot affect later states in the same sweep.
23. **What does delta mean in VI?** It is the largest absolute value change in a sweep, separate from the reward.
24. **Does tolerance guarantee an optimal policy on all variants?** It is a stopping condition for the specified original model; the variants are outside that planning model.
25. **Does VI plan during playback?** It reads the saved action map and uses a fixed STRAIGHT fallback on a miss.
26. **Why do identical VI maps have different file hashes?** The full artifact includes seed metadata. Comparing sorted entries isolates the action map.
27. **What makes Q-Learning model-free?** It updates from observed transitions without enumerating P.
28. **Why is Q-Learning off-policy?** Its behavior can be epsilon-greedy while the update target uses the greedy maximum in the next state.
29. **What is a TD error?** The temporary target minus the old estimate; it determines the update's direction and magnitude.
30. **Why remove bootstrap at a terminal state?** The episode is over, so later state values do not contribute to its return.
31. **How do alpha and gamma differ?** Alpha scales an update; gamma controls how strongly future rewards affect the target.
32. **Why keep an epsilon floor of .05?** It preserves training exploration. Frozen greedy evaluation ignores epsilon.
33. **Does unseen Q evaluation insert a row?** peek_values only returns zeros. Training uses a separate insertion path.
34. **Why can different Q-tables both choose STRAIGHT?** Argmax depends on the order of values rather than their exact magnitudes.
35. **Is this REINFORCE a neural network?** It is a dictionary of three logits per state, updated directly.
36. **Why subtract the maximum in Softmax?** It preserves probability ratios and makes the largest exponential 1, avoiding overflow.
37. **What distribution do equal logits produce?** Uniform thirds. Greedy selects the first action; stochastic selection samples.
38. **Why is REINFORCE Monte Carlo?** Its return-to-go uses rewards observed through the end of the sample, without a successor value estimate.
39. **Why include an extra gamma-to-the-t term in the gradient?** Return-to-go discounts from time t; the objective from the initial state also discounts the contribution of that decision.
40. **Why accumulate before updating?** Every gradient should refer to the fixed policy that generated the trajectory.
41. **Do the displayed REINFORCE probabilities make GUI playback random?** The panel shows Softmax probabilities while playback selects the largest logit without sampling.
42. **What does logged entropy mean?** It measures spread. Uniform probabilities have higher entropy than a distribution concentrated on one action.
43. **What happens with a negative REINFORCE return?** The sign reverses that visit's contribution, and the overall update combines all visited returns.
44. **Why was VI faster here?** The model is small and cached, and convergence took 18 sweeps. A larger board can change that comparison.

### Experiments and robustness

45. **Original archive versus baseline?** The original is pre-instrumentation; baseline uses the unified pipeline for seeds 42–44.
46. **Why separate tuning seeds 45–47 from benchmark seeds?** It avoids selecting and judging settings on the same runs.
47. **Why did .01 beat .005 in REINFORCE tuning?** Win rate was the first criterion. A discounted-return-first ranking might favor .005.
48. **Did the tuned benchmark change the settings?** The selected configuration matched defaults. Matching outcomes are expected; wall times can vary.
49. **Do 100 episodes mean 100 models?** No. They are measurements within a checkpoint; robustness has five checkpoints per method.
50. **What is the unit of SD?** A per-seed mean. Sample SD divides by n−1 and is not a confidence interval.
51. **Why use paired deltas?** They compare each variant against Original for the same checkpoint, controlling for differences between training seeds.
52. **How do you report 40% instead of 100%?** As a decline of 60 percentage points relative to Original.
53. **What is a frozen policy?** A verified Original artifact read without updates or new planning during evaluation and playback.
54. **Why avoid training on the variants?** That would measure adaptation. The current design measures robustness without adaptation.
55. **Where do the 6,000 records come from?** Three methods × five seeds × four conditions × 100 episodes. Smoke and replay are separate.
56. **How do Start ID and training seed differ?** Start ID selects an environment body configuration; training seed identifies a checkpoint.
57. **How were alternate starts validated?** Geometry checks and BFS establish legality and reachability within the cap. A legal start does not guarantee a win under a frozen policy.
58. **Why use modulo for start scheduling?** It gives each of the four starts exactly 25 episodes per group.
59. **Why a separate RNG for Action Noise?** It isolates the perturbation from policy sampling and aligns the environment schedule across comparisons.
60. **Will every episode have 10% changed actions?** No. It is a per-step probability, so realized rates vary with samples and route length.
61. **Why does Food Reward lower return without lowering success?** The same three apples each pay five fewer reward points; the rules and policy inference stay fixed.
62. **Who wins Original?** All methods tie on success. VI and Q score 120 mean return, versus REINFORCE at 119.60 in the frozen runs.
63. **Who leads under Noise?** Q leads on observed success at 43.6%, compared with VI at 40%. This describes the sample.
64. **Which method is best overall?** VI leads at 80% under the mean-success-retention criterion. Noise alone produces a different ranking.
65. **Why does the VI failure trace total −9?** Nine normal moves contribute −9, two apples +20, and the wall collision −20. The executed action differed from the request.
66. **Why do Q and REINFORCE fail so quickly at start ID 1?** The state is unseen and the tie chooses relative LEFT into the wall on their first real step.

### GUI, testing and challenging follow-ups

67. **Does the inspector alter results?** It previews the policy. Only playback executes a step and updates counters or the relevant RNG.
68. **Why can requested and executed actions differ from the highlight?** They are the previous step's actions; the highlight previews the next decision from the current state.
69. **How was REINFORCE Start verified?** GUI playback was checked on 2,000 matched episodes, including 712 saved failure traces with identical actions, states, and reasons.
70. **Why can Start look like it stopped immediately?** Some episodes terminate on their first action. Check the step counter and collision status.
71. **What changed in Reset?** The GUI formerly reused one start index. Reset, R, and Next Start State now wrap through all starts; the official scheduler was already correct.
72. **Unit test versus integration test?** A unit test checks a rule or update in isolation; integration checks how the CLI, loader, selector, and environment work together.
73. **Does a matching hash prove compatibility?** It proves byte integrity. The loader separately checks schema, configuration, method, seed, and state encoding.
74. **How do you reproduce results without training?** Load the verified policy directory, run robustness into a fresh output directory, and analyze its CSV.
75. **Why evaluate if a screenshot shows a win?** A screenshot shows one episode. Evaluation verifies the protocol, coverage, group counts, and variability.
76. **What limits scaling to a larger board?** Ordered-body state counts grow rapidly, so model caches, tables, and sampling requirements expand.
77. **Are all failures caused by unseen states?** No. Noise can replace a safe action, and a known state's policy can choose a risky route.
78. **Could the GUI replan on unseen states?** That is a possible separate experiment, but it changes the policy and comparison. Current playback uses the declared fixed fallback.

## 29 Quick Revision Sheet

- **Board:** 5×5; head (1,2), tail (0,2), RIGHT; obstacles (1,1) and (3,3); food (3,0)→(4,2)→(0,4); win at three apples; cap 60.
- **Rewards:** move −1; collision −20; food +10 or +5; bonus 100; final apple 110 or 105. No cap penalty. Original 13-step win gives 120.
- **Equations:** $G_t=r_{t+1}+\gamma G_{t+1}$. VI $V=\max(r+\gamma(1-d)V')$. Q $Q\gets Q+\alpha(r+\gamma(1-d)\max Q'-Q)$. REINFORCE `alpha * gamma**t * G[t] * (onehot - probabilities)`.
- **Knobs:** gamma .95; VI tolerance 10⁻⁵, cap 10000, archived 381 states / 1143 transitions / 18 sweeps. Q uses alpha .1 and epsilon 1/.9995/.05. REINFORCE uses alpha .01 and zero initial logits. 10,000 learning episodes per seed.
- **Seeds:** Original/baseline 42–44; tuning 45–47; benchmark 48–50; frozen 51–55; evaluation RNG 100000–100099. 100 official episodes per method–seed–condition, 6,000 total.
- **Anchor results:** Benchmark greedy 100% for all methods (returns 120/120/119.33). Frozen Original 100%; Starting States 100/75/30; Noise 40/43.6/27.6; Food Reward 100% with −15 return. Overall retention 80/72.87/52.53.
- **Failure examples:** Alternate ID 1 gives unseen LEFT for Q and REINFORCE and a STRAIGHT fallback for VI. Noise episode 1 for seed 51 replaces RIGHT with LEFT at step 12 and ends at −9. Inspection previews rather than executes actions.
- **Files:** environment/game.py for rules; agents/ for algorithms; training/model_io.py for artifacts; evaluation/robustness.py for records; evaluation/robustness_metrics.py for analysis; visualization/renderer.py for the GUI. Check the policy manifest and official evaluation_episodes.csv.
- **Commands:** python main.py demo; python main.py robustness --smoke --output-dir <fresh-dir>; python main.py robustness --output-dir <fresh-dir>; python -m pytest -v --basetemp=".venv/pytest-temp".
