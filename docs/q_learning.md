# Q-Learning Agent

## Overview

The project implements tabular Q-Learning. The agent stores action values in a Q-table indexed by the full state representation.

The agent uses epsilon-greedy action selection to balance exploration and exploitation.

## Temporal-Difference Update

For a nonterminal transition, the Q-value update is:

\[
Q(s,a) \leftarrow Q(s,a) + \alpha
\left[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\right]
\]

Where:

- `s` is the current state.
- `a` is the selected action.
- `r` is the observed reward.
- `s'` is the next state.
- `alpha` is the learning rate.
- `gamma` is the discount factor.

For a true terminal transition, the target is the immediate reward:

\[
target = r
\]

The update does not bootstrap from a future state after true termination.

A truncated transition is not equivalent to true termination. When the environment marks a transition as truncated rather than terminated, the update can bootstrap from the next-state Q-values.

## Exploration Schedule

The agent uses epsilon-greedy action selection.

- With probability `epsilon`, it selects a random action.
- Otherwise, it selects an action with the highest estimated Q-value.
- The exploration rate decays according to the configured decay factor and is bounded by the configured minimum epsilon.

The actual hyperparameter values are defined in `configs/settings.py`. This configuration is the source of truth for the learning rate, discount factor, initial epsilon, minimum epsilon, epsilon decay, and random seed.

## Unseen States

A state may be encountered before it has an entry in the Q-table. The agent uses its default Q-values for such states. The tests verify unseen-state handling and check that state lookup does not cause unintended table changes.

## Limitations

- Tabular Q-Learning stores values for individual states and does not generalize through function approximation.
- Learning depends on the state representation and reward configuration.
- Epsilon-greedy exploration does not guarantee that every useful state-action pair will be visited.
- Results depend on the environment, random seed, and number of training episodes.
- A finite training run does not guarantee an optimal policy.

## Test Evidence

Run the focused tests:

```powershell
python -m pytest tests/test_q_learning.py -q
```

Run the complete test suite:

```powershell
python -m pytest -q
```

The focused tests cover hand-calculated ordinary and terminal TD updates, epsilon behavior, decay limits, unseen states, and the distinction between truncation and true termination.


## Experiment diagnostics

The experiment logs include the epsilon used during the episode, Q-table size, update count, and mean and maximum absolute TD error in reward units. They also record the discounted sampled return. The tuning search varied alpha, epsilon decay and the epsilon floor and retained the original settings on a tie. Greedy evaluation keeps deterministic action order. See [Experiment pipeline](experiment_pipeline.md).
