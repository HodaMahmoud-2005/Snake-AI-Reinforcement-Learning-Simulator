# REINFORCE Policy Gradient — Implementation and Validation

**Project** Snake AI Reinforcement Learning Simulator
**Contribution owner** Jowairya (@jowairyakassem)
**Backlog items** SNAKE-16, SNAKE-12, SNAKE-17, SNAKE-20
**Code** `agents/reinforce.py` · **Tests** `tests/test_reinforce.py`

## 1. Policy (SNAKE-16)

The policy is tabular: every full `SnakeState(body, food)` owns three logits, one per relative action (`LEFT`, `STRAIGHT`, `RIGHT`).

```text
pi(a | s) = exp(z[s, a] - max_b z[s, b]) / sum_b exp(z[s, b] - max_b z[s, b])
```

Subtracting the maximum logit leaves the result unchanged but keeps every exponent at or below zero, so large logits (e.g. 1000) cannot overflow. Unseen states behave as if all logits equal `initial_logit` (default 0, i.e. uniform). Reading probabilities never creates a table entry; entries are created only when an update touches a state.

`sample_action` draws from the distribution with a seeded `random.Random`, so equal seeds give equal action sequences. `greedy_action` returns the highest-logit action for the shared evaluation protocol, breaks exact ties in `LEFT, STRAIGHT, RIGHT` order, and neither consumes random numbers nor mutates the table.

## 2. Trajectories and returns (SNAKE-12)

`collect_episode(env, policy)` records `(s_t, a_t, r_t)` from the real `SnakeEnv` until it terminates (collision or win) or truncates (60-step limit). The policy is only read during collection; parameters change afterwards. Rewards are copied exactly as the environment returns them.

Discounted reward-to-go is computed backwards with the shared gamma (0.95):

```text
G_t = r_t + gamma * G_(t+1),      G_T = 0
```

Hand example (gamma = 0.5, rewards 1, 2, 3): `G_2 = 3`, `G_1 = 2 + 0.5·3 = 3.5`, `G_0 = 1 + 0.5·3.5 = 2.75`.

## 3. Update rule (SNAKE-17)

For a tabular Softmax, `∂ log pi(a|s) / ∂ z[s, b] = 1[b = a] − pi(b|s)`. The implemented update is the discounted REINFORCE gradient estimate:

```text
z <- z + alpha * sum_t gamma^t * G_t * grad_z log pi(a_t | s_t)
```

The `gamma^t` factor makes this the gradient of the discounted objective from the start state; some implementations omit it, which changes the weighting of late steps but not the sign of any update. Gradients for the whole episode are accumulated against the unchanged policy and applied once. `alpha` defaults to `RL_CONFIG.reinforce_alpha` (0.01) and is configurable. Returns are checked for equal length with the states and actions and for finiteness.

## 4. Exploration through sampling

REINFORCE has no epsilon schedule. Exploration comes from sampling actions from `pi`. An initially uniform policy explores broadly, and exploration shrinks as logits grow and the distribution sharpens. Evaluation uses `greedy_action`, so evaluation is deterministic.

## 5. Variance

The sampled return `G_t` is a single-rollout Monte Carlo estimate, so gradients are unbiased but noisy. There is no baseline, so a stretch of all-negative rewards (every move costs −1) pushes down every action taken, including good ones, until a rare positive reward arrives. Expect noisy learning curves, sensitivity to the seed and a need for many episodes. Variance across independent runs should be reported in SNAKE-22.

## 6. Truncation treatment

True termination (collision, win) ends the return at the last reward. When the live environment truncates at the step limit, the return is the finite sampled return over the steps actually taken: no bootstrapping from a value estimate and no extra penalty. This matches the environment, which adds no truncation reward. Because the 60-step limit lives outside the state, the policy cannot see the remaining time, so the learned policy optimises an uncapped discounted objective, as Value Iteration does.

## 7. Validation (SNAKE-20)

| Acceptance criterion | Tests |
| --- | --- |
| Softmax normalization | `test_softmax_normalization`, `test_softmax_known_values` |
| Numerical stability | `test_softmax_numerical_stability`, `test_softmax_shift_invariance`, `test_softmax_rejects_invalid` |
| Consistent unseen-state initialization | `test_unseen_states_initialize_consistently`, `test_custom_initial_logit`, `test_state_keys_are_full_states` |
| Seeded sampling | `test_sampling_reproducible_with_seed`, `test_sampling_follows_probabilities`, `test_collection_reproducible_with_seed`, `test_training_reproducible_with_seeds` |
| Greedy selection | `test_greedy_action_and_tie_breaking`, `test_greedy_is_pure` |
| Discounted returns (hand-calculated) | `test_discounted_returns_hand_calculated`, `test_discounted_returns_default_gamma`, `test_discounted_returns_edge_cases` |
| Real-environment trajectories | `test_collect_winning_episode_on_real_env`, `test_collect_collision_episode`, `test_collect_stops_on_truncation`, `test_collection_keeps_policy_fixed` |
| Gradient direction and values | `test_log_softmax_gradient_values`, `test_log_softmax_gradient_matches_finite_difference`, `test_gradient_direction_positive_return`, `test_gradient_direction_negative_return`, `test_update_hand_calculated`, `test_gradients_accumulate_before_update`, `test_discount_weight_applied_per_timestep` |
| Alignment, logging, truncation | `test_alignment_validation`, `test_update_logs_real_rewards_and_success`, `test_truncated_trajectory_uses_finite_sampled_return` |

Run: `python -m pytest tests/test_reinforce.py -v` and `python -m pytest -v` for the full suite.

Evidence: paste the pytest output into the PR description. Peer review and contribution log entries are still pending.

## 8. Limitations

- The table grows with every visited state; no generalisation between similar states.
- No baseline, so high variance (section 5).
- `train_reinforce` returns per-episode logs only. Plotting (SNAKE-18) and the unified pipeline (SNAKE-13) consume them.
- Persistence of logits is SNAKE-14's job; `policy.logits` is a plain `dict[SnakeState, list[float]]`.

## Experiment diagnostics

Each episode logs the length-weighted mean policy entropy over visited states in nats, measured from the fixed pre-update policy, as well as the accumulated gradient L2 norm, updated states, learned states, and the sampled discounted episode return. The search compares vanilla REINFORCE learning rates, with stochastic evaluation as its selection policy. See [Experiment pipeline](experiment_pipeline.md).
