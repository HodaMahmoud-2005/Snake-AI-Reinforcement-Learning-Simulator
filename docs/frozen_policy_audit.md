# Frozen-policy seed audit

## Mapping and learned contents

All 15 manifest entries passed validation for method, training seed, configuration, file SHA-256, and loaded contents. Each seed button selects the corresponding `<algorithm>/seed_<training-seed>.json`. The inspector now verifies and loads that checkpoint immediately on selection and shows its training seed, filename, and first 12 characters of the file hash. Starting playback verifies the file again. The hash identifies the artifact, including its metadata.

For the content comparison, we sorted the saved entries by encoded state and excluded the top-level metadata and training seed. Coverage counts unique states in the saved table. Pairwise agreement compares all ten seed pairs on the intersection of the two tables. A differing entry means the stored action or at least one number in the stored value vector differs. The saved scalar parameter block was identical within each method.

| Algorithm | States at seeds 51–55 | States shared by all five / union | Distinct learned tables | Differing entries on shared pair states | Same greedy action on shared pair states |
| --- | --- | ---: | ---: | ---: | ---: |
| Value Iteration | 381, 381, 381, 381, 381 | 381 / 381 | 1 | 0 / 3,810 | 3,810 / 3,810 |
| Q-Learning | 327, 329, 330, 323, 348 | 284 / 371 | 5 | 2,928 / 3,102 | 1,984 / 3,102 |
| REINFORCE | 226, 235, 253, 242, 222 | 144 / 337 | 5 | 1,838 / 1,866 | 790 / 1,866 |

## Matched rollout comparison

We replayed 100 episodes per condition and seed in memory with the saved policies and the existing evaluation schedule. Episode IDs 1–100 use environment RNG seeds 100000–100099 across all five policies. The alternative starts cycle through IDs 0–3, giving each start 25 episodes per seed. A full match requires the same states, requested actions, and executed actions for the episode. Requested-action agreement at a shared decision compares two policies only when they encounter the same state at the same step of the matched episode. The 1,000 episode comparisons per row are ten seed pairs times 100 episodes; deterministic repeats do not increase the number of training runs.

| Algorithm | Condition | Matching trajectories and action sequences | Same request at shared decisions | Episodes identical across all five |
| --- | --- | ---: | ---: | ---: |
| Value Iteration | Original | 1,000 / 1,000 | 13,000 / 13,000 | 100 / 100 |
| Value Iteration | Starting States | 1,000 / 1,000 | 13,000 / 13,000 | 100 / 100 |
| Value Iteration | Action Noise | 1,000 / 1,000 | 10,860 / 10,860 | 100 / 100 |
| Value Iteration | Food Reward | 1,000 / 1,000 | 13,000 / 13,000 | 100 / 100 |
| Q-Learning | Original | 300 / 1,000 | 7,500 / 8,600 | 0 / 100 |
| Q-Learning | Starting States | 550 / 1,000 | 5,875 / 6,425 | 25 / 100 |
| Q-Learning | Action Noise | 303 / 1,000 | 6,286 / 7,268 | 4 / 100 |
| Q-Learning | Food Reward | 300 / 1,000 | 7,500 / 8,600 | 0 / 100 |
| REINFORCE | Original | 100 / 1,000 | 2,400 / 3,400 | 0 / 100 |
| REINFORCE | Starting States | 500 / 1,000 | 1,350 / 1,875 | 25 / 100 |
| REINFORCE | Action Noise | 87 / 1,000 | 1,805 / 2,793 | 0 / 100 |
| REINFORCE | Food Reward | 100 / 1,000 | 2,400 / 3,400 | 0 / 100 |

Value Iteration has one deterministic action map across all five artifacts. On alternative start ID 1, each copy uses the fixed STRAIGHT fallback once and still wins. Both learned methods start at an unseen state on ID 1, choose LEFT by the equal-value or equal-probability tie-break, and hit a wall on the first step. Q-Learning and REINFORCE therefore look identical across their own seeds at that start. Their routes do diverge elsewhere. On ID 0 Q-Learning seeds 51–54 use one route and seed 55 uses another. On ID 3 REINFORCE uses four distinct routes among its five seeds. Equal episode rewards and step counts can also come from different routes, as Q-Learning demonstrates on Original.

## Outcomes by seed

Each cell reports mean return / mean steps / wins out of 100 / unseen decisions / Value Iteration fallbacks. The inspector's next-action preview does not count as a decision.

| Algorithm | Condition | 51 | 52 | 53 | 54 | 55 |
| --- | --- | --- | --- | --- | --- | --- |
| Value Iteration | Original | 120.0 / 13 / 100 / 0 / 0 | 120.0 / 13 / 100 / 0 / 0 | 120.0 / 13 / 100 / 0 / 0 | 120.0 / 13 / 100 / 0 / 0 | 120.0 / 13 / 100 / 0 / 0 |
| Value Iteration | Starting States | 120.0 / 13 / 100 / 25 / 25 | 120.0 / 13 / 100 / 25 / 25 | 120.0 / 13 / 100 / 25 / 25 | 120.0 / 13 / 100 / 25 / 25 | 120.0 / 13 / 100 / 25 / 25 |
| Value Iteration | Action Noise | 39.41 / 10.86 / 40 / 0 / 0 | 39.41 / 10.86 / 40 / 0 / 0 | 39.41 / 10.86 / 40 / 0 / 0 | 39.41 / 10.86 / 40 / 0 / 0 | 39.41 / 10.86 / 40 / 0 / 0 |
| Value Iteration | Food Reward | 105.0 / 13 / 100 / 0 / 0 | 105.0 / 13 / 100 / 0 / 0 | 105.0 / 13 / 100 / 0 / 0 | 105.0 / 13 / 100 / 0 / 0 | 105.0 / 13 / 100 / 0 / 0 |
| Q-Learning | Original | 120.0 / 13 / 100 / 0 / 0 | 120.0 / 13 / 100 / 0 / 0 | 120.0 / 13 / 100 / 0 / 0 | 120.0 / 13 / 100 / 0 / 0 | 120.0 / 13 / 100 / 0 / 0 |
| Q-Learning | Starting States | 85.0 / 10 / 75 / 25 / 0 | 85.0 / 10 / 75 / 25 / 0 | 85.0 / 10 / 75 / 25 / 0 | 84.5 / 10.5 / 75 / 25 / 0 | 85.0 / 10 / 75 / 25 / 0 |
| Q-Learning | Action Noise | 44.05 / 11.33 / 43 / 0 / 0 | 44.06 / 11.32 / 43 / 0 / 0 | 44.15 / 11.34 / 43 / 0 / 0 | 39.82 / 10.67 / 40 / 0 / 0 | 49.92 / 11.94 / 49 / 2 / 0 |
| Q-Learning | Food Reward | 105.0 / 13 / 100 / 0 / 0 | 105.0 / 13 / 100 / 0 / 0 | 105.0 / 13 / 100 / 0 / 0 | 105.0 / 13 / 100 / 0 / 0 | 105.0 / 13 / 100 / 0 / 0 |
| REINFORCE | Original | 120.0 / 13 / 100 / 0 / 0 | 120.0 / 13 / 100 / 0 / 0 | 118.0 / 15 / 100 / 0 / 0 | 120.0 / 13 / 100 / 0 / 0 | 120.0 / 13 / 100 / 0 / 0 |
| REINFORCE | Starting States | 14.5 / 4.5 / 25 / 50 / 0 | 14.75 / 4.25 / 25 / 25 / 0 | 14.0 / 5 / 25 / 50 / 0 | 48.5 / 8.5 / 50 / 50 / 0 | 14.75 / 4.25 / 25 / 25 / 0 |
| REINFORCE | Action Noise | 20.34 / 10.72 / 27 / 82 / 0 | 23.35 / 9.87 / 29 / 22 / 0 | 15.37 / 11.9 / 24 / 28 / 0 | 16.45 / 9.63 / 23 / 42 / 0 | 32.06 / 10.06 / 35 / 9 / 0 |
| REINFORCE | Food Reward | 105.0 / 13 / 100 / 0 / 0 | 105.0 / 13 / 100 / 0 / 0 | 103.0 / 15 / 100 / 0 / 0 | 105.0 / 13 / 100 / 0 / 0 | 105.0 / 13 / 100 / 0 / 0 |

## REINFORCE GUI parity check

A Windows SDL run drove the GUI's actual REINFORCE, seed, Start, and Reset controls. Across all five checkpoints and four conditions, the 2,000 episodes matched the official CSV for return, apples, steps, termination reason, unseen decisions, fallback count, and action-noise count. The live GUI trajectories matched an evaluator replay, including all 712 REINFORCE failure traces saved in the official gzip file. The inspector preview agreed with the requested action, and checking it left the learned logits and RNG unchanged.

All five policies won 100 out of 100 Original episodes. Seed 53 won in 15 steps for return 118. The other seeds won in 13 steps for return 120. The Food Reward condition also gave 100 wins per seed. In Starting States, seeds 51–55 won 25, 25, 25, 50, and 25 episodes, respectively. Under Action Noise they won 27, 29, 24, 23, and 35.

Alternative start ID 1 is unseen for all five REINFORCE checkpoints. Its equal initial logits produce a uniform distribution, so greedy selection requests LEFT on the first step. With a DOWN heading at `(4, 1)`, that requests a move east to `(5, 1)`, causing a wall collision. This can make playback appear to stop immediately after Start. A known state can also lead to a collision when its highest-logit action is unsafe, and action noise can turn a safe request into a collision. The GUI reads the frozen policy as saved, and these outcomes match the evaluator. The regression suite now checks Start, the inspector, and official episode parity across all five seeds and four conditions.
