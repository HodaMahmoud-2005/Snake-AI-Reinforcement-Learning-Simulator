# SNAKE-26 held-out environment variants

Use `configs.robustness.make_environment(condition, seed=42)` to construct fresh environments for evaluation. The default condition is `original`. The existing training, CLI, and GUI entry points continue to construct their usual environments.

All four conditions use a 5×5 board, obstacles at `(1, 1)` and `(3, 3)`, an initial length of two, a three-apple goal, and a 60-step cap. They share the `SnakeState` representation and relative actions LEFT, STRAIGHT, and RIGHT. Preferred food cells are `(3, 0)`, `(4, 2)`, and `(0, 4)`, in that order. The shared food placement function uses the first free cell in row-major order when a preferred cell is unavailable.

| Condition | Start distribution | Live action execution | Move / collision / food / win bonus / final apple |
|---|---|---|---|
| `original` | Head `(1, 2)`, tail `(0, 2)`, RIGHT | Requested action | −1 / −20 / 10 / 100 / 110 |
| `starting_states` | Uniform over the four alternatives below | Requested action | −1 / −20 / 10 / 100 / 110 |
| `transition_dynamics` | Original start | Requested action 90%, each alternative 5% | −1 / −20 / 10 / 100 / 110 |
| `reward_schedule` | Original start | Requested action | −1 / −20 / 5 / 100 / 105 |

### Starting states

| Start index | Head | Tail | Heading | Initial food | Shortest win |
|---|---|---|---|---|---:|
| 0 | `(1, 0)` | `(0, 0)` | RIGHT | `(3, 0)` | 11 steps |
| 1 | `(4, 1)` | `(4, 0)` | DOWN | `(3, 0)` | 11 steps |
| 2 | `(2, 4)` | `(3, 4)` | LEFT | `(3, 0)` | 14 steps |
| 3 | `(0, 2)` | `(0, 3)` | UP | `(3, 0)` | 14 steps |

Create one environment per agent with the same evaluation seed and call `reset()` once per episode to replay the same sequence of start indices across agents. Starts are sampled with replacement. For exact balancing, pass `start_index` explicitly in a common schedule. The default seed is 42. Passing a seed to `reset` restarts the random stream.

The validator checks body length, unique cells, bounds, obstacle clearance, orthogonal adjacency, heading, and initial food placement. Breadth-first search calls the shared deterministic transition resolver and checks for a win within the live cap. It returns only the shortest win lengths and has no policy inputs or outputs. Reachability establishes that the environment permits a win. A frozen policy can still fail from an alternative start.

### Action noise

A dedicated `random.Random` instance draws one integer from 0 through 19 per valid live step. Draws 0–17 preserve the request. Draws 18 and 19 choose the two remaining actions in action-space order. The subclass delegates execution to `SnakeEnv.step` and adds integer `requested_action` and `executed_action` fields to the returned step information. Explicitly seeded resets restart the action stream independently of start selection. The inherited planning transition stays deterministic.

### Reproduce the checks

From the repository root on Windows, run:

```powershell
.\.venv\Scripts\python.exe -m pytest -v --basetemp=".venv/pytest-temp" tests/test_robustness_variants.py tests/test_snake_env.py tests/test_transition.py tests/test_environment_integration.py
.\.venv\Scripts\python.exe -m pytest -v --basetemp=".venv/pytest-temp"
```
