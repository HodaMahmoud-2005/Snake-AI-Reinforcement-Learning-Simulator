# Issue #21 — My starving snake Pygame interface

[Issue #21](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/issues/21) calls for an interactive demonstration of the shared Snake environment. Its acceptance criteria cover drawing the real board, selecting and playing all three saved policies, providing start and reset controls, displaying episode statistics, keeping rendering optional and independently timed, and testing rendering, controls, and integration. The implementation also supports pause and resume.

![My starving snake running in a native Windows Pygame window](images/issue-21-pygame-interface.png)

## Interface and architecture

- [`visualization/renderer.py`](../visualization/renderer.py) contains the optional entry point. `DemoSession` holds playback and timing state. It takes actions from the saved policy and applies them through `SnakeEnv.step()`. `DemoView` renders the live grid, obstacles, food, and snake, and routes input back to the session.
- The renderer draws at up to **60 FPS**. A separate elapsed-time accumulator schedules agent actions at **five steps per second** by default. Pausing freezes the simulation clock while the window remains responsive.
- The title and window caption read **My starving snake**. The [uploaded logo](../assets/logo.png) appears beside the title and serves as the window icon. The bundled [Pixelify Sans](../assets/fonts/PixelifySans.ttf) font is distributed with its [SIL Open Font License](../assets/fonts/OFL.txt). A bright green head with directional eyes distinguishes the head from the teal body.
- The stats panel shows score, apples collected, the last action's reward, cumulative reward, step count, and game status. Status includes ready, running, paused, win, collisions, step limit, and model errors.
- [`tests/test_game_ui.py`](../tests/test_game_ui.py) tests branded assets, directional eyes, board rendering, policy selection and playback, controls, step timing, and unusable artifacts.

## Generate the three model files on Windows

`run_training()` returns a policy or agent. The corresponding `save_*` function in `training.model_io` writes versioned JSON. Paste this PowerShell block from the repository root. It trains only missing models and checks all three with the existing loader. Value Iteration uses the default planning settings. Q-Learning and REINFORCE each use 10,000 episodes and seed 42. Training CSVs are written to temporary staging within `models/` and removed on completion. The `models/` directory is intentionally ignored by Git.

```powershell
@'
from pathlib import Path
from tempfile import TemporaryDirectory

from training.model_io import (
    load_model,
    save_q_learning_agent,
    save_reinforce_policy,
    save_value_iteration_policy,
)
from training.train import run_training

models = Path("models")
models.mkdir(exist_ok=True)
jobs = (
    ("value_iteration", save_value_iteration_policy, {}),
    ("q_learning", save_q_learning_agent, {"episodes": 10_000}),
    ("reinforce", save_reinforce_policy, {"episodes": 10_000}),
)

with TemporaryDirectory(prefix="snake-demo-", dir=models) as directory:
    staging = Path(directory)
    for method, save, options in jobs:
        target = models / f"{method}.json"
        if not target.exists() and not target.is_symlink():
            result = run_training(method, seed=42, output_dir=staging / "metrics", **options)
            candidate = staging / target.name
            save(result.policy, candidate)
            load_model(candidate)
            try:
                candidate.rename(target)  # Windows refuses to replace an existing file.
            except FileExistsError:
                pass
        print(f"Loaded {target}: {type(load_model(target)).__name__}")
'@ | python -B -
```

## Launch and controls

From the repository root in PowerShell:

```powershell
python -m visualization.renderer
```

For a different model directory, use `python -m visualization.renderer --model-dir 'C:\path\to\models'`. The renderer expects `value_iteration.json`, `q_learning.json`, and `reinforce.json`. It checks model compatibility with the active environment. Value Iteration uses the saved state-action mapping. Q-Learning and REINFORCE choose greedy actions from their saved parameters.

Click an algorithm or press **1**, **2**, or **3** for Value Iteration, Q-Learning, or REINFORCE, respectively. Click **Start** to begin or resume, **Pause** to hold the episode, and **Reset** to restore the board and counters. **Space** toggles start or pause, **R** resets, and **Esc** quits.

## Verification and limitations

| Windows test command | Result |
| --- | --- |
| `python -B -m pytest -q -p no:cacheprovider tests/test_game_ui.py` | 14 passed in 1.35 seconds |
| `python -B -m pytest -q -p no:cacheprovider` | 218 passed in 1.93 seconds |

The model-generation block was exercised in a clean temporary working directory and run again to verify that it retained the generated models. Automated playback through `DemoSession` verified the following results using the generated files.

| Policy | Outcome | Steps | Apples | Cumulative reward |
| --- | --- | ---: | ---: | ---: |
| Value Iteration | Win | 13 | 3 | 120 |
| Q-Learning | Win | 13 | 3 | 120 |
| REINFORCE | Win | 13 | 3 | 120 |

The native Windows window was opened and visually checked for the title, uploaded logo, pixel font, and green head with visible eyes. The screenshot above records that run. Mohamed (`@vexon-016`) also confirmed successful manual testing. Earlier smoke checks verified that training completed without importing Pygame. These playback results cover the one deterministic default board and start state. Generalization requires separate evaluation.

## Contribution evidence

- [`caf179a`](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/commit/caf179a) added the Pygame renderer, saved-policy playback, and UI tests.
- [`6666c5b`](https://github.com/HodaMahmoud-2005/Snake-AI-Reinforcement-Learning-Simulator/commit/6666c5b) added the branding, logo, licensed font, and directional eyes.
- The test results, native screenshot, and confirmed manual demo provide evidence for the team contribution record.

## Load an experiment seed

```powershell
python main.py --experiment-dir results/experiments/benchmark/tuned --seed 48
```

The renderer loads each algorithm from its own run directory and uses the existing greedy playback controls.
