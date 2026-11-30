"""Play saved Snake policies with `python -m visualization.renderer`.

Use the save functions in training.model_io to write the policies returned by
training.train.run_training. Name the files value_iteration.json,
q_learning.json and reinforce.json and place them in models/ or --model-dir.
"""

import argparse
from pathlib import Path

import pygame

from agents.q_learning import QLearningAgent
from agents.reinforce import SoftmaxPolicy
from agents.value_iteration import select_action
from environment import SnakeEnv
from training.model_io import load_model


DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
ALGORITHMS = {
    "value_iteration": ("Value Iteration", dict),
    "q_learning": ("Q-Learning", QLearningAgent),
    "reinforce": ("REINFORCE", SoftmaxPolicy),
}
OUTCOMES = {
    "win": "Won",
    "wall_collision": "Wall collision",
    "obstacle_collision": "Obstacle collision",
    "self_collision": "Self collision",
    "step_limit": "Step limit reached",
}

WINDOW_SIZE = (920, 600)
BACKGROUND = "#101820"
PANEL = "#192630"
CELL = "#253744"
OBSTACLE = "#91A1AC"
BODY = "#42AD82"
HEAD = "#A6EAC6"
FOOD = "#FF9B78"
TEXT = "#F1F6F5"
MUTED = "#B3C4CE"
ACCENT = "#A6EAC6"


class DemoSession:
    """Track playback and delegate all game state changes to SnakeEnv."""

    def __init__(self, env, model_dir, *, steps_per_second=5):
        if not steps_per_second > 0:
            raise ValueError("steps_per_second must be positive")
        self.env = env
        self.model_dir = Path(model_dir)
        self.algorithm = "value_iteration"
        self.step_interval = 1000 / steps_per_second
        self.reset()

    def select_algorithm(self, algorithm):
        if algorithm not in ALGORITHMS:
            raise ValueError(f"Unknown demo algorithm: {algorithm}")
        if algorithm != self.algorithm:
            self.algorithm = algorithm
            self.reset()

    def reset(self):
        self.env.reset()
        self.policy = None
        self.status = "Ready"
        self.error = None
        self.last_reward = 0.0
        self.elapsed_ms = 0.0

    def start(self):
        if self.status == "Running":
            return
        if self.status == "Paused":
            self.status = "Running"
            return
        if self.env.done:
            self.reset()

        label, policy_type = ALGORITHMS[self.algorithm]
        path = self.model_dir / f"{self.algorithm}.json"
        try:
            policy = load_model(
                path, game_config=self.env.config, reward_config=self.env.rewards
            )
            if not isinstance(policy, policy_type):
                raise ValueError(f"The file is not a {label} policy.")
        except ValueError as error:
            self.status = "Model unavailable"
            self.error = f"{path.name}: {error}"
            return
        self.policy = policy
        self.error = None
        self.status = "Running"

    def pause(self):
        if self.status == "Running":
            self.status = "Paused"

    def advance(self, elapsed_ms):
        if self.status != "Running":
            return
        self.elapsed_ms += elapsed_ms
        while self.elapsed_ms >= self.step_interval and self.status == "Running":
            self.elapsed_ms -= self.step_interval
            state = self.env.get_state()
            if self.algorithm == "value_iteration":
                try:
                    action = select_action(state, self.policy)
                except KeyError:
                    self.status = "Policy incomplete"
                    self.error = "The Value Iteration policy has no action for this state."
                    return
            else:
                action = self.policy.greedy_action(state)

            _, self.last_reward, terminated, truncated, info = self.env.step(action)
            if terminated or truncated:
                reason = info["termination_reason"]
                self.status = OUTCOMES.get(reason, "Episode ended")


class DemoView:
    """Draw the environment and route mouse and keyboard controls."""

    def __init__(self):
        self.title_font = pygame.font.SysFont("segoeui", 32, bold=True)
        self.font = pygame.font.SysFont("segoeui", 20)
        self.small_font = pygame.font.SysFont("segoeui", 15)
        self.algorithm_buttons = {
            algorithm: pygame.Rect(24 + index * 181, 75, 173, 40)
            for index, algorithm in enumerate(ALGORITHMS)
        }
        self.controls = {
            label: pygame.Rect(586 + index * 105, 458, 97, 42)
            for index, label in enumerate(("Start", "Pause", "Reset"))
        }

    def handle_event(self, event, session):
        if event.type == pygame.KEYDOWN:
            keys = (pygame.K_1, pygame.K_2, pygame.K_3)
            if event.key in keys:
                session.select_algorithm(tuple(ALGORITHMS)[keys.index(event.key)])
            elif event.key == pygame.K_SPACE:
                if session.status == "Running":
                    session.pause()
                else:
                    session.start()
            elif event.key == pygame.K_r:
                session.reset()
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for algorithm, bounds in self.algorithm_buttons.items():
                if bounds.collidepoint(event.pos):
                    session.select_algorithm(algorithm)
                    return
            for label, bounds in self.controls.items():
                if bounds.collidepoint(event.pos):
                    if label == "Start":
                        session.start()
                    elif label == "Pause":
                        session.pause()
                    else:
                        session.reset()
                    return

    def _text(self, surface, text, position, *, font=None, color=TEXT):
        surface.blit((font or self.font).render(text, True, color), position)

    def _button(self, surface, bounds, label, selected=False):
        pygame.draw.rect(surface, ACCENT if selected else CELL, bounds, border_radius=8)
        color = BACKGROUND if selected else TEXT
        text = self.font.render(label, True, color)
        surface.blit(text, text.get_rect(center=bounds.center))

    def _board(self, surface, env):
        config = env.config
        state = env.get_state()
        cell_size = min(518 // config.grid_width, 400 // config.grid_height)
        left = 24 + (518 - cell_size * config.grid_width) // 2
        top = 132 + (400 - cell_size * config.grid_height) // 2

        def cell_bounds(position):
            x, y = position
            return pygame.Rect(left + x * cell_size, top + y * cell_size, cell_size, cell_size)

        for y in range(config.grid_height):
            for x in range(config.grid_width):
                pygame.draw.rect(surface, CELL, cell_bounds((x, y)).inflate(-2, -2), border_radius=7)
        for position in config.obstacles:
            pygame.draw.rect(surface, OBSTACLE, cell_bounds(position).inflate(-10, -10), border_radius=7)
        for position in state.body[1:]:
            pygame.draw.rect(surface, BODY, cell_bounds(position).inflate(-8, -8), border_radius=10)
        pygame.draw.rect(surface, HEAD, cell_bounds(state.head).inflate(-8, -8), border_radius=10)
        if state.food is not None:
            pygame.draw.circle(surface, FOOD, cell_bounds(state.food).center, max(1, cell_size // 5))

    def draw(self, surface, session):
        surface.fill(BACKGROUND)
        self._text(surface, "Snake policy demo", (24, 19), font=self.title_font)
        for algorithm, bounds in self.algorithm_buttons.items():
            label, _ = ALGORITHMS[algorithm]
            self._button(surface, bounds, label, selected=algorithm == session.algorithm)
        self._board(surface, session.env)

        pygame.draw.rect(surface, PANEL, (570, 75, 326, 457), border_radius=12)
        self._text(surface, session.status, (586, 94), font=self.title_font, color=ACCENT)
        metrics = (
            ("Score", session.env.score),
            ("Apples collected", session.env.score),
            ("Last reward", f"{session.last_reward:g}"),
            ("Cumulative reward", f"{session.env.total_reward:g}"),
            ("Steps", session.env.steps),
        )
        for index, (label, value) in enumerate(metrics):
            y = 151 + index * 36
            self._text(surface, label, (586, y), color=MUTED)
            text = self.font.render(str(value), True, TEXT)
            surface.blit(text, text.get_rect(topright=(878, y)))

        if session.error:
            error_text = session.error
            y = 339
            while error_text and y < 435:
                limit = len(error_text)
                while self.small_font.size(error_text[:limit])[0] > 290:
                    limit -= 1
                if limit != len(error_text) and " " in error_text[:limit]:
                    limit = error_text.rfind(" ", 0, limit)
                self._text(surface, error_text[:limit], (586, y), font=self.small_font, color=FOOD)
                error_text = error_text[limit:].lstrip()
                y += 19
        for label, bounds in self.controls.items():
            self._button(surface, bounds, label, selected=label == "Start")
        self._text(
            surface, "1–3 Select policy     Space Start / Pause     R Reset     Esc Quit",
            (24, 554), font=self.small_font, color=MUTED,
        )


def run_demo(
    model_dir=DEFAULT_MODEL_DIR,
    *,
    env=None,
    frames_per_second=60,
    steps_per_second=5,
):
    """Run the optional Pygame window and return when the player closes it."""
    if env is None:
        env = SnakeEnv()
    session = DemoSession(env, model_dir, steps_per_second=steps_per_second)
    try:
        pygame.display.init()
        pygame.font.init()
        surface = pygame.display.set_mode(WINDOW_SIZE)
        pygame.display.set_caption("Snake policy demo")
        view = DemoView()
        clock = pygame.time.Clock()
        while True:
            session.advance(clock.tick(frames_per_second))
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (
                    event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                ):
                    return
                view.handle_event(event, session)
            view.draw(surface, session)
            pygame.display.flip()
    finally:
        pygame.font.quit()
        pygame.display.quit()
        env.close()


def main():
    parser = argparse.ArgumentParser(description="Play trained Snake policies in Pygame.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    args = parser.parse_args()
    run_demo(args.model_dir)


if __name__ == "__main__":
    main()
