"""Play verified frozen Snake policies with `python main.py demo`."""

import sys
from pathlib import Path

import pygame

from configs.robustness import CONDITIONS, FROZEN_POLICY_MODE, make_environment
from configs.settings import Action
from environment.game import DIRECTION_VECTORS
from evaluation.frozen_policy import FrozenGreedySelector
from evaluation.robustness import EVALUATION_SEED_BASE
from training.freeze_policies import POLICIES_DIR, load_frozen_policy, verify_manifest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = PROJECT_ROOT / "assets"
TITLE = "My starving snake"
ALGORITHMS = {
    "value_iteration": "Value Iteration",
    "q_learning": "Q-Learning",
    "reinforce": "REINFORCE",
}
OUTCOMES = {
    "win": "Won",
    "wall_collision": "Wall collision",
    "obstacle_collision": "Obstacle collision",
    "self_collision": "Self collision",
    "step_limit": "Step limit reached",
}
CONDITION_LABELS = dict(zip(CONDITIONS, ("Original", "Starting States", "Action Noise", "Food Reward"), strict=True))

WINDOW_SIZE = (920, 712)
BACKGROUND = "#101820"
PANEL = "#192630"
CELL = "#253744"
OBSTACLE = "#91A1AC"
BODY = "#42AD82"
HEAD = "#78D943"
EYE_WHITE = "#F5F9E8"
PUPIL = "#152216"
FOOD = "#FF9B78"
TEXT = "#F1F6F5"
MUTED = "#B3C4CE"
ACCENT = "#A6EAC6"


class DemoSession:
    """Track playback and delegate all game state changes to SnakeEnv."""

    def __init__(self, *, steps_per_second=5, variant="original", policy_dir=POLICIES_DIR,
                 training_seed=None, demo_seed=EVALUATION_SEED_BASE):
        if not steps_per_second > 0:
            raise ValueError("steps_per_second must be positive")
        self.variant = variant
        self.policy_dir = Path(policy_dir)
        self.training_seed = training_seed
        self.demo_seed = demo_seed
        self.start_index = 0
        self.manifest = None
        self.algorithm = "value_iteration"
        self.step_interval = 1000 / steps_per_second
        self.env = make_environment(variant, seed=demo_seed)
        self._reset_episode()
        self._read_manifest()
        if self.manifest is not None:
            self._load_selected_policy()

    @property
    def training_seeds(self):
        return tuple(self.manifest["training_seeds"]) if self.manifest is not None else ()

    def _read_manifest(self):
        self.manifest = None
        try:
            self.manifest = verify_manifest(self.policy_dir)
        except (OSError, ValueError, TypeError, KeyError) as error:
            self.status = "Model unavailable"
            self.error = str(error)
            return
        if self.training_seed is None:
            self.training_seed = self.training_seeds[0]
        if self.training_seed not in self.training_seeds:
            raise ValueError(f"Unknown frozen training seed {self.training_seed}. "
                             f"Choose from {', '.join(map(str, self.training_seeds))}.")

    def select_condition(self, variant):
        if variant != self.variant:
            environment = make_environment(variant, seed=self.demo_seed)
            self.env.close()
            self.env = environment
            self.variant = variant
            self.start_index = 0
            self._reset_episode()

    def select_training_seed(self, seed):
        if seed in self.training_seeds and seed != self.training_seed:
            self.training_seed = seed
            self._reset_episode()

    def next_start(self):
        if self.variant == "starting_states":
            self.reset()

    def select_algorithm(self, algorithm):
        if algorithm not in ALGORITHMS:
            raise ValueError(f"Unknown demo algorithm: {algorithm}")
        if algorithm != self.algorithm:
            self.algorithm = algorithm
            self._reset_episode()

    def reset(self):
        """Reset playback, advancing only the demo's alternative-start schedule."""
        if self.variant == "starting_states":
            self.start_index = (self.start_index + 1) % len(self.env.config.start_states)
        self._reset_episode()

    def _reset_episode(self):
        self.initial_state, _ = self.env.reset(seed=self.demo_seed, start_index=self.start_index)
        self.policy = None
        self.selector = None
        self.loaded_entry = None
        self.status = "Ready"
        self.error = None
        self.last_reward = 0.0
        self.requested_action = None
        self.executed_action = None
        self.action_noise_count = 0
        self.elapsed_ms = 0.0
        if self.manifest is not None:
            self._load_selected_policy()

    def _load_selected_policy(self):
        self.policy = self.selector = self.loaded_entry = None
        try:
            if self.manifest is None:
                self._read_manifest()
            if self.manifest is None:
                return False
            self.policy, self.loaded_entry = load_frozen_policy(
                self.policy_dir, self.manifest, self.algorithm, self.training_seed,
                return_entry=True,
            )
            self.selector = FrozenGreedySelector(self.policy)
        except (OSError, ValueError, TypeError, KeyError) as error:
            self.status = "Model unavailable"
            self.error = str(error)
            return False
        self.error = None
        return True

    def inspect_policy(self):
        if self.selector is not None and not self.env.done:
            return self.selector.inspect(self.env.get_state())
        return None

    def start(self):
        if self.status == "Running":
            return
        if self.status == "Paused":
            self.status = "Running"
            return
        if self.env.done:
            self._reset_episode()
            if self.selector is None:
                return
        elif not self._load_selected_policy():
            return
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
            action = self.selector(self.env.get_state())
            _, self.last_reward, terminated, truncated, info = self.env.step(action)
            self.requested_action = Action(info.get("requested_action", action))
            self.executed_action = Action(info.get("executed_action", action))
            self.action_noise_count += self.requested_action != self.executed_action
            if terminated or truncated:
                reason = info["termination_reason"]
                self.status = OUTCOMES.get(reason, "Episode ended")

    def close(self):
        self.env.close()


class DemoView:
    """Draw the environment and route mouse and keyboard controls."""

    def __init__(self):
        font_path = ASSETS_DIR / "fonts" / "PixelifySans.ttf"
        self.title_font = pygame.font.Font(font_path, 34)
        self.status_font = pygame.font.Font(font_path, 28)
        self.font = pygame.font.Font(font_path, 20)
        self.small_font = pygame.font.Font(font_path, 15)
        logo = pygame.image.load(ASSETS_DIR / "logo.png")
        self.logo = pygame.transform.smoothscale(logo, (52, 52))
        self.title = self.title_font.render(TITLE, True, TEXT)
        self.algorithm_buttons = {
            algorithm: pygame.Rect(24 + index * 181, 75, 173, 40)
            for index, algorithm in enumerate(ALGORITHMS)
        }
        self.controls = {
            label: pygame.Rect(586 + index * 105, 458, 97, 42)
            for index, label in enumerate(("Start", "Pause", "Reset"))
        }
        self.condition_buttons = {
            condition: pygame.Rect(left, 20, width, 34)
            for condition, (left, width) in zip(
                CONDITIONS, ((420, 104), (528, 136), (668, 112), (784, 112)), strict=True,
            )
        }
        self.next_start_button = pygame.Rect(746, 417, 132, 26)

    def seed_buttons(self, session):
        width = 296 // max(len(session.training_seeds), 1)
        return {
            seed: pygame.Rect(586 + index * width, 156, width - 5, 26)
            for index, seed in enumerate(session.training_seeds)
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
            for condition, bounds in self.condition_buttons.items():
                if bounds.collidepoint(event.pos):
                    session.select_condition(condition)
                    return
            for seed, bounds in self.seed_buttons(session).items():
                if bounds.collidepoint(event.pos):
                    session.select_training_seed(seed)
                    return
            if session.variant == "starting_states" and self.next_start_button.collidepoint(event.pos):
                session.next_start()
                return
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

    def _button(self, surface, bounds, label, selected=False, *, font=None):
        pygame.draw.rect(surface, ACCENT if selected else CELL, bounds, border_radius=8)
        color = BACKGROUND if selected else TEXT
        text = (font or self.font).render(label, True, color)
        surface.blit(text, text.get_rect(center=bounds.center))

    def _head(self, surface, bounds, direction):
        pygame.draw.rect(surface, HEAD, bounds, border_radius=10)
        dx, dy = DIRECTION_VECTORS[direction]
        forward = bounds.width // 4
        spacing = bounds.width // 5
        eye_size = max(1, bounds.width // 5)
        pupil_size = max(1, eye_size // 2)
        for side in (-spacing, spacing):
            eye = pygame.Rect(0, 0, eye_size, eye_size)
            eye.center = (
                bounds.centerx + dx * forward - dy * side,
                bounds.centery + dy * forward + dx * side,
            )
            pupil = pygame.Rect(0, 0, pupil_size, pupil_size)
            pupil.center = (eye.centerx + dx * (eye_size // 5), eye.centery + dy * (eye_size // 5))
            pygame.draw.rect(surface, EYE_WHITE, eye)
            pygame.draw.rect(surface, PUPIL, pupil)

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
        self._head(surface, cell_bounds(state.head).inflate(-8, -8), state.direction)
        if state.food is not None:
            pygame.draw.circle(surface, FOOD, cell_bounds(state.food).center, max(1, cell_size // 5))

    def _draw_metrics(self, surface, metrics, *, y, spacing, font=None):
        font = font or self.font
        for label, value in metrics:
            self._text(surface, label, (586, y), font=font, color=MUTED)
            text = font.render(str(value), True, TEXT)
            surface.blit(text, text.get_rect(topright=(878, y)))
            y += spacing

    def _draw_error(self, surface, error_text, y, bottom):
        while error_text and y < bottom:
            limit = len(error_text)
            while self.small_font.size(error_text[:limit])[0] > 290:
                limit -= 1
            if limit != len(error_text) and " " in error_text[:limit].strip():
                limit = error_text.rfind(" ", 0, limit)
            self._text(surface, error_text[:limit], (586, y), font=self.small_font, color=FOOD)
            error_text = error_text[limit:].lstrip()
            y += 17

    def _bonus_details(self, session):
        if session.variant == "starting_states":
            state = session.initial_state
            return (f"Start ID {session.start_index}  |  Heading {state.direction.name}",
                    f"Head {state.head}  Tail {state.tail}")
        if session.variant == "transition_dynamics":
            env = session.env
            requested_pct = env.requested_draws / env.draw_count
            alternative_pct = 1 / env.draw_count
            requested = session.requested_action.name if session.requested_action is not None else "—"
            executed = session.executed_action.name if session.executed_action is not None else "—"
            slipped = session.requested_action != session.executed_action
            return (f"Requested {requested_pct:.0%}  |  Each alternative {alternative_pct:.0%}",
                    f"Requested {requested}  |  Executed {executed}",
                    f"Noise this step: {'yes' if slipped else 'no'}  |  Changed: {session.action_noise_count}")
        if session.variant == "reward_schedule":
            rewards = session.env.rewards
            return (f"Food {rewards.food:+g}  Move {rewards.move:+g}  Collision {rewards.collision:+g}",
                    f"Win bonus {rewards.win_bonus:+g}  Final apple {rewards.final_apple:+g}",
                    "Frozen actions can stay the same",
                    "while episode return changes.")
        return ()

    def _draw_panel(self, surface, session):
        self._text(surface, "Frozen policy training seed", (586, 134), font=self.small_font, color=MUTED)
        for seed, bounds in self.seed_buttons(session).items():
            self._button(surface, bounds, str(seed), seed == session.training_seed, font=self.small_font)
        method = ALGORITHMS[session.algorithm]
        self._text(surface, f"{method}  |  Policy: {FROZEN_POLICY_MODE}", (586, 199), font=self.small_font)
        self._text(surface, f"Demo RNG seed: {session.demo_seed}", (586, 219), font=self.small_font, color=MUTED)
        self._draw_metrics(surface, (
            ("Score / apples", session.env.score),
            ("Steps", f"{session.env.steps} / {session.env.config.max_steps}"),
            ("Last reward", f"{session.last_reward:g}"),
            ("Cumulative reward", f"{session.env.total_reward:g}"),
        ), y=251, spacing=27, font=self.small_font)
        starts = session.variant == "starting_states"
        if session.error:
            self._draw_error(surface, session.error, 375, 417 if starts else 443)
        else:
            for index, line in enumerate(self._bonus_details(session)):
                color = (FOOD if index == 2 and session.requested_action != session.executed_action else TEXT)
                self._text(surface, line, (586, 373 + index * 17), font=self.small_font, color=color)
        if starts:
            self._button(surface, self.next_start_button, "Next Start State", font=self.small_font)
        unseen = session.selector.unseen_count if session.selector is not None else 0
        fallbacks = session.selector.fallback_count if session.selector is not None else 0
        self._text(surface, f"Unseen states: {unseen}  |  VI fallbacks: {fallbacks}",
                   (586, 508), font=self.small_font, color=MUTED)

    def draw(self, surface, session):
        surface.fill(BACKGROUND)
        logo_bounds = self.logo.get_rect(topleft=(24, 11))
        surface.blit(self.logo, logo_bounds)
        surface.blit(self.title, self.title.get_rect(midleft=(88, logo_bounds.centery)))
        for condition, bounds in self.condition_buttons.items():
            self._button(surface, bounds, CONDITION_LABELS[condition],
                         condition == session.variant, font=self.small_font)
        for algorithm, bounds in self.algorithm_buttons.items():
            self._button(surface, bounds, ALGORITHMS[algorithm], selected=algorithm == session.algorithm)
        self._board(surface, session.env)

        pygame.draw.rect(surface, PANEL, (570, 75, 326, 457), border_radius=12)
        self._text(surface, session.status, (586, 94), font=self.status_font, color=ACCENT)
        self._draw_panel(surface, session)
        for label, bounds in self.controls.items():
            self._button(surface, bounds, label, selected=label == "Start")
        self._draw_policy_inspector(surface, session)
        self._text(
            surface, "1–3 Select policy     Space Start / Pause     R Reset     Esc Quit",
            (24, 684), font=self.small_font, color=MUTED,
        )

    def _draw_policy_inspector(self, surface, session):
        pygame.draw.rect(surface, PANEL, (24, 548, 872, 122), border_radius=12)
        self._text(surface, "Policy inspector", (40, 558), color=ACCENT)
        entry = session.loaded_entry
        if entry is None:
            self._text(surface, "No verified policy loaded", (40, 587), font=self.small_font, color=MUTED)
        else:
            model_name = Path(entry["model_path"]).name
            self._text(surface, f"Loaded seed {entry['training_seed']}  |  {model_name}",
                       (40, 587), font=self.small_font)
            self._text(surface, f"SHA-256 {entry['sha256'][:12]}", (40, 606), font=self.small_font, color=MUTED)
        requested = session.requested_action.name if session.requested_action is not None else "None"
        executed = session.executed_action.name if session.executed_action is not None else "None"
        self._text(surface, f"Last step: requested {requested}  |  executed {executed}",
                   (40, 641), font=self.small_font)

        preview = session.inspect_policy()
        if preview is None:
            if session.env.done:
                self._text(surface, "Episode ended", (515, 587), font=self.small_font, color=MUTED)
            return
        coverage = "Covered" if preview.known else "Unseen"
        decision = "Fallback" if preview.fallback else "Greedy"
        self._text(surface, f"Current state: {coverage}  |  {decision}: {preview.action.name}",
                   (515, 563), font=self.small_font)
        if preview.values:
            q_learning = session.algorithm == "q_learning"
            heading = "Action Q-values" if q_learning else "Action probabilities"
            self._text(surface, heading, (515, 587), font=self.small_font, color=MUTED)
            for action, value in zip(Action, preview.values, strict=True):
                x = 515 + int(action) * 121
                color = ACCENT if action == preview.action else TEXT
                self._text(surface, action.name, (x, 611), font=self.small_font, color=color)
                self._text(surface, f"{value:.6g}" if q_learning else f"{value:.4%}",
                           (x, 635), font=self.small_font, color=color)


def run_demo(
    *,
    frames_per_second=60,
    steps_per_second=5,
    variant="original",
    policy_dir=POLICIES_DIR,
    training_seed=None,
    demo_seed=EVALUATION_SEED_BASE,
):
    """Run the Pygame window and return when the player closes it."""
    session = DemoSession(
        steps_per_second=steps_per_second, variant=variant, policy_dir=policy_dir,
        training_seed=training_seed, demo_seed=demo_seed,
    )
    try:
        pygame.display.init()
        pygame.font.init()
        surface = pygame.display.set_mode(WINDOW_SIZE)
        view = DemoView()
        pygame.display.set_caption(TITLE)
        pygame.display.set_icon(view.logo)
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
        session.close()


def main(argv=None):
    from main import main as cli_main

    return cli_main(["demo", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    raise SystemExit(main())
