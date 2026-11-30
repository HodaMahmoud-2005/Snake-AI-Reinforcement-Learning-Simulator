"""Tests for optional Pygame playback of saved Snake policies."""

from dataclasses import replace

import pygame
import pytest

from agents.q_learning import QLearningAgent
from agents.reinforce import SoftmaxPolicy
from configs.settings import GAME_CONFIG, Action
from environment import SnakeEnv
from training.model_io import (
    save_q_learning_agent,
    save_reinforce_policy,
    save_value_iteration_policy,
)
from visualization.renderer import (
    ASSETS_DIR,
    BODY,
    CELL,
    EYE_WHITE,
    FOOD,
    HEAD,
    OBSTACLE,
    PUPIL,
    WINDOW_SIZE,
    DemoSession,
    DemoView,
    run_demo,
)


@pytest.fixture
def display(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame.display.init()
    pygame.font.init()
    try:
        yield pygame.display.set_mode(WINDOW_SIZE)
    finally:
        pygame.font.quit()
        pygame.display.quit()


@pytest.fixture
def saved_policies(tmp_path):
    env = SnakeEnv()
    state, _ = env.reset()
    planned = {}
    q_learning = QLearningAgent()
    reinforce = SoftmaxPolicy()
    for action in (1, 0, 1, 2, 1, 2, 1, 2, 1, 1, 1, 0, 1):
        planned[state] = Action(action)
        q_learning.values_for(state)[action] = 1.0
        reinforce.logits_for(state)[action] = 1.0
        state, *_ = env.step(action)

    assert env.termination_reason == "win"
    save_value_iteration_policy(planned, tmp_path / "value_iteration.json")
    save_q_learning_agent(q_learning, tmp_path / "q_learning.json")
    save_reinforce_policy(reinforce, tmp_path / "reinforce.json")
    return tmp_path


@pytest.mark.parametrize("algorithm", ["value_iteration", "q_learning", "reinforce"])
def test_each_saved_policy_can_play_a_complete_episode(saved_policies, display, algorithm):
    session = DemoSession(SnakeEnv(), saved_policies, steps_per_second=10)
    view = DemoView()
    selection = view.algorithm_buttons[algorithm].center
    view.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=selection), session)
    assert session.algorithm == algorithm

    start = view.controls["Start"].center
    view.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=start), session)
    assert session.status == "Running"
    assert session.env.steps == 0

    for _ in range(13):
        session.advance(100)
        view.draw(display, session)

    assert session.status == "Won"
    assert session.env.steps == 13
    assert session.env.score == 3
    assert session.env.total_reward == 120.0
    assert session.last_reward == 110.0
    assert session.env.get_state().food is None
    session.advance(1000)
    assert session.env.steps == 13


def test_rendering_uses_the_real_board_and_does_not_step(saved_policies, display):
    session = DemoSession(SnakeEnv(), saved_policies, steps_per_second=10)
    view = DemoView()
    session.start()
    for _ in range(8):
        view.draw(display, session)
    assert session.env.steps == 0

    # Default 5x5 board with 80-pixel cells in the demo layout.
    assert display.get_at((123, 172)) == pygame.Color(CELL)
    assert display.get_at((203, 252)) == pygame.Color(OBSTACLE)
    assert display.get_at((203, 332)) == pygame.Color(HEAD)
    assert display.get_at((223, 318)) == pygame.Color(PUPIL)
    assert display.get_at((223, 346)) == pygame.Color(PUPIL)
    assert display.get_at((215, 318)) == pygame.Color(EYE_WHITE)
    assert display.get_at((123, 332)) == pygame.Color(BODY)
    assert display.get_at((363, 172)) == pygame.Color(FOOD)

    session.advance(100)
    view.draw(display, session)
    assert display.get_at((283, 332)) == pygame.Color(HEAD)
    assert display.get_at((203, 332)) == pygame.Color(BODY)
    assert display.get_at((123, 332)) == pygame.Color(CELL)

    session.advance(100)
    view.draw(display, session)
    assert display.get_at((283, 252)) == pygame.Color(HEAD)
    assert display.get_at((269, 232)) == pygame.Color(PUPIL)
    assert display.get_at((297, 232)) == pygame.Color(PUPIL)


def test_branding_loads_bundled_assets_and_fits_header(tmp_path, display):
    session = DemoSession(SnakeEnv(), tmp_path)
    view = DemoView()
    view.draw(display, session)

    logo = pygame.image.load(ASSETS_DIR / "logo.png")
    expected_logo = pygame.transform.smoothscale(logo, (52, 52))
    displayed_logo = display.subsurface((24, 11, 52, 52))
    assert pygame.image.tobytes(displayed_logo, "RGB") == pygame.image.tobytes(expected_logo, "RGB")

    bundled_font = pygame.font.Font(ASSETS_DIR / "fonts" / "PixelifySans.ttf", 34)
    assert view.title.get_size() == bundled_font.size("My starving snake")
    assert 88 + view.title.get_width() < 570
    assert view.status_font.size("Obstacle collision")[0] <= 292


def test_keyboard_controls_pause_resume_and_reset(saved_policies, display):
    session = DemoSession(SnakeEnv(), saved_policies, steps_per_second=10)
    view = DemoView()
    initial_state = session.env.get_state()

    view.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_3), session)
    assert session.algorithm == "reinforce"
    space = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)
    view.handle_event(space, session)
    session.advance(160)
    assert session.env.steps == 1

    pause = view.controls["Pause"].center
    view.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pause), session)
    session.advance(1000)
    assert session.status == "Paused"
    assert session.env.steps == 1

    view.handle_event(space, session)
    session.advance(39)
    assert session.env.steps == 1
    session.advance(1)
    assert session.env.steps == 2

    view.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r), session)
    assert session.status == "Ready"
    assert session.algorithm == "reinforce"
    assert session.env.get_state() == initial_state
    assert session.env.steps == session.env.score == 0
    assert session.last_reward == session.env.total_reward == 0.0


def test_step_count_depends_on_elapsed_time_not_frame_count(saved_policies):
    few_frames = DemoSession(SnakeEnv(), saved_policies, steps_per_second=10)
    many_frames = DemoSession(SnakeEnv(), saved_policies, steps_per_second=10)
    few_frames.start()
    many_frames.start()

    few_frames.advance(357)
    for _ in range(51):
        many_frames.advance(7)

    assert few_frames.env.steps == many_frames.env.steps == 3
    assert few_frames.env.get_state() == many_frames.env.get_state()


@pytest.mark.parametrize(
    ("artifact", "message"),
    [
        ("missing", "Cannot read model file"),
        ("wrong_algorithm", "not a Value Iteration policy"),
        ("incompatible", "configuration is incompatible"),
    ],
)
def test_reports_unusable_model(tmp_path, artifact, message):
    path = tmp_path / "value_iteration.json"
    if artifact == "wrong_algorithm":
        save_q_learning_agent(QLearningAgent(), path)
    elif artifact == "incompatible":
        config = replace(GAME_CONFIG, max_steps=GAME_CONFIG.max_steps + 1)
        save_value_iteration_policy({}, path, game_config=config)

    session = DemoSession(SnakeEnv(), tmp_path)
    session.start()
    session.advance(1000)

    assert session.status == "Model unavailable"
    assert message in session.error
    assert session.env.steps == 0


def test_incomplete_value_iteration_policy_stops_playback(tmp_path):
    save_value_iteration_policy({}, tmp_path / "value_iteration.json")
    session = DemoSession(SnakeEnv(), tmp_path, steps_per_second=10)
    session.start()
    session.advance(100)
    assert session.status == "Policy incomplete"
    assert session.env.steps == 0


@pytest.mark.parametrize(
    ("action", "status", "reward"),
    [(Action.LEFT, "Obstacle collision", -20.0), (Action.STRAIGHT, "Step limit reached", -1.0)],
)
def test_reports_loss_and_time_limit(tmp_path, action, status, reward):
    env = SnakeEnv(config=replace(GAME_CONFIG, max_steps=1))
    session = DemoSession(env, tmp_path, steps_per_second=10)
    save_value_iteration_policy(
        {env.get_state(): action}, tmp_path / "value_iteration.json", game_config=env.config
    )

    session.start()
    session.advance(100)

    assert session.status == status
    assert session.last_reward == env.total_reward == reward
    assert env.steps == 1
    assert env.done


def test_demo_window_exits_on_quit(tmp_path, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")

    def quit_event():
        assert pygame.display.get_caption()[0] == "My starving snake"
        return [pygame.event.Event(pygame.QUIT)]

    monkeypatch.setattr(pygame.event, "get", quit_event)
    run_demo(tmp_path)
    assert not pygame.display.get_init()
