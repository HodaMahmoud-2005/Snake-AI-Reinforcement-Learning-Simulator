"""Tests for optional Pygame playback of saved Snake policies."""

from dataclasses import replace
from copy import deepcopy
import csv
import gzip
import hashlib
import json
import math
import shutil

import pygame
import pytest

from agents.q_learning import QLearningAgent
from configs.robustness import CONDITIONS, STARTING_STATES_CONFIG, make_environment
from configs.settings import GAME_CONFIG, Action
from environment.game import SnakeState
from evaluation.robustness import EPISODES_FILE, OUTPUT_DIR, TRACES_FILE, _step_data
from training.freeze_policies import POLICIES_DIR
from visualization.renderer import (
    ASSETS_DIR,
    BODY,
    CELL,
    CONDITION_LABELS,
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


@pytest.mark.parametrize("algorithm", ["value_iteration", "q_learning", "reinforce"])
def test_each_saved_policy_can_play_a_complete_episode(display, algorithm):
    session = DemoSession(steps_per_second=10)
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


def test_rendering_uses_the_real_board_and_does_not_step(display):
    session = DemoSession(steps_per_second=10)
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


def test_branding_loads_bundled_assets_and_fits_header(display):
    session = DemoSession()
    view = DemoView()
    view.draw(display, session)

    logo = pygame.image.load(ASSETS_DIR / "logo.png")
    expected_logo = pygame.transform.smoothscale(logo, (52, 52))
    displayed_logo = display.subsurface((24, 11, 52, 52))
    assert pygame.image.tobytes(displayed_logo, "RGB") == pygame.image.tobytes(expected_logo, "RGB")

    bundled_font = pygame.font.Font(ASSETS_DIR / "fonts" / "PixelifySans.ttf", 34)
    assert view.title.get_size() == bundled_font.size("My starving snake")
    assert 88 + view.title.get_width() < min(rect.left for rect in view.condition_buttons.values())
    assert not hasattr(view, "mode_buttons")
    for condition, rect in view.condition_buttons.items():
        assert view.small_font.size(CONDITION_LABELS[condition])[0] + 8 <= rect.width
    assert view.status_font.size("Obstacle collision")[0] <= 292


def test_keyboard_controls_pause_resume_and_reset(display):
    session = DemoSession(steps_per_second=10)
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


def test_step_count_depends_on_elapsed_time_not_frame_count():
    few_frames = DemoSession(steps_per_second=10)
    many_frames = DemoSession(steps_per_second=10)
    few_frames.start()
    many_frames.start()

    few_frames.advance(357)
    for _ in range(51):
        many_frames.advance(7)

    assert few_frames.env.steps == many_frames.env.steps == 3
    assert few_frames.env.get_state() == many_frames.env.get_state()


def test_terminal_wall_collision_is_shown():
    session = DemoSession(variant="starting_states", steps_per_second=10)
    session.select_algorithm("q_learning")
    session.next_start()
    session.start()
    session.advance(100)
    assert session.status == "Wall collision"
    assert session.last_reward == session.env.total_reward == -20
    assert session.env.steps == 1 and session.env.done


def test_demo_window_exits_on_quit(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")

    def quit_event():
        assert pygame.display.get_caption()[0] == "My starving snake"
        return [pygame.event.Event(pygame.QUIT)]

    monkeypatch.setattr(pygame.event, "get", quit_event)
    run_demo()
    assert not pygame.display.get_init()


def click(view, session, button):
    view.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=button.center), session)


@pytest.mark.parametrize("condition", CONDITIONS)
@pytest.mark.parametrize("algorithm", ["value_iteration", "q_learning", "reinforce"])
def test_bonus_gui_selects_manifest_policy_and_plays_real_condition(display, condition, algorithm):
    session = DemoSession(steps_per_second=10)
    view = DemoView()
    click(view, session, view.condition_buttons[condition])
    click(view, session, view.algorithm_buttons[algorithm])
    assert tuple(view.seed_buttons(session)) == (51, 52, 53, 54, 55)
    click(view, session, view.seed_buttons(session)[54])
    assert session.training_seed == 54
    expected = make_environment(condition, seed=session.demo_seed)
    expected.reset(seed=session.demo_seed, start_index=0)
    assert type(session.env) is type(expected)
    assert (session.env.config, session.env.rewards, session.env.get_state()) == (
        expected.config, expected.rewards, expected.get_state(),
    )

    click(view, session, view.controls["Start"])
    assert session.status == "Running" and session.selector is not None
    if algorithm != "value_iteration":
        assert session.policy.seed == 54
    session.advance(100)
    state, reward, _, _, info = expected.step(session.requested_action)
    assert session.env.get_state() == state
    assert session.last_reward == reward
    assert session.executed_action == info.get("executed_action", session.requested_action)
    view.draw(display, session)


def test_bonus_start_cycle_and_fallback_are_read_only(display, monkeypatch):
    from agents import reinforce, value_iteration
    from training import freeze_policies, train

    def forbidden(*args, **kwargs):
        pytest.fail("Demo playback must neither update, train nor re-plan.")

    for module, name in (
        (train, "run_training"), (train, "plan_value_iteration"), (freeze_policies, "run_training"),
        (value_iteration, "plan_value_iteration"), (reinforce, "reinforce_update"),
        (QLearningAgent, "update"),
    ):
        monkeypatch.setattr(module, name, forbidden)
    session = DemoSession(variant="starting_states", steps_per_second=10)
    view = DemoView()
    starts = []
    for index in (0, 1, 2, 3):
        assert session.start_index == index
        starts.append(session.env.get_state())
        click(view, session, view.next_start_button)
    assert len(set(starts)) == 4 and session.start_index == 0

    click(view, session, view.controls["Start"])
    snapshot = deepcopy(session.policy)
    missing_index = next(index for index, state in enumerate(starts) if state not in snapshot)
    for _ in range(missing_index):
        click(view, session, view.next_start_button)
    if missing_index:
        assert session.status == "Ready" and session.policy == snapshot
        click(view, session, view.controls["Start"])
    session.advance(100)
    assert session.requested_action == Action.STRAIGHT
    assert session.selector.fallback_count == session.selector.unseen_count == 1
    assert session.policy == snapshot
    click(view, session, view.controls["Reset"])
    assert session.env.get_state() == starts[(missing_index + 1) % len(starts)]
    assert session.status == "Ready" and session.selector.fallback_count == 0
    assert session.action_noise_count == session.env.steps == 0


def test_reset_and_next_start_cycle_actual_bodies_and_headings(display):
    session = DemoSession(demo_seed=100000)
    view = DemoView()
    click(view, session, view.condition_buttons["starting_states"])
    observed = []
    for index in (0, 1, 2, 3, 0):
        assert session.start_index == index
        body, heading = STARTING_STATES_CONFIG.start_states[index]
        state = session.env.get_state()
        assert (state.body, state.direction) == (body, heading)
        assert session.initial_state == state
        assert view._bonus_details(session) == (
            f"Start ID {index}  |  Heading {heading.name}",
            f"Head {body[0]}  Tail {body[1]}",
        )
        view.draw(display, session)
        head_x, head_y = state.head
        # The center avoids the eyes and lets us verify the actual board draws the new head.
        assert display.get_at((123 + 80 * head_x, 172 + 80 * head_y)) == pygame.Color(HEAD)
        observed.append(state.body)
        if index == 1:
            view.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r), session)
        else:
            click(view, session, view.controls["Reset"])
    assert len(set(observed[:4])) == 4
    click(view, session, view.next_start_button)
    assert session.start_index == 2
    assert session.env.get_state().body == observed[2]
    click(view, session, view.algorithm_buttons["q_learning"])
    click(view, session, view.seed_buttons(session)[52])
    assert session.start_index == 2
    assert session.env.get_state().body == observed[2]


@pytest.mark.parametrize("condition", ("original", "transition_dynamics", "reward_schedule"))
def test_reset_preserves_original_start_in_other_conditions(display, condition):
    session = DemoSession(variant=condition)
    view = DemoView()
    for _ in range(4):
        click(view, session, view.controls["Reset"])
        state = session.env.get_state()
        assert session.start_index == 0
        assert (state.body, state.direction) == GAME_CONFIG.start_states[0]


def test_noise_display_and_pause_reset_replay(display, monkeypatch):
    session = DemoSession(variant="transition_dynamics", demo_seed=100000, steps_per_second=10)
    view = DemoView()

    def until_slip():
        for _ in range(60):
            session.advance(100)
            if session.action_noise_count or session.env.done:
                break
        assert session.action_noise_count == 1
        return (session.env.steps, session.env.get_state(), session.last_reward,
                session.requested_action, session.executed_action)

    session.start()
    session.advance(150)
    session.pause()
    state = session.env.get_state()
    session.advance(900)
    assert session.env.get_state() == state and session.env.steps == 1
    session.start()
    first = until_slip()
    messages = []
    draw_text = view._text

    def record_text(surface, value, position, **kwargs):
        messages.append((value, position, kwargs.get("font") or view.font))
        draw_text(surface, value, position, **kwargs)

    monkeypatch.setattr(view, "_text", record_text)
    view.draw(display, session)
    assert any("Requested 90%  |  Each alternative 5%" == value for value, *_ in messages)
    assert any(f"Requested {first[3].name}  |  Executed {first[4].name}" == value
               for value, *_ in messages)
    assert any("Noise this step: yes  |  Changed: 1" == value for value, *_ in messages)
    assert all(x + font.size(value)[0] <= display.get_width() for value, (x, _), font in messages)

    session.reset()
    session.start()
    assert until_slip() == first
    click(view, session, view.seed_buttons(session)[52])
    assert session.status == "Ready" and session.loaded_entry["training_seed"] == 52
    assert session.action_noise_count == session.env.steps == 0


def test_reward_panel_and_frozen_policy_step_limit(display):
    session = DemoSession(variant="reward_schedule", steps_per_second=10)
    view = DemoView()
    assert view._bonus_details(session)[:2] == (
        "Food +5  Move -1  Collision -20", "Win bonus +100  Final apple +105",
    )
    session.start()
    for _ in range(13):
        session.advance(100)
    assert session.status == "Won" and session.env.score == 3
    assert session.last_reward == 105 and session.env.total_reward == 105
    view.draw(display, session)

    session.select_condition("original")
    # Shorten the live cap for this test while loading the unchanged original checkpoint.
    session.env.config = replace(session.env.config, max_steps=1)
    session.start()
    session.advance(100)
    assert session.status == "Step limit reached" and session.env.steps == 1


@pytest.mark.parametrize("problem, message", [
    ("missing_manifest", "manifest.json"),
    ("invalid_manifest", "original-game protocol"),
    ("missing_policy", "seed_51.json"),
    ("incompatible_policy", "configuration is incompatible"),
    ("changed_hash", "SHA-256 mismatch"),
])
def test_bonus_errors_allow_recovery(tmp_path, display, problem, message):
    root = tmp_path / "frozen"
    if problem != "missing_manifest":
        shutil.copytree(POLICIES_DIR, root)
    model_path = root / "value_iteration/seed_51.json"
    manifest_path = root / "manifest.json"
    if problem == "invalid_manifest":
        manifest_path.write_text("[]")
    elif problem == "missing_policy":
        model_path.unlink()
    elif problem == "incompatible_policy":
        model = json.loads(model_path.read_text())
        model["configuration"]["game"]["max_steps"] += 1
        model_path.write_text(json.dumps(model))
        manifest = json.loads(manifest_path.read_text())
        manifest["policies"][0]["sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
        manifest_path.write_text(json.dumps(manifest))

    session = DemoSession(policy_dir=root)
    if problem == "changed_hash":
        # Exercise the per-policy check after the manifest has already been read.
        with model_path.open("ab") as model:
            model.write(b" ")
    session.start()
    session.advance(1000)
    assert session.status == "Model unavailable" and message in session.error
    assert session.env.steps == 0 and session.policy is None
    view = DemoView()
    view.draw(display, session)
    session.policy_dir = POLICIES_DIR
    session.manifest = None
    session.start()
    assert session.status == "Running"


@pytest.mark.parametrize("method, table_field", [
    ("value_iteration", "action"), ("q_learning", "values"), ("reinforce", "logits"),
])
def test_seed_buttons_load_each_verified_artifact_before_start(display, method, table_field):
    session = DemoSession()
    view = DemoView()
    click(view, session, view.algorithm_buttons[method])
    previous = None
    for seed in (51, 52, 53, 54, 55, 51):
        click(view, session, view.seed_buttons(session)[seed])
        relative = f"{method}/seed_{seed}.json"
        artifact = (POLICIES_DIR / relative).read_bytes()
        assert session.loaded_entry["training_seed"] == seed
        assert session.loaded_entry["model_path"] == relative
        assert session.loaded_entry["sha256"] == hashlib.sha256(artifact).hexdigest()
        assert session.policy is not previous
        previous = session.policy
        table = (session.policy if method == "value_iteration" else
                 session.policy.q_table if method == "q_learning" else session.policy.logits)
        expected = {}
        for row in json.loads(artifact)["entries"]:
            state = row["state"]
            food = state["food"]
            key = SnakeState(tuple(map(tuple, state["body"])), None if food is None else tuple(food))
            expected[key] = Action[row[table_field]] if table_field == "action" else row[table_field]
        assert table == expected
        assert session.env.steps == 0


@pytest.mark.parametrize("method, unseen_action, unseen_values", [
    ("value_iteration", Action.STRAIGHT, ()),
    ("q_learning", Action.LEFT, (0, 0, 0)),
    ("reinforce", Action.LEFT, (1 / 3, 1 / 3, 1 / 3)),
])
def test_inspector_reads_known_and_unknown_current_state_without_mutating_policy(
    display, monkeypatch, method, unseen_action, unseen_values
):
    session = DemoSession(variant="starting_states")
    view = DemoView()
    click(view, session, view.algorithm_buttons[method])
    if method == "reinforce":
        click(view, session, view.seed_buttons(session)[52])
    known = session.inspect_policy()
    assert known.known and not known.fallback
    state = session.env.get_state()
    model = session.policy
    if method == "value_iteration":
        assert known.action == model[state]
    elif method == "q_learning":
        assert known.values == tuple(model.q_table[state])
        assert known.action == model.greedy_action(state)
    else:
        assert known.values == tuple(model.probabilities(state))
        assert sum(known.values) == pytest.approx(1)
        assert known.action == model.greedy_action(state)

    click(view, session, view.next_start_button)
    model = session.policy
    table = model if method == "value_iteration" else (
        model.q_table if method == "q_learning" else model.logits
    )
    table_before = deepcopy(table)
    rng_before = (None if method == "value_iteration" else model._rng.getstate(),
                  session.env._rng.getstate())
    digest = session.loaded_entry["sha256"]
    labels = []
    draw_text = view._text

    def capture(surface, label, position, **kwargs):
        labels.append((label, kwargs.get("color")))
        draw_text(surface, label, position, **kwargs)

    monkeypatch.setattr(view, "_text", capture)
    for _ in range(3):
        unknown = session.inspect_policy()
        assert not unknown.known
        assert unknown.fallback == (method == "value_iteration")
        assert unknown.action == unseen_action
        assert unknown.values == pytest.approx(unseen_values)
        view.draw(display, session)

    assert any(label == f"SHA-256 {digest[:12]}" for label, _ in labels)
    assert any("Current state: Unseen" in label for label, _ in labels)
    if unseen_values:
        from visualization.renderer import ACCENT
        assert (unseen_action.name, ACCENT) in labels
    assert session.selector.unseen_count == session.selector.fallback_count == 0
    assert table == table_before
    assert rng_before == (None if method == "value_iteration" else model._rng.getstate(),
                          session.env._rng.getstate())
    path = POLICIES_DIR / session.loaded_entry["model_path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


def test_inspecting_noisy_game_does_not_draw_from_environment_rng(display):
    inspected = DemoSession(variant="transition_dynamics", steps_per_second=10)
    control = DemoSession(variant="transition_dynamics", steps_per_second=10)
    view = DemoView()
    inspected.start()
    control.start()
    while not inspected.env.done:
        random_state = inspected.env._action_rng.getstate()
        view.draw(display, inspected)
        assert inspected.env._action_rng.getstate() == random_state
        inspected.advance(100)
        control.advance(100)
        assert inspected.env.get_state() == control.env.get_state()
        assert inspected.requested_action == control.requested_action
        assert inspected.executed_action == control.executed_action
    assert inspected.env.total_reward == control.env.total_reward


@pytest.fixture(scope="module")
def official_reinforce_episodes():
    def key(row):
        return int(row["training_seed"]), row["condition"], int(row["episode_id"])

    with (OUTPUT_DIR / EPISODES_FILE).open(newline="", encoding="utf-8") as file:
        episodes = {key(row): row for row in csv.DictReader(file) if row["algorithm"] == "reinforce"}
    with gzip.open(OUTPUT_DIR / TRACES_FILE, "rt", encoding="utf-8") as file:
        failures = {key(record["episode"]): record["trace"] for record in map(json.loads, file)
                    if record["episode"]["algorithm"] == "reinforce"}
    return episodes, failures


@pytest.mark.parametrize("condition", CONDITIONS)
@pytest.mark.parametrize("seed", (51, 52, 53, 54, 55))
def test_reinforce_start_and_inspector_match_official_episodes(
    display, official_reinforce_episodes, condition, seed,
):
    episodes, failures = official_reinforce_episodes
    session = DemoSession(variant=condition, steps_per_second=10)
    view = DemoView()
    click(view, session, view.algorithm_buttons["reinforce"])
    click(view, session, view.seed_buttons(session)[seed])
    learned_logits = deepcopy(session.policy.logits)

    # The first four episode IDs cover every alternative start and four noise seeds.
    for episode_id in range(1, 5):
        key = seed, condition, episode_id
        official = episodes[key]
        if episode_id > 1:
            session.demo_seed = int(official["evaluation_seed"])
            click(view, session, view.controls["Reset"])
        assert session.start_index == int(official["start_state_id"])
        click(view, session, view.controls["Start"])
        assert session.status == "Running"
        assert session.policy.seed == seed
        assert session.loaded_entry["policy_mode"] == official["policy_mode"] == "greedy"
        policy_rng = session.policy._rng.getstate()
        trace = []
        for _ in range(session.env.config.max_steps):
            state = session.env.get_state()
            preview = session.inspect_policy()
            logits = learned_logits.get(state, [session.policy.initial_logit] * len(Action))
            weights = [math.exp(value - max(logits)) for value in logits]
            assert preview.values == pytest.approx([weight / sum(weights) for weight in weights])
            assert preview.known == (state in learned_logits)
            assert not preview.fallback
            assert preview.action == max(Action, key=logits.__getitem__)

            if not trace:
                view.draw(display, session)
            session.advance(100)
            assert session.requested_action == preview.action
            trace.append(_step_data(state, session.requested_action, session.env.get_state(),
                                    session.last_reward, {
                                        "steps": session.env.steps,
                                        "executed_action": int(session.executed_action),
                                        "termination_reason": session.env.termination_reason,
                                    }))
            if session.env.done:
                break

        assert session.env.done
        assert session.policy._rng.getstate() == policy_rng
        assert session.policy.logits == learned_logits
        assert session.env.total_reward == float(official["total_reward"])
        assert session.env.steps == int(official["steps"])
        assert session.env.score == int(official["apples"])
        assert session.env.termination_reason == official["termination_reason"]
        assert session.selector.unseen_count == int(official["unseen_state_count"])
        assert session.selector.fallback_count == int(official["fallback_count"]) == 0
        assert session.action_noise_count == int(official["action_noise_count"])
        if key in failures:
            assert trace == failures[key]
        if condition == "original":
            assert session.status == "Won" and session.env.score == 3
