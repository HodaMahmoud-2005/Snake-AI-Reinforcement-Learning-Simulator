"""Tests for the unified evaluation framework (SNAKE-22)."""

import copy
import csv
from dataclasses import replace

import pytest

from agents.q_learning import QLearningAgent
from agents.reinforce import SoftmaxPolicy
from configs.settings import GAME_CONFIG, Action, Direction
from environment.snake_env import SnakeEnv
from evaluation.evaluate import (
    NA,
    EpisodeRecord,
    evaluate_policy,
    make_greedy_selector,
    run_evaluation,
    summarize_method,
    summarize_run,
)

WINNING = [1, 0, 1, 2, 1, 2, 1, 2, 1, 1, 1, 0, 1]


def scripted(actions):
    it = iter(actions)
    return lambda state: Action(next(it))


def rec(reward, apples, success, steps, run=1, method="m"):
    return EpisodeRecord(method, run, 42, 1, 0, reward, apples, success, steps,
                         success, False, "win" if success else "x")


# ---------- episode evaluation ----------

def test_winning_episode_metrics():
    records = evaluate_policy(scripted(WINNING), episodes=1)
    r = records[0]
    assert (r.total_reward, r.apples, r.success, r.steps) == (120, 3, True, 13)
    assert r.terminated and not r.truncated and r.termination_reason == "win"


def test_collision_episode_metrics():
    r = evaluate_policy(lambda s: Action.LEFT, episodes=1)[0]
    assert (r.total_reward, r.apples, r.success, r.steps) == (-20, 0, False, 1)
    assert r.termination_reason == "obstacle_collision"


def test_truncation_has_no_extra_penalty():
    cfg = replace(GAME_CONFIG, max_steps=2)
    r = evaluate_policy(scripted([1, 1]), episodes=1, config=cfg)[0]
    assert r.truncated and not r.terminated and r.total_reward == -2


def test_start_schedule_is_shared_and_cyclic():
    second = (((1, 3), (0, 3)), Direction.RIGHT)
    cfg = replace(GAME_CONFIG, start_states=GAME_CONFIG.start_states + (second,))
    records = evaluate_policy(lambda s: Action.STRAIGHT, episodes=5, config=cfg)
    assert [r.initial_state_index for r in records] == [0, 1, 0, 1, 0]
    assert [r.episode for r in records] == [1, 2, 3, 4, 5]


def test_greedy_repeats_are_deterministic():
    agent = QLearningAgent(epsilon=1.0, seed=1)  # epsilon must be ignored
    sel = make_greedy_selector(agent)
    records = evaluate_policy(sel, episodes=10)
    assert len({(r.total_reward, r.steps, r.apples) for r in records}) == 1


def test_evaluation_does_not_learn_or_explore():
    agent = QLearningAgent(epsilon=0.9, seed=3)
    state = SnakeEnv().reset(start_index=0)[0]
    agent.values_for(state)[int(Action.STRAIGHT)] = 2.0
    table, eps, rng = copy.deepcopy(agent.q_table), agent.epsilon, agent._rng.getstate()
    evaluate_policy(make_greedy_selector(agent), episodes=3)
    assert agent.q_table == table and agent.epsilon == eps
    assert agent._rng.getstate() == rng

    policy = SoftmaxPolicy(seed=4)
    logits, rng = copy.deepcopy(policy.logits), policy._rng.getstate()
    evaluate_policy(make_greedy_selector(policy), episodes=3)
    assert policy.logits == logits and policy._rng.getstate() == rng


def test_dict_policy_and_unknown_model():
    state = SnakeEnv().reset(start_index=0)[0]
    sel = make_greedy_selector({state: Action.STRAIGHT})
    assert sel(state) is Action.STRAIGHT
    with pytest.raises(KeyError):
        sel(replace(state, food=None))
    with pytest.raises(TypeError):
        make_greedy_selector(object())


def test_invalid_episode_count():
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            evaluate_policy(lambda s: Action.LEFT, episodes=bad)


# ---------- metric calculations ----------

def test_summarize_run_hand_calculated():
    records = [rec(120, 3, True, 13), rec(100, 3, True, 15),
               rec(-20, 0, False, 1), rec(-60, 1, False, 60)]
    run = summarize_run(records, 2.5)
    assert run.mean_total_reward == pytest.approx(35.0)
    assert run.win_rate == 0.5
    assert run.mean_apples == pytest.approx(1.75)
    assert run.mean_winning_steps == 14.0
    assert run.training_seconds == 2.5 and run.episodes == 4


def test_no_winning_episodes_gives_none():
    run = summarize_run([rec(-20, 0, False, 1)], 0.1)
    assert run.win_rate == 0 and run.mean_winning_steps is None


def test_summarize_method_variability_and_missing_wins():
    runs = [
        summarize_run([rec(10, 1, True, 10, run=1)], 1.0),
        summarize_run([rec(20, 2, True, 20, run=2)], 3.0),
        summarize_run([rec(-20, 0, False, 1, run=3)], 2.0),
    ]
    row = summarize_method(runs)
    assert row["runs"] == 3 and row["episodes_per_run"] == 1
    assert row["mean_total_reward_mean"] == pytest.approx(10 / 3)
    assert row["mean_total_reward_std"] == pytest.approx(20.81666, abs=1e-4)
    assert row["mean_winning_steps_mean"] == 15.0  # run 3 excluded
    assert row["runs_with_wins"] == 2
    assert row["training_seconds_mean"] == 2.0
    assert row["training_seconds_std"] == pytest.approx(1.0)


def test_single_run_std_is_zero_and_all_na():
    row = summarize_method([summarize_run([rec(-20, 0, False, 1)], 1.0)])
    assert row["mean_total_reward_std"] == 0.0
    assert row["mean_winning_steps_mean"] is None
    assert row["mean_winning_steps_std"] is None


# ---------- end to end (small budgets) ----------

@pytest.fixture(scope="module")
def small(tmp_path_factory):
    out = tmp_path_factory.mktemp("metrics")
    result = run_evaluation(runs=2, episodes=4, train_episodes=20,
                            base_seed=7, output_dir=out)
    return result, out


def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_end_to_end_counts_and_csvs(small):
    result, out = small
    assert len(result.episodes) == 3 * 2 * 4
    assert {s["method"] for s in result.summary} == {
        "value_iteration", "q_learning", "reinforce"}
    raw = read(out / "evaluation_episodes.csv")
    assert len(raw) == 24
    assert {"method", "run", "training_seed", "episode", "total_reward",
            "apples", "success", "steps"} <= raw[0].keys()
    assert len(read(out / "evaluation_runs.csv")) == 6
    summary = {r["method"]: r for r in read(out / "evaluation_summary.csv")}
    assert len(summary) == 3
    assert summary["value_iteration"]["training_episodes"] == "0"
    assert summary["q_learning"]["training_episodes"] == "20"
    assert summary["q_learning"]["runs"] == "2"


def test_value_iteration_wins_every_episode(small):
    result, _ = small
    vi = next(s for s in result.summary if s["method"] == "value_iteration")
    assert vi["win_rate_mean"] == 1.0
    assert vi["mean_total_reward_mean"] == 120
    assert vi["mean_winning_steps_mean"] == 13
    assert vi["mean_total_reward_std"] == 0.0  # seed-independent planner


def test_missing_wins_written_as_na(small):
    result, _ = small
    q = next(s for s in result.summary if s["method"] == "q_learning")
    assert q["win_rate_mean"] == 0.0  # 20 training episodes are not enough
    from evaluation.evaluate import write_results
    import tempfile, pathlib
    with tempfile.TemporaryDirectory() as tmp:
        write_results(result, pathlib.Path(tmp))
        rows = {r["method"]: r for r in read(pathlib.Path(tmp) / "evaluation_summary.csv")}
    assert rows["q_learning"]["mean_winning_steps_mean"] == NA


def test_evaluation_is_reproducible(tmp_path):
    kwargs = dict(methods=("q_learning", "reinforce"), runs=2, episodes=3,
                  train_episodes=15, base_seed=11, output_dir=None)
    a, b = run_evaluation(**kwargs), run_evaluation(**kwargs)
    strip = lambda res: [replace(r) for r in res.episodes]
    assert strip(a) == strip(b)


def test_invalid_arguments():
    with pytest.raises(ValueError):
        run_evaluation(runs=0, output_dir=None)
    with pytest.raises(ValueError):
        run_evaluation(methods=("nope",), output_dir=None)
