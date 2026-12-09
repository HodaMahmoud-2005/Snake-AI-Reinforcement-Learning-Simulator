"""Run isolated, reproducible Snake experiments with the shared pipeline."""

import argparse
import csv
import json
import platform
import statistics
from dataclasses import asdict, replace
from pathlib import Path

from configs.settings import EXPERIMENT_CONFIG as DEFAULTS, GAME_CONFIG, REWARD_CONFIG, RL_CONFIG
from evaluation.evaluate import (
    METHODS, EvaluationResult, evaluate_policy, make_greedy_selector,
    make_stochastic_selector, summarize_method, summarize_run, write_results,
)
from training.freeze_policies import POLICIES_DIR, freeze_policies
from training.model_io import (
    load_model, save_q_learning_agent, save_reinforce_policy, save_value_iteration_policy,
)
from training.train import _write_csv, run_training
from visualization.plots import generate_experiment_plots

ROOT = Path(__file__).resolve().parents[1] / "results" / "experiments"
TUNING_GRID = {
    "q_learning": {
        "q_learning_alpha": (0.05, 0.1, 0.2),
        "epsilon_decay": (0.999, 0.9995, 0.9998),
        "epsilon_min": (0.01, 0.05, 0.1),
    },
    "reinforce": {"reinforce_alpha": (0.001, 0.005, 0.01, 0.02)},
}


def _json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _table(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _export(path, rows):
    if rows:
        _write_csv(path, rows, list(rows[0]))


def _model(result, path, args, rl, seed, variant):
    metadata = {
        "experiment_mode": args.mode, "variant": variant,
        "training_episodes": len(result.metrics), "evaluation_episodes": args.evaluation_episodes,
        "evaluation_modes": ["greedy", "stochastic"] if result.method == "reinforce" else ["greedy"],
        "training_seed": seed, "rl_config": asdict(rl),
    }
    policy = result.policy
    if result.method == "value_iteration":
        metadata["converged"] = result.planning_result.solution.converged
        save_value_iteration_policy(
            policy, path, gamma=rl.gamma, tolerance=rl.value_iteration_tolerance,
            converged=metadata["converged"], seed=seed, metadata=metadata,
        )
    elif result.method == "q_learning":
        save_q_learning_agent(policy, path, metadata=metadata)
    else:
        save_reinforce_policy(policy, path, alpha=rl.reinforce_alpha, gamma=rl.gamma,
                              metadata=metadata)
    return load_model(path)


def _run(root, args, methods, overrides, variant):
    episodes, runs, summaries, training = [], [], [], []
    for method in methods:
        rl = replace(RL_CONFIG, **overrides.get(method, {}))
        mode_runs = {}
        for index, seed in enumerate(args.seeds, 1):
            folder = root / "runs" / method / f"seed_{seed}"
            result = run_training(
                method, episodes=args.episodes, seed=seed, rl_config=rl,
                progress_every=args.progress_every,
                max_iterations=args.max_iterations if method == "value_iteration" else None,
                output_dir=folder / "metrics",
            )
            if result.policy is None:
                raise RuntimeError(f"{method}: {result.planning_result.solution.stopping_reason}")
            history = result.metrics
            last = history[-args.moving_average:]
            first_win = next((row for row in history if row.success), None)
            training.append({
                "method": method, "seed": seed, "episodes": len(history),
                "total_elapsed_seconds": result.total_elapsed_seconds,
                "planning_seconds": result.total_elapsed_seconds if not history else 0,
                "planning_sweeps": len(result.dp_residuals or ()),
                "environment_interactions": history[-1].cumulative_interactions if history else 0,
                "mean_reward": statistics.fmean(r.episode_return for r in history) if history else None,
                "mean_discounted_return": statistics.fmean(r.discounted_return for r in history) if history else None,
                "win_rate": statistics.fmean(r.success for r in history) if history else None,
                "mean_apples": statistics.fmean(r.apples for r in history) if history else None,
                "mean_steps": statistics.fmean(r.steps for r in history) if history else None,
                "final_window_win_rate": statistics.fmean(r.success for r in last) if last else None,
                "first_win_episode": first_win.episode if first_win else None,
                "first_win_interactions": first_win.cumulative_interactions if first_win else None,
            })
            policy = result.policy
            if args.save_models or args.mode in ("baseline", "smoke"):
                policy = _model(result, folder / "models" / f"{method}.json", args, rl, seed, variant)
            selectors = {"greedy": make_greedy_selector(policy)}
            if method == "reinforce":
                selectors["stochastic"] = make_stochastic_selector(policy, seed)
            seed_episodes, seed_runs = [], []
            for mode, selector in selectors.items():
                records = evaluate_policy(
                    selector, method=method, run=index, training_seed=seed,
                    episodes=args.evaluation_episodes, gamma=rl.gamma, policy_mode=mode,
                )
                summary = summarize_run(records, result.total_elapsed_seconds)
                mode_runs.setdefault(mode, []).append(summary)
                seed_episodes.extend(records)
                seed_runs.append(summary)
            write_results(EvaluationResult(seed_episodes, seed_runs, [
                dict(summarize_method([row]), training_episodes=len(history)) for row in seed_runs
            ]), folder / "metrics")
            episodes.extend(seed_episodes)
            runs.extend(seed_runs)
        summaries.extend(
            dict(summarize_method(rows), training_episodes=0 if method == "value_iteration" else args.episodes)
            for rows in mode_runs.values()
        )
    _export(root / "training_summary.csv", training)
    write_results(EvaluationResult(episodes, runs, summaries), root)
    report = [f"# {variant.title()} experiment", "",
              f"Training seeds {args.seeds}. Evaluation uses the approved deterministic start schedule.", "",
              "| Method | Mode | Win rate | Mean reward | Discounted return |",
              "|---|---|---:|---:|---:|"]
    for row in summaries:
        report.append(f"| {row['method']} | {row['policy_mode']} | {row['win_rate_mean']:.1%} | "
                      f"{row['mean_total_reward_mean']:.2f} | {row['mean_discounted_return_mean']:.2f} |")
    (root / "experiment_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return summaries


def _tune(root, args):
    selected, results = {}, []
    for method in args.algorithms:
        current = {}
        cache = {}
        primary = "stochastic" if method == "reinforce" else "greedy"
        for parameter, values in TUNING_GRID[method].items():
            best = None
            # Incumbent first so an exact tie preserves it.
            incumbent = current.get(parameter, getattr(RL_CONFIG, parameter))
            for value in dict.fromkeys((incumbent, *values)):
                trial = {**current, parameter: value}
                key = tuple((name, trial.get(name, getattr(RL_CONFIG, name)))
                            for name in TUNING_GRID[method])
                if key not in cache:
                    folder = root / "candidates" / method / f"candidate_{len(cache) + 1:02}"
                    folder.mkdir(parents=True)
                    _json(folder / "experiment_config.json", {
                        "method": method, "rl_config": asdict(replace(RL_CONFIG, **trial)),
                        "seeds": args.seeds, "episodes": args.episodes,
                        "evaluation_episodes": args.evaluation_episodes,
                    })
                    rows = _run(folder, args, [method], {method: trial}, "tuning")
                    cache[key] = folder, next(r for r in rows if r["policy_mode"] == primary)
                folder, row = cache[key]
                score = (row["win_rate_mean"], row["mean_discounted_return_mean"],
                         -row["win_rate_std"])
                results.append({
                    "method": method, "stage": parameter, "value": value,
                    "candidate": folder.relative_to(root).as_posix(), "policy_mode": primary,
                    "win_rate": score[0], "discounted_return": score[1], "win_rate_std": -score[2],
                })
                if best is None or score > best[0]:
                    best = score, trial
            current = best[1]
        selected[method] = current
    _export(root / "evaluation_summary.csv", results)
    _json(root / "selected_config.json", {"algorithms": selected, "tuning_seeds": args.seeds})
    lines = ["# Tuning experiment", "",
             "Coordinate-wise search using win rate, discounted return, then lower seed variability.",
             "Exact ties retain the incumbent. Q-Learning uses greedy and REINFORCE uses stochastic evaluation.",
             "", "Selected parameters are in selected_config.json. Per-candidate measurements are in candidates/."]
    (root / "experiment_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _compare(root, baseline, tuned):
    original = {(r["method"], r["policy_mode"]): r for r in baseline}
    rows = []
    for row in tuned:
        previous = original[row["method"], row["policy_mode"]]
        comparison = {key: row[key] for key in ("method", "policy_mode")}
        for metric in ("win_rate_mean", "mean_total_reward_mean", "mean_discounted_return_mean",
                       "training_seconds_mean"):
            comparison[f"baseline_{metric}"] = previous[metric]
            comparison[f"tuned_{metric}"] = row[metric]
            comparison[f"delta_{metric}"] = row[metric] - previous[metric]
        rows.append(comparison)
    _export(root / "comparison_summary.csv", rows)
    _export(root / "evaluation_summary.csv", [
        {"variant": variant, **row} for variant, data in (("baseline", baseline), ("tuned", tuned))
        for row in data
    ])
    _export(root / "training_summary.csv", [
        {"variant": variant, **row} for variant in ("baseline", "tuned")
        for row in _table(root / variant / "training_summary.csv")
    ])
    lines = ["# Paired benchmark", "", "| Method | Mode | Baseline win rate | Tuned win rate | Delta reward |",
             "|---|---|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['method']} | {row['policy_mode']} | {row['baseline_win_rate_mean']:.1%} | "
                     f"{row['tuned_win_rate_mean']:.1%} | {row['delta_mean_total_reward_mean']:+.3f} |")
    (root / "experiment_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _options(parser, args):
    related = {
        "plots": ("output_dir", "moving_average"),
        "smoke": ("config",),
        "baseline": (),
        "tune": (),
        "benchmark": ("config", "baseline_dir"),
    }
    if args.mode == "plots":
        if args.output_dir is None or any(
            value is not None and value is not False
            for key, value in vars(args).items() if key not in (*related["plots"], "mode")
        ):
            parser.error("plots requires --output-dir and accepts --moving-average")
    else:
        for key in ("config", "baseline_dir"):
            if getattr(args, key) is not None and key not in related[args.mode]:
                parser.error(f"--{key.replace('_', '-')} is unsupported in {args.mode} mode")
        if args.mode == "benchmark" and args.config is None:
            parser.error("benchmark requires --config")
    smoke = args.mode == "smoke"
    args.episodes = args.episodes if args.episodes is not None else (10 if smoke else RL_CONFIG.training_episodes)
    args.evaluation_episodes = (args.evaluation_episodes if args.evaluation_episodes is not None
                                else 5 if smoke else DEFAULTS.evaluation_episodes)
    args.progress_every = DEFAULTS.progress_every if args.progress_every is None else args.progress_every
    args.moving_average = DEFAULTS.moving_average if args.moving_average is None else args.moving_average
    args.max_iterations = DEFAULTS.max_iterations
    if args.algorithms is None:
        args.algorithms = list(TUNING_GRID if args.mode == "tune" else METHODS)
    if args.seeds is None:
        args.seeds = list({"tune": (45, 46, 47), "benchmark": (48, 49, 50),
                          "smoke": DEFAULTS.seeds[:1]}.get(args.mode, DEFAULTS.seeds))
    if min(args.episodes, args.evaluation_episodes, args.moving_average) < 1 or args.progress_every < 0:
        parser.error("episode budgets and moving average must be positive, and progress frequency nonnegative")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.algorithms)) != len(args.algorithms):
        parser.error("seeds and algorithms must be unique")
    if args.mode == "tune" and "value_iteration" in args.algorithms:
        parser.error("tune accepts the two sampling algorithms")


def _load_overrides(args):
    if args.config is None:
        return {}
    data = json.loads(args.config.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) - {"algorithms", "tuning_seeds", "max_iterations"}:
        raise ValueError("Expected config fields algorithms, tuning_seeds or max_iterations")
    tuning_seeds = data.get("tuning_seeds", [])
    if not isinstance(tuning_seeds, list) or any(type(seed) is not int for seed in tuning_seeds):
        raise ValueError("tuning_seeds must be a list of integers")
    if args.mode == "benchmark" and set(args.seeds).intersection(tuning_seeds):
        raise ValueError("Benchmark seeds must be independent of tuning seeds")
    if "max_iterations" in data:
        args.max_iterations = data["max_iterations"]
        if (type(args.max_iterations) is not int or args.max_iterations < 1
                or "value_iteration" not in args.algorithms):
            raise ValueError("max_iterations requires Value Iteration and a positive integer")
    overrides = data.get("algorithms", {})
    if not isinstance(overrides, dict):
        raise ValueError("algorithms must map methods to parameter overrides")
    for method, params in overrides.items():
        if (method not in TUNING_GRID or method not in args.algorithms
                or not isinstance(params, dict) or set(params) - TUNING_GRID[method].keys()):
            raise ValueError(f"Unsupported configuration overrides for {method}")
    return overrides


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True,
                        choices=("smoke", "baseline", "tune", "benchmark", "plots", "freeze"))
    parser.add_argument("--algorithms", nargs="+", choices=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int)
    for option in ("episodes", "evaluation-episodes", "progress-every", "moving-average"):
        parser.add_argument(f"--{option}", type=int)
    for option in ("output-dir", "config", "baseline-dir"):
        parser.add_argument(f"--{option}", type=Path)
    parser.add_argument("--save-models", action="store_true")
    parser.add_argument("--generate-plots", action="store_true")
    args = parser.parse_args(argv)
    if args.mode == "freeze":
        if any(value is not None and value is not False
               for key, value in vars(args).items() if key not in ("mode", "output_dir")):
            parser.error("freeze uses the locked original-game protocol and accepts only --output-dir")
        try:
            root = freeze_policies(args.output_dir or POLICIES_DIR)
        except (OSError, ValueError, RuntimeError) as error:
            parser.error(str(error))
        print(f"Verified frozen policies written to {root}")
        return root
    _options(parser, args)
    root = (args.output_dir or ROOT / ("tuning" if args.mode == "tune" else args.mode)).resolve()
    try:
        if args.mode == "plots":
            generate_experiment_plots(root, window=args.moving_average)
            return root
        overrides = _load_overrides(args)
        historical = None
        if args.baseline_dir is not None:
            source = args.baseline_dir.resolve()
            manifest = json.loads((source / "experiment_config.json").read_text(encoding="utf-8"))
            if manifest.get("mode") != "baseline":
                raise ValueError("--baseline-dir must identify a completed baseline experiment")
            historical = _table(source / "evaluation_summary.csv")
        root.mkdir(parents=True, exist_ok=False)
        _json(root / "experiment_config.json", {
            "mode": args.mode, "algorithms": args.algorithms, "seeds": args.seeds,
            "episodes": args.episodes, "evaluation_episodes": args.evaluation_episodes,
            "progress_every": args.progress_every, "moving_average": args.moving_average,
            "max_iterations": args.max_iterations, "baseline_defaults": asdict(RL_CONFIG),
            "game": asdict(GAME_CONFIG), "rewards": asdict(REWARD_CONFIG), "overrides": overrides,
            "baseline_dir": str(args.baseline_dir) if args.baseline_dir else None,
            "save_models": args.save_models or args.mode in ("baseline", "smoke"),
            "generate_plots": args.generate_plots or args.mode in ("baseline", "smoke"),
            "python": platform.python_version(), "platform": platform.platform(),
        })
        if args.mode == "tune":
            _tune(root, args)
        elif args.mode == "benchmark":
            if historical is not None:
                _export(root / "historical_baseline_summary.csv", historical)
            baseline = _run(root / "baseline", args, args.algorithms, {}, "baseline")
            tuned = _run(root / "tuned", args, args.algorithms, overrides, "tuned")
            _compare(root, baseline, tuned)
        else:
            _run(root, args, args.algorithms, overrides, args.mode)
        if args.generate_plots or args.mode in ("baseline", "smoke"):
            generate_experiment_plots(root, window=args.moving_average)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(f"Experiment artifacts written to {root}")
    return root


if __name__ == "__main__":
    main()
