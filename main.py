"""Unified command-line entry point for the Snake AI project."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from agents.q_learning import QLearningAgent
from agents.reinforce import SoftmaxPolicy
from configs.robustness import CONDITIONS
from configs.settings import (
    EXPERIMENT_CONFIG,
    GAME_CONFIG,
    REWARD_CONFIG,
    RL_CONFIG,
)
from evaluation.evaluate import (
    EvaluationResult,
    evaluate_policy,
    make_greedy_selector,
    summarize_method,
    summarize_run,
    write_results,
)
from evaluation import robustness
from training.model_io import (
    load_model,
    save_q_learning_agent,
    save_reinforce_policy,
    save_value_iteration_policy,
)
from training.train import run_training


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
DEFAULT_EVALUATION_DIR = PROJECT_ROOT / "results" / "evaluation"

ALGORITHMS = ("q_learning", "reinforce", "value_iteration")

EXPECTED_MODEL_TYPES = {
    "q_learning": QLearningAgent,
    "reinforce": SoftmaxPolicy,
    "value_iteration": dict,
}


def positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be an integer") from None

    if number < 1:
        raise argparse.ArgumentTypeError("must be greater than zero")

    return number


def positive_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a number") from None

    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be positive and finite")

    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Snake AI command-line interface. "
            "Available modes: train, evaluate, robustness, demo."
        ),
    )

    subparsers = parser.add_subparsers(
        dest="mode",
        required=True,
        help="operation to perform",
    )

    # -------------------- TRAIN --------------------

    train_parser = subparsers.add_parser(
        "train",
        help="train and save one algorithm",
        description=(
            "Train one algorithm and save its policy. "
            "Value Iteration uses planning limits instead of episodes."
        ),
    )

    train_parser.add_argument(
        "--algorithm",
        required=True,
        choices=ALGORITHMS,
        help="q_learning, reinforce, or value_iteration",
    )
    train_parser.add_argument(
        "--episodes",
        type=positive_int,
        default=None,
        help="training episodes for Q-Learning and REINFORCE",
    )
    train_parser.add_argument(
        "--seed",
        type=int,
        default=RL_CONFIG.random_seed,
    )
    train_parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
    )
    train_parser.add_argument(
        "--metrics-dir",
        type=Path,
        default=DEFAULT_METRICS_DIR,
    )
    train_parser.add_argument(
        "--progress-every",
        type=int,
        default=0,
    )
    train_parser.add_argument(
        "--max-states",
        type=positive_int,
        default=None,
        help="Value Iteration state enumeration limit",
    )
    train_parser.add_argument(
        "--max-seconds",
        type=positive_float,
        default=None,
        help="Value Iteration state enumeration time limit",
    )
    train_parser.add_argument(
        "--max-iterations",
        type=positive_int,
        default=None,
        help="Value Iteration Bellman iteration limit",
    )
    train_parser.add_argument(
        "--tolerance",
        type=positive_float,
        default=None,
        help="Value Iteration convergence tolerance",
    )

    # -------------------- EVALUATE --------------------

    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="evaluate an existing saved model without training",
        description=(
            "Load one saved model and evaluate its greedy policy. "
            "This mode does not open a Pygame window."
        ),
    )

    evaluate_parser.add_argument(
        "--algorithm",
        required=True,
        choices=ALGORITHMS,
    )
    evaluate_parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
    )
    evaluate_parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="optional direct path to a model JSON file",
    )
    evaluate_parser.add_argument(
        "--episodes",
        type=positive_int,
        default=EXPERIMENT_CONFIG.evaluation_episodes,
    )
    evaluate_parser.add_argument(
        "--seed",
        type=int,
        default=RL_CONFIG.random_seed,
    )
    evaluate_parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_EVALUATION_DIR,
    )

    robustness_parser = subparsers.add_parser(
        "robustness", help="evaluate the frozen policies across all four conditions",
        description=robustness.__doc__,
    )
    robustness.add_arguments(robustness_parser)
    robustness_parser.set_defaults(robustness_parser=robustness_parser)

    # -------------------- DEMO --------------------

    demo_parser = subparsers.add_parser(
        "demo",
        help="open the interactive robustness demonstration",
        description=(
            "Play verified frozen policies in the Original, Starting States, "
            "Action Noise, and Food Reward conditions."
        ),
    )

    demo_parser.add_argument(
        "--model-dir", "--experiment-dir", dest="legacy_demo_source", help=argparse.SUPPRESS,
    )
    demo_parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="training seed for the frozen policy",
    )
    demo_parser.add_argument("--robustness", action="store_true", help="compatibility alias for demo")
    demo_parser.add_argument("--variant", choices=CONDITIONS, default="original",
                             help="initial condition (default: original)")
    demo_parser.add_argument("--policy-dir", type=Path, default=robustness.POLICIES_DIR,
                             help="directory with the frozen manifest.json and models")
    demo_parser.add_argument("--demo-seed", type=int, default=robustness.EVALUATION_SEED_BASE,
                             help="environment RNG seed for demo playback")
    demo_parser.add_argument(
        "--fps",
        type=positive_int,
        default=60,
    )
    demo_parser.add_argument(
        "--steps-per-second",
        type=positive_int,
        default=5,
    )

    return parser


def run_train(args: argparse.Namespace) -> int:
    args.model_dir.mkdir(parents=True, exist_ok=True)

    result = run_training(
        args.algorithm,
        episodes=args.episodes,
        seed=args.seed,
        config=GAME_CONFIG,
        output_dir=args.metrics_dir,
        max_states=args.max_states,
        max_seconds=args.max_seconds,
        max_iterations=args.max_iterations,
        tolerance=args.tolerance,
        rl_config=RL_CONFIG,
        progress_every=args.progress_every,
    )

    if result.policy is None:
        planning = result.planning_result
        solution = getattr(planning, "solution", None)
        reason = getattr(solution, "stopping_reason", "unknown")
        raise RuntimeError(
            f"{args.algorithm} did not produce a usable model. "
            f"Planning result: {reason}"
        )

    model_path = args.model_dir / f"{args.algorithm}.json"

    metadata = {
        "seed": args.seed,
        "training_episodes": len(result.metrics),
        "training_seconds": float(result.total_elapsed_seconds),
    }

    common_options = {
        "game_config": GAME_CONFIG,
        "reward_config": REWARD_CONFIG,
        "rl_config": RL_CONFIG,
        "metadata": metadata,
    }

    if args.algorithm == "q_learning":
        save_q_learning_agent(
            result.policy,
            model_path,
            **common_options,
        )

    elif args.algorithm == "reinforce":
        save_reinforce_policy(
            result.policy,
            model_path,
            alpha=RL_CONFIG.reinforce_alpha,
            gamma=RL_CONFIG.gamma,
            **common_options,
        )

    else:
        save_value_iteration_policy(
            result.policy,
            model_path,
            gamma=RL_CONFIG.gamma,
            tolerance=(
                RL_CONFIG.value_iteration_tolerance
                if args.tolerance is None
                else args.tolerance
            ),
            seed=args.seed,
            **common_options,
        )

    print(f"Training completed: {args.algorithm}")
    print(f"Model saved to: {model_path}")
    print(f"Training time: {result.total_elapsed_seconds:.3f} seconds")
    print(f"Training episodes: {len(result.metrics)}")

    return 0


def load_evaluation_model(
    algorithm: str,
    model_dir: Path,
    model_path: Path | None = None,
):
    path = model_path or model_dir / f"{algorithm}.json"

    if not path.is_file():
        raise FileNotFoundError(
            f"Model file not found: {path}. "
            f"Train {algorithm} first or provide --model."
        )

    loaded = load_model(
        path,
        game_config=GAME_CONFIG,
        reward_config=REWARD_CONFIG,
        rl_config=RL_CONFIG,
        return_metadata=True,
    )

    if not isinstance(loaded, tuple) or len(loaded) != 3:
        raise RuntimeError(
            "The model loader returned an unexpected result."
        )

    model, metadata, parameters = loaded

    expected_type = EXPECTED_MODEL_TYPES[algorithm]

    if not isinstance(model, expected_type):
        raise ValueError(
            f"Model algorithm mismatch. Expected {algorithm}, "
            f"but the loaded model has type {type(model).__name__}."
        )

    if not isinstance(metadata, dict):
        metadata = {}

    return model, metadata, parameters, path


def run_evaluate(args: argparse.Namespace) -> int:
    model, metadata, _, model_path = load_evaluation_model(
        args.algorithm,
        args.model_dir,
        args.model,
    )

    selector = make_greedy_selector(model)

    records = evaluate_policy(
        selector,
        method=args.algorithm,
        run=1,
        training_seed=args.seed,
        episodes=args.episodes,
        config=GAME_CONFIG,
        rewards=REWARD_CONFIG,
        gamma=RL_CONFIG.gamma,
        policy_mode="greedy",
    )

    training_seconds = metadata.get("training_seconds", 0.0)

    if not isinstance(training_seconds, (int, float)):
        training_seconds = 0.0

    run_record = summarize_run(
        records,
        training_seconds=float(training_seconds),
    )

    summary_row = summarize_method([run_record])
    summary_row["training_episodes"] = metadata.get(
        "training_episodes",
        0 if args.algorithm == "value_iteration" else None,
    )

    result = EvaluationResult(
        episodes=records,
        runs=[run_record],
        summary=[summary_row],
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_results(result, args.output_dir)

    print(f"Evaluation completed: {args.algorithm}")
    print(f"Model loaded from: {model_path}")
    print(f"Episodes evaluated: {len(records)}")
    print(f"Mean reward: {run_record.mean_total_reward:.3f}")
    print(f"Win rate: {run_record.win_rate:.2%}")
    print(f"Results saved to: {args.output_dir}")

    return 0


def run_demo_mode(args: argparse.Namespace) -> int:
    # Import the renderer only for demo mode.
    # Training and evaluation do not initialize the Pygame display.
    from visualization.renderer import run_demo

    run_demo(
        frames_per_second=args.fps,
        steps_per_second=args.steps_per_second,
        variant=args.variant,
        policy_dir=args.policy_dir,
        training_seed=args.seed,
        demo_seed=args.demo_seed,
    )

    return 0


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.mode == "demo" and args.legacy_demo_source is not None:
        parser.error("demo no longer accepts --model-dir or --experiment-dir. "
                     "Use 'python main.py demo' with the default frozen policies "
                     "or 'python main.py demo --policy-dir PATH' with a frozen manifest.")

    try:
        if args.mode == "train":
            return run_train(args)

        if args.mode == "evaluate":
            return run_evaluate(args)

        if args.mode == "robustness":
            robustness.run_cli(args, args.robustness_parser)
            return 0

        if args.mode == "demo":
            return run_demo_mode(args)

        parser.error(f"Unsupported mode: {args.mode}")

    except (OSError, ValueError, TypeError, RuntimeError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
