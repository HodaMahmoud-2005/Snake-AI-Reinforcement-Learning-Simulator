"""Generate paired robustness tables and figures from the raw SNAKE-28 CSV."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev

from configs.robustness import CONDITIONS, FROZEN_POLICY_MODE, FROZEN_TRAINING_SEEDS, STARTING_STATES_CONFIG
from evaluation.evaluate import METHODS, _write_csv
from evaluation.robustness import EPISODE_FIELDS, EPISODES_FILE, OUTPUT_DIR, PRIMARY_EPISODES, _validate_records
from visualization.plots import METHOD_NAMES
from visualization.robustness_plots import CONDITION_NAMES, save_comparison_figures


INPUT_CSV = OUTPUT_DIR / EPISODES_FILE
METRICS_DIR = OUTPUT_DIR.parent
INTEGER_FIELDS = (
    "training_seed", "evaluation_seed", "episode_id", "start_state_id", "apples", "steps",
    "unseen_state_count", "fallback_count", "action_noise_count",
)
GROUP_FIELDS = ("algorithm", "policy_mode", "condition")
DIAGNOSTICS = (
    "mean_apples", "mean_steps", "collision_rate", "truncation_rate", "unseen_state_rate",
    "fallback_rate", "mean_action_noise_count", "action_noise_rate",
)
SEED_FIELDS = (*GROUP_FIELDS, "training_seed", "n_episodes", "mean_return", "success_rate",
               "return_delta", "success_delta_pp", *DIAGNOSTICS)
SUMMARY_FIELDS = (
    *GROUP_FIELDS, "n_seeds", "episodes_per_seed", "n_episodes",
    "mean_return", "return_sd", "success_rate", "success_rate_sd",
    "return_delta", "return_delta_sd", "success_delta_pp", "success_delta_sd_pp", *DIAGNOSTICS,
)


def read_episodes(path):
    """Parse the saved episode schema, retaining its exact success definition."""
    rows = []
    with Path(path).open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not set(EPISODE_FIELDS).issubset(reader.fieldnames):
            raise ValueError(f"{path}: missing required episode columns")
        for row in reader:
            try:
                if any(row[field] in ("", None) for field in EPISODE_FIELDS) or None in row:
                    raise ValueError("missing or extra field")
                success = {"True": True, "False": False}[row["success"]]
                rows.append({
                    **{field: row[field] for field in EPISODE_FIELDS},
                    **{field: int(row[field]) for field in INTEGER_FIELDS},
                    "total_reward": float(row["total_reward"]),
                    "success": success,
                })
            except (TypeError, ValueError, KeyError) as error:
                raise ValueError(f"{path}:{reader.line_num}: invalid episode row") from error
    return rows


def _seed_metrics(group):
    count = len(group)
    steps = sum(row["steps"] for row in group)
    noise = sum(row["action_noise_count"] for row in group)
    return {
        "n_episodes": count,
        "mean_return": fmean(row["total_reward"] for row in group),
        "success_rate": fmean(row["success"] for row in group),
        "mean_apples": fmean(row["apples"] for row in group),
        "mean_steps": steps / count,
        "collision_rate": fmean(row["termination_reason"].endswith("_collision") for row in group),
        "truncation_rate": fmean(row["termination_reason"] == "step_limit" for row in group),
        "unseen_state_rate": sum(row["unseen_state_count"] for row in group) / steps,
        "fallback_rate": sum(row["fallback_count"] for row in group) / steps,
        "mean_action_noise_count": noise / count,
        "action_noise_rate": noise / steps,
    }


def aggregate_episodes(rows, *, training_seeds=FROZEN_TRAINING_SEEDS, episodes=PRIMARY_EPISODES):
    """Validate the episode grid, then return seed metrics and paired summaries."""
    training_seeds = tuple(training_seeds)
    if len(training_seeds) < 2 or len(set(training_seeds)) != len(training_seeds):
        raise ValueError("At least two distinct training seeds are required for sample SD.")
    schedule_sizes = dict.fromkeys(CONDITIONS, 1)
    schedule_sizes["starting_states"] = len(STARTING_STATES_CONFIG.start_states)
    modes = {row["policy_mode"] for row in rows}
    if modes - {FROZEN_POLICY_MODE, "stochastic"}:
        raise ValueError("Unsupported evaluation policy mode.")
    mode_methods = {FROZEN_POLICY_MODE: METHODS}
    if "stochastic" in modes:
        mode_methods["stochastic"] = ("reinforce",)
    grouped = defaultdict(list)
    for row in rows:
        key = tuple(row[field] for field in GROUP_FIELDS) + (row["training_seed"],)
        grouped[key].append(row)

    by_seed, summaries = [], []
    for mode, methods in mode_methods.items():
        _validate_records([row for row in rows if row["policy_mode"] == mode], episodes, schedule_sizes,
                          methods=methods, training_seeds=training_seeds, policy_mode=mode)
        for method in methods:
            baseline = {seed: _seed_metrics(grouped[method, mode, "original", seed])
                        for seed in training_seeds}
            for condition in CONDITIONS:
                seed_rows = []
                identity = {"algorithm": method, "policy_mode": mode, "condition": condition}
                for seed in training_seeds:
                    original = baseline[seed]
                    metrics = (original if condition == "original"
                               else _seed_metrics(grouped[method, mode, condition, seed]))
                    seed_rows.append({
                        **identity, "training_seed": seed, **metrics,
                        "return_delta": metrics["mean_return"] - original["mean_return"],
                        "success_delta_pp": 100 * (metrics["success_rate"] - original["success_rate"]),
                    })
                by_seed.extend(seed_rows)
                summary = {
                    **identity, "n_seeds": len(seed_rows), "episodes_per_seed": episodes,
                    "n_episodes": sum(row["n_episodes"] for row in seed_rows),
                }
                for value, deviation in (
                    ("mean_return", "return_sd"), ("success_rate", "success_rate_sd"),
                    ("return_delta", "return_delta_sd"), ("success_delta_pp", "success_delta_sd_pp"),
                ):
                    values = [row[value] for row in seed_rows]
                    summary[value], summary[deviation] = fmean(values), stdev(values)
                summary.update({field: fmean(row[field] for row in seed_rows) for field in DIAGNOSTICS})
                summaries.append(summary)
    return by_seed, summaries


def _markdown_table(headers, rows):
    return "\n".join(
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in (headers, ["---"] * len(headers), *rows)
    )


def _mode_tables(rows):
    performance = []
    diagnostics = []
    for row in rows:
        name = METHOD_NAMES[row["algorithm"]], CONDITION_NAMES[row["condition"]]
        performance.append((
            *name, row["n_seeds"], row["n_episodes"],
            f"{row['mean_return']:.2f} ± {row['return_sd']:.2f}",
            f"{row['success_rate']:.2%} ± {100 * row['success_rate_sd']:.2f} pp",
            f"{row['return_delta']:+.2f} ± {row['return_delta_sd']:.2f}",
            f"{row['success_delta_pp']:+.2f} ± {row['success_delta_sd_pp']:.2f}",
        ))
        diagnostics.append((
            *name, f"{row['mean_apples']:.2f}", f"{row['mean_steps']:.2f}",
            *(f"{row[field]:.2%}" for field in DIAGNOSTICS[2:6]),
            f"{row['mean_action_noise_count']:.2f}", f"{row['action_noise_rate']:.2%}",
        ))
    return "\n\n".join((
        _markdown_table(
            ("Algorithm", "Condition", "Seeds", "Episodes", "Return ± SD", "Success ± SD",
             "Return change ± SD", "Success change ± SD (pp)"), performance,
        ),
        _markdown_table(
            ("Algorithm", "Condition", "Apples / episode", "Steps / episode", "Collision",
             "Truncation", "Unseen states / step", "Fallbacks / step",
             "Changed actions / episode", "Changed actions / step"), diagnostics,
        ),
    ))


def generate_metrics(input_csv=INPUT_CSV, output_dir=METRICS_DIR, *,
                     training_seeds=FROZEN_TRAINING_SEEDS, episodes=PRIMARY_EPISODES):
    """Regenerate all tables and figures from one validated raw episode input."""
    by_seed, summary = aggregate_episodes(read_episodes(input_csv), training_seeds=training_seeds,
                                         episodes=episodes)
    output_dir = Path(output_dir)
    report = [
        "# Held-out robustness comparisons",
        "Return is the undiscounted episode reward. Success is the fraction of episodes reaching "
        "three apples. Tables average within each training seed first, then report the mean and "
        "sample standard deviation (ddof=1) across seeds. Changes subtract each seed's original "
        "result from its variant result before averaging. Success changes are in percentage points (pp). "
        "The original rows show zero change by definition.",
        "Collision and truncation rates use episodes as the denominator. Unseen-state, fallback, "
        "and changed-action rates use decisions within each seed. Each seed contributes equally "
        "to the reported means.",
        "Reducing food reward from 10 to 5 can lower undiscounted return by 5 per apple mechanically. "
        "A frozen greedy policy can take the same actions, collect the same apples, and succeed at "
        "the same rate under the lower reward. Read return alongside success and the behavioral diagnostics.",
    ]
    for mode, heading in ((FROZEN_POLICY_MODE, "Primary greedy results"),
                          ("stochastic", "Secondary REINFORCE stochastic results")):
        rows = [row for row in summary if row["policy_mode"] == mode]
        if not rows:
            continue
        seed_rows = [row for row in by_seed if row["policy_mode"] == mode]
        prefix = "" if mode == FROZEN_POLICY_MODE else "stochastic_"
        _write_csv(output_dir / f"{prefix}metrics_by_seed.csv", seed_rows, SEED_FIELDS)
        _write_csv(output_dir / f"{prefix}comparison_summary.csv", rows, SUMMARY_FIELDS)
        figure_dir = output_dir / "figures"
        save_comparison_figures(rows, figure_dir if not prefix else figure_dir / "stochastic")
        report.extend((f"## {heading}", _mode_tables(rows)))
    (output_dir / "comparison_report.md").write_text(
        "\n\n".join(report) + "\n", encoding="utf-8", newline="\n",
    )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT_CSV)
    parser.add_argument("--output-dir", type=Path, default=METRICS_DIR)
    args = parser.parse_args(argv)
    try:
        summary = generate_metrics(args.input, args.output_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote {len(summary)} comparison rows and figures to {args.output_dir}")


if __name__ == "__main__":
    main()
