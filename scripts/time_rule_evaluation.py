"""Time the two scoring paths of update_rule_evaluation.score_rule: seconds per rule and their ratio.

    python scripts/time_rule_evaluation.py --rule adam --problems 8 --steps 30

``score_rule`` trains a rule on every problem of a set. On the batched path (``run_rule_on_problems``) it
evaluates the rule's graph once per step for all problems together; on the per-problem path
(``run_rule_on_problem``) once per step for every problem. This script scores one seed rule of
``update_rule_graph.SEED_RULES`` at its default learning rate times ``--learning-rate-factor`` on
``--problems`` problems of every family of ``--families`` (default: the training families of
``evolve_update_rules.py``, drawn from the seed of the meta-training problems of a run with ``--task-seed``)
for ``--steps`` steps. It scores the rule ``--repeats`` times on each path, the two paths in turn, after one
run of each that is not timed, with one intra-op thread as in scoring. It prints the seconds per rule of each
path (median and lowest over the repeats), the ratio of the per-problem time to the batched time, for each
path the number and the positions of the problems on which the rule diverged (problems are drawn family
after family, ``--problems`` of each), the largest difference between the per-problem log ratios of the two
paths and whether they agree on validity. When ``score_rule`` cannot run the rule on a path, it warns and
returns ``INVALID_SCORE``, which holds no per-problem value; the script then says so for that path and reports
an infinite largest difference.

The timings depend on what else runs on the machine, so the load average before and after is printed with
them.
"""

from __future__ import annotations

import argparse
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

REPOSITORY_DIRECTORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_DIRECTORY))

import torch  # noqa: E402

from evolve_update_rules import DEFAULT_TRAINING_FAMILIES, SEED_BASE_BY_PROBLEM_SET, load_neat_config  # noqa: E402
from update_rule_evaluation import SCORE_FIELDS, SCORING_PATHS, RuleScore, score_rule  # noqa: E402
from update_rule_graph import SEED_RULES, build_seed_genomes, scale_learning_rate  # noqa: E402
from update_rule_problems import PROBLEM_FAMILIES, make_problem_suite  # noqa: E402


def largest_difference_of_the_log_ratios(first: RuleScore, second: RuleScore) -> float:
    """The largest absolute difference between two scores in a per-problem log ratio; infinite when a value is
    NaN in one score only or when the scores hold values for different numbers of problems (``INVALID_SCORE``
    holds none)."""
    largest_difference = 0.0
    for field_name in SCORE_FIELDS:
        first_values = getattr(first, f"per_problem_{field_name}")
        second_values = getattr(second, f"per_problem_{field_name}")
        if len(first_values) != len(second_values):
            return math.inf
        for first_value, second_value in zip(first_values, second_values):
            if math.isnan(first_value) and math.isnan(second_value):
                continue
            if math.isnan(first_value) or math.isnan(second_value):
                return math.inf
            largest_difference = max(largest_difference, abs(first_value - second_value))
    return largest_difference


def diverged_problem_positions(score: RuleScore) -> Optional[List[int]]:
    """Positions of the problems on which the rule diverged; None for a score without per-problem values, the
    ``INVALID_SCORE`` of a rule that ``score_rule`` could not run."""
    if not score.per_problem_diverged:
        return None
    return [position for position, diverged in enumerate(score.per_problem_diverged) if diverged]


def time_both_paths(genome, genome_config, problems: Sequence, steps: int, repeats: int) -> Dict:
    """Seconds of every timed call of ``score_rule`` on each path and the score of each path."""
    scores: Dict[str, RuleScore] = {}
    seconds_by_path: Dict[str, List[float]] = {path: [] for path in SCORING_PATHS}
    for path in SCORING_PATHS:  # not timed: the first call of a path can pay for loading code
        scores[path] = score_rule(genome, genome_config, problems, steps, scoring_path=path)
    for repeat_index in range(repeats):
        # the order alternates, so that a change in the load of the machine during the repeats falls on both paths
        paths = SCORING_PATHS if repeat_index % 2 == 0 else tuple(reversed(SCORING_PATHS))
        for path in paths:
            start = time.perf_counter()
            score_rule(genome, genome_config, problems, steps, scoring_path=path)
            seconds_by_path[path].append(time.perf_counter() - start)
    return {"seconds_by_path": seconds_by_path, "scores": scores}


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rule", choices=list(SEED_RULES), default="adam", help="Seed rule to score.")
    parser.add_argument(
        "--learning-rate-factor", type=float, default=1.0, help="Factor on the default learning rate of the rule."
    )
    parser.add_argument("--problems", type=int, default=8, help="Problems per family.")
    parser.add_argument("--steps", type=int, default=30, help="Training steps per problem.")
    parser.add_argument(
        "--families",
        nargs="+",
        choices=sorted(PROBLEM_FAMILIES),
        default=list(DEFAULT_TRAINING_FAMILIES),
        help="Problem families; default: the training families of evolve_update_rules.py.",
    )
    parser.add_argument(
        "--task-seed",
        type=int,
        default=0,
        help="The problems are the meta-training problems of a run of evolve_update_rules.py with this task seed.",
    )
    parser.add_argument("--repeats", type=int, default=5, help="Timed calls of score_rule on each path.")
    return parser


def main(argument_list: Optional[Sequence[str]] = None) -> Dict:
    parser = build_argument_parser()
    args = parser.parse_args(argument_list)
    for option_name, value in (("--problems", args.problems), ("--steps", args.steps), ("--repeats", args.repeats)):
        if value < 1:
            parser.error(f"{option_name} must be at least 1, not {value}")
    torch.set_num_threads(1)
    genome_config = load_neat_config().genome_config
    genome = scale_learning_rate(build_seed_genomes(genome_config)[args.rule], args.learning_rate_factor)
    problems = make_problem_suite(
        args.families, args.problems, SEED_BASE_BY_PROBLEM_SET["meta_training"] + args.task_seed
    )
    load_average_before = os.getloadavg()
    timing = time_both_paths(genome, genome_config, problems, args.steps, args.repeats)
    load_average_after = os.getloadavg()
    seconds_by_path = timing["seconds_by_path"]
    batched_score, per_problem_score = timing["scores"]["batched"], timing["scores"]["per_problem"]
    median_seconds = {path: statistics.median(seconds) for path, seconds in seconds_by_path.items()}
    lowest_seconds = {path: min(seconds) for path, seconds in seconds_by_path.items()}
    result = {
        "rule": args.rule,
        "learning_rate_factor": args.learning_rate_factor,
        "families": list(args.families),
        "problems_per_family": args.problems,
        "steps": args.steps,
        "repeats": args.repeats,
        "intra_op_threads": torch.get_num_threads(),
        "load_average_before": load_average_before,
        "load_average_after": load_average_after,
        "median_seconds_per_rule": median_seconds,
        "lowest_seconds_per_rule": lowest_seconds,
        "median_ratio": median_seconds["per_problem"] / median_seconds["batched"],
        "lowest_ratio": lowest_seconds["per_problem"] / lowest_seconds["batched"],
        "diverged_problem_positions_by_path": {
            path: diverged_problem_positions(score) for path, score in timing["scores"].items()
        },
        "largest_difference_of_a_log_ratio": largest_difference_of_the_log_ratios(batched_score, per_problem_score),
        "validity_agrees": batched_score.valid == per_problem_score.valid,
    }
    print(
        f"{args.rule} (learning rate x {args.learning_rate_factor:g}) on {len(problems)} problems"
        f" ({args.problems} per family of {', '.join(args.families)}), {args.steps} steps, {args.repeats} repeats,"
        f" {result['intra_op_threads']} intra-op thread(s)"
    )
    print("load average (1, 5, 15 min) before: {:.2f} {:.2f} {:.2f}".format(*load_average_before))
    for path in SCORING_PATHS:
        print(
            f"{path:12s} median {median_seconds[path]:.4f} s per rule, lowest {lowest_seconds[path]:.4f} s"
            f" (all: {', '.join(f'{seconds:.4f}' for seconds in seconds_by_path[path])})"
        )
    print(
        f"ratio per_problem / batched: {result['median_ratio']:.2f} (medians), {result['lowest_ratio']:.2f}"
        " (lowest times)"
    )
    for path in SCORING_PATHS:
        diverged_positions = result["diverged_problem_positions_by_path"][path]
        if diverged_positions is None:
            print(f"{path:12s} could not run the rule: score_rule returned INVALID_SCORE (its warning names the error)")
        else:
            printed_positions = ", ".join(str(position) for position in diverged_positions)
            print(
                f"{path:12s} diverged on {len(diverged_positions)} of {len(problems)} problems"
                + (f", at positions {printed_positions}" if diverged_positions else "")
            )
    print(
        "largest difference of a per-problem log ratio between the paths:"
        f" {result['largest_difference_of_a_log_ratio']:g}; validity agrees: {result['validity_agrees']}"
    )
    print("load average (1, 5, 15 min) after: {:.2f} {:.2f} {:.2f}".format(*load_average_after))
    return result


if __name__ == "__main__":
    main()
