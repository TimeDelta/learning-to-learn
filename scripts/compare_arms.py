"""Compare the three arms of the more-graphs study of the graph VAE over paired runs.

    python scripts/compare_arms.py <run directory>
    python scripts/compare_arms.py <run directory> --tables
    python scripts/compare_arms.py <run directory> --check <committed record>
    python scripts/compare_arms.py <run directory> --output comparison.json

The directory holds one subdirectory per run, named ``<arm>_seed<training seed>`` (for example
``more_graphs_seed0``), with the ``summary.json`` that scripts/evaluate_latent_guidance.py wrote into it. Other
entries of the directory are not read. The arms are:

* ``baseline``: the scored training rules alone;
* ``copies``: the scored training rules and ``--unscored-copies-per-training-rule`` copies of the graph of each;
* ``more_graphs``: the scored training rules and ``--unscored-training-rules`` mutants of the tuned seeds whose
  graphs no scored rule has.

A contrast compares two arms over the training seeds at which both have a summary; a difference is the value of
the first arm minus that of the second. The runs of one training seed share the decoder seed and the seed of the
training run, so they start from the same weights and draw their batches alike as far as the items allow.

Which runs are refused
----------------------

The script stops with exit status 2 and says why when

* a summary cannot be read, lacks an entry that the comparison reads or holds a value that is not a finite
  number where the comparison reads a number;
* a summary names another training seed than the name of its directory, or its options are not those of its
  arm (baseline: no unscored item; copies: copies and no unscored rule; more_graphs: unscored rules and no copy);
* the runs come from different commits, a run had uncommitted changes or does not know its commit;
* the runs differ in an argument other than ``output_dir``, ``training_seed`` and the two options of the arms,
  or two runs of one arm differ in these options;
* a run did not hold out its rules with ``--split-by-graph``;
* the runs differ in their held-out rules, their training rules or the order of either; the runs of one arm
  differ in their unscored training rules;
* a held-out graph is among the training graphs of a run, scored or unscored;
* a run did not train for a fixed number of epochs, or does not hold as many training items, optimizer steps
  and graphs in the fitness loss as its options give;
* two runs of one training seed differ in ``decoder_seed`` or ``seed_of_the_training_run``.

A training seed at which a run of an arm has no summary is reported and left out of every contrast with that
arm, and of no other contrast.

What is computed
----------------

Each contrast has, over its pairs, the numbers of pairs in which the first arm is lower, higher or tied, the
exact two-sided Wilcoxon signed-rank test with Pratt's treatment of zeros
(``update_rule_statistics.exact_signed_rank_test``), the Hodges–Lehmann estimate of the difference with its
interval and the confidence the interval achieves (``update_rule_statistics.hodges_lehmann_estimate``) and, as a
descriptive check, the exact two-sided sign test (``update_rule_statistics.exact_sign_test``). A test that
rejects at level 0.05 favours the arm that its measure calls better: the lower one for structure decisions
wrong, the higher one for counts of rules right.

* Fixed sequence at level 0.05 (H1 to H3), each test made only if every earlier one rejected in favour of
  more_graphs: H1 (primary) ``teacher_forced_decisions.test.structure_decisions_wrong``, more_graphs minus
  copies; H2 the same measure, more_graphs minus baseline; H3
  ``teacher_forced_decisions.test.rules_with_every_structure_decision_right``, more_graphs minus copies.
* Holm's adjustment at level 0.05 over four tests: structure decisions wrong on held-out rules, copies minus
  baseline; ``reconstruction.test.same_graph``, more_graphs minus copies;
  ``teacher_forced_decisions.train.rules_with_every_structure_decision_right``, more_graphs minus copies and
  copies minus baseline.
* Explanation checks. The recall account predicts a median of 0 held-out rules right under teacher forcing in
  baseline and in copies; a median of 1 or more in either contradicts it. Seed status in baseline: of the
  training rules whose graph no tuned seed has, the rules of a pair (exactly two training rules have the graph)
  against the unique rules (no other training rule has the graph); for each baseline run the share of each class
  right under teacher forcing, and the exact sign test of the differences (pair minus unique) over the runs. It
  decides nothing about the tests above.
* Descriptive: the median, smallest and largest value of each arm for the measures above, the held-out rules
  decoded as a graph the VAE trained on (``reconstruction.test.decoded_as_a_training_graph``), the held-out
  node-type accuracy and the seconds of training; per-rule outcomes; the token edit distance of each held-out
  rule to the nearest scored and the nearest unscored training graph (of more_graphs); and H1's per-rule
  outcomes (wrong decisions and rule-runs right under teacher forcing) split by whether an unscored training graph
  of more_graphs lies at distance 1 from the held-out rule.

Output
------

Without ``--tables`` the script prints a report with all of the above. ``--tables`` prints only the block of
tables that a record of the runs holds between the comment lines ``<!-- more-graphs comparison tables: begin.
... -->`` and ``<!-- more-graphs comparison tables: end -->``; the begin marker names the directory of the runs,
by its path from the top directory of the repository when it lies in the repository. ``--check RECORD`` compares
that block with the block of the file RECORD and exits with status 1, printing the differences, when they differ
or RECORD holds no block of the directory. ``--output`` writes the comparison as JSON.
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import re
import statistics
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

REPOSITORY_DIRECTORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_DIRECTORY))

from update_rule_statistics import (  # noqa: E402
    exact_sign_test,
    exact_signed_rank_test,
    hodges_lehmann_estimate,
    holm_adjusted_p_values,
)

BASELINE_ARM = "baseline"
COPIES_ARM = "copies"
MORE_GRAPHS_ARM = "more_graphs"
ARMS = (BASELINE_ARM, COPIES_ARM, MORE_GRAPHS_ARM)
SUMMARY_FILE_NAME = "summary.json"
RUN_DIRECTORY_NAME_PATTERN = re.compile(r"^(?P<arm>baseline|copies|more_graphs)_seed(?P<training_seed>0|[1-9][0-9]*)$")
LEVEL = 0.05
# The options that make the arms; within an arm the runs may differ only in the arguments that name the run.
ARM_OPTIONS = ("unscored_training_rules", "unscored_copies_per_training_rule")
ARGUMENTS_THAT_NAME_THE_RUN = ("output_dir", "training_seed")
COMPARISON_FORMAT = "comparison of scripts/compare_arms.py, version 1"
TABLES_BEGIN_MARKER_START = "<!-- more-graphs comparison tables: begin."
TABLES_END_MARKER = "<!-- more-graphs comparison tables: end -->"

HELD_OUT_DECISIONS_WRONG = "teacher_forced_decisions.test.structure_decisions_wrong"
HELD_OUT_DECISIONS_WRONG_BY_RULE = "teacher_forced_decisions.test.structure_decisions_wrong_by_rule"
HELD_OUT_RULES_RIGHT = "teacher_forced_decisions.test.rules_with_every_structure_decision_right"
HELD_OUT_RIGHT_BY_RULE = "teacher_forced_decisions.test.every_structure_decision_right_by_rule"
TRAINING_RIGHT_BY_RULE = "teacher_forced_decisions.train.every_structure_decision_right_by_rule"
TRAINING_RULES_RIGHT = "teacher_forced_decisions.train.rules_with_every_structure_decision_right"
HELD_OUT_SAME_GRAPH = "reconstruction.test.same_graph"
HELD_OUT_DECODED_AS_A_TRAINING_GRAPH = "reconstruction.test.decoded_as_a_training_graph"
HELD_OUT_NODE_TYPE_ACCURACY = "teacher_forced_decisions.test.node_type_accuracy"
TRAINING_SECONDS = "seconds.training_the_vae"


class RunsRefused(ValueError):
    """The runs cannot be compared as the plan says; the message says why."""


class Measure(NamedTuple):
    """A number of a run: its entry in the summary, its label, whether lower or higher is better (None for a
    measure that no test reads) and how it is printed ("count", "rate" or "seconds")."""

    path: str
    label: str
    better: Optional[str]
    kind: str


MEASURES = {
    HELD_OUT_DECISIONS_WRONG: Measure(
        HELD_OUT_DECISIONS_WRONG, "held-out structure decisions wrong under teacher forcing", "lower", "count"
    ),
    HELD_OUT_RULES_RIGHT: Measure(
        HELD_OUT_RULES_RIGHT, "held-out rules with every structure decision right", "higher", "count"
    ),
    TRAINING_RULES_RIGHT: Measure(
        TRAINING_RULES_RIGHT, "training rules with every structure decision right", "higher", "count"
    ),
    HELD_OUT_SAME_GRAPH: Measure(HELD_OUT_SAME_GRAPH, "held-out rules decoded with their graph", "higher", "count"),
    HELD_OUT_DECODED_AS_A_TRAINING_GRAPH: Measure(
        HELD_OUT_DECODED_AS_A_TRAINING_GRAPH, "held-out rules decoded as a training graph", None, "count"
    ),
    HELD_OUT_NODE_TYPE_ACCURACY: Measure(
        HELD_OUT_NODE_TYPE_ACCURACY, "held-out node-type accuracy under teacher forcing", None, "rate"
    ),
    TRAINING_SECONDS: Measure(TRAINING_SECONDS, "seconds training the VAE", None, "seconds"),
}


class Contrast(NamedTuple):
    name: str
    measure: str
    first_arm: str
    second_arm: str


FIXED_SEQUENCE = (
    Contrast("H1", HELD_OUT_DECISIONS_WRONG, MORE_GRAPHS_ARM, COPIES_ARM),
    Contrast("H2", HELD_OUT_DECISIONS_WRONG, MORE_GRAPHS_ARM, BASELINE_ARM),
    Contrast("H3", HELD_OUT_RULES_RIGHT, MORE_GRAPHS_ARM, COPIES_ARM),
)
HOLM_FAMILY = (
    Contrast("Holm 1", HELD_OUT_DECISIONS_WRONG, COPIES_ARM, BASELINE_ARM),
    Contrast("Holm 2", HELD_OUT_SAME_GRAPH, MORE_GRAPHS_ARM, COPIES_ARM),
    Contrast("Holm 3", TRAINING_RULES_RIGHT, MORE_GRAPHS_ARM, COPIES_ARM),
    Contrast("Holm 4", TRAINING_RULES_RIGHT, COPIES_ARM, BASELINE_ARM),
)
DESCRIPTIVE_MEASURES = (
    HELD_OUT_DECISIONS_WRONG,
    HELD_OUT_RULES_RIGHT,
    TRAINING_RULES_RIGHT,
    HELD_OUT_SAME_GRAPH,
    HELD_OUT_DECODED_AS_A_TRAINING_GRAPH,
    HELD_OUT_NODE_TYPE_ACCURACY,
    TRAINING_SECONDS,
)
# (section, split, outcome by rule) of the per-rule outcomes
PER_RULE_OUTCOMES = (
    ("teacher_forced_decisions", "test", "every_structure_decision_right_by_rule"),
    ("reconstruction", "test", "same_graph_by_rule"),
    ("teacher_forced_decisions", "train", "every_structure_decision_right_by_rule"),
)
# The entries that the checks read, besides those of MEASURES.
CHECKED_ENTRIES = (
    "arguments.training_seed",
    "arguments.random_seed",
    "arguments.split_by_graph",
    "arguments.epochs",
    "arguments.batch_size",
    "run_start.git_commit",
    "run_start.git_diff_sha256",
    "seeds.random_seed",
    "seeds.training_seed",
    "seeds.decoder_seed",
    "seeds.seed_of_the_training_run",
    "rules.split",
    "rules.train",
    "rules.test",
    "rules.test_rule_keys",
    "rules.test_rule_graph_sha256",
    "rules.train_rule_keys",
    "rules.train_rule_graph_sha256",
    "rules.tuned_seed_graph_sha256",
    "rules.unscored_training_rule_keys",
    "rules.unscored_training_rule_graph_sha256",
    "rules.test_rule_distance_to_the_nearest_scored_training_graph",
    "rules.test_rule_distance_to_the_nearest_unscored_training_graph",
    "optimizer_steps",
    "training_items.scored",
    "training_items.unscored",
    "training_items.graphs_in_the_fitness_loss_of_the_last_epoch",
    HELD_OUT_DECISIONS_WRONG_BY_RULE,
) + tuple(
    f"{section}.{split}.{entry_name}"
    for section, split, outcome_name in PER_RULE_OUTCOMES
    for entry_name in ("rule_keys", outcome_name)
)
# The lists that every run holds alike.
SHARED_LISTS = (
    "rules.test_rule_keys",
    "rules.test_rule_graph_sha256",
    "rules.train_rule_keys",
    "rules.train_rule_graph_sha256",
    "rules.tuned_seed_graph_sha256",
    "rules.test_rule_distance_to_the_nearest_scored_training_graph",
) + tuple(f"{section}.{split}.rule_keys" for section, split, _ in PER_RULE_OUTCOMES)
# The lists that the runs of one arm hold alike.
LISTS_SHARED_WITHIN_AN_ARM = (
    "rules.unscored_training_rule_keys",
    "rules.unscored_training_rule_graph_sha256",
    "rules.test_rule_distance_to_the_nearest_unscored_training_graph",
)

Runs = Dict[Tuple[str, int], Dict]


# --------------------------------------------------------------------------------------------------
# Reading and checking the runs
# --------------------------------------------------------------------------------------------------
def run_name(arm: str, training_seed: int) -> str:
    return f"{arm}_seed{training_seed}"


def value_at(summary: Dict, dotted_path: str):
    """The entry of ``summary`` at ``dotted_path`` (keys joined by dots); RunsRefused when one is missing."""
    node = summary
    for key in dotted_path.split("."):
        if not isinstance(node, dict) or key not in node:
            raise RunsRefused(f"no entry {dotted_path}")
        node = node[key]
    return node


def is_finite_number(value) -> bool:
    """True for an int or a float that is neither NaN nor infinite; False for a bool, None and anything else."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def read_summary(summary_path: Path) -> Dict:
    try:
        summary = json.loads(summary_path.read_text())
    except (OSError, ValueError) as error:
        raise RunsRefused(f"{summary_path} cannot be read as JSON: {error}") from error
    if not isinstance(summary, dict):
        raise RunsRefused(f"{summary_path} does not hold a JSON object")
    return summary


def read_runs(run_directory: Path) -> Tuple[Runs, List[Tuple[str, int]]]:
    """The summary of every run directory in ``run_directory``, keyed by (arm, training seed), and the (arm,
    training seed) of every run directory without a summary."""
    if not run_directory.is_dir():
        raise RunsRefused(f"{run_directory} is not a directory")
    summaries: Runs = {}
    runs_without_a_summary: List[Tuple[str, int]] = []
    for path in sorted(run_directory.iterdir()):
        name_match = RUN_DIRECTORY_NAME_PATTERN.match(path.name)
        if name_match is None or not path.is_dir():
            continue
        run = (name_match["arm"], int(name_match["training_seed"]))
        summary_path = path / SUMMARY_FILE_NAME
        if summary_path.is_file():
            summaries[run] = read_summary(summary_path)
        else:
            runs_without_a_summary.append(run)
    return summaries, runs_without_a_summary


def check_each_summary_has_its_entries(summaries: Runs) -> None:
    """Every summary holds every entry that the comparison reads, and every measure is a finite number (the
    node-type accuracy may be None); otherwise RunsRefused names the run and the entry."""
    for run, summary in sorted(summaries.items()):
        try:
            if not isinstance(summary.get("arguments"), dict):
                raise RunsRefused("arguments is not a JSON object")
            for dotted_path in CHECKED_ENTRIES:
                value_at(summary, dotted_path)
            for name in ARM_OPTIONS:
                if not isinstance(summary["arguments"].get(name), int):
                    raise RunsRefused(f"arguments.{name} is not a whole number")
            for measure in MEASURES.values():
                value = value_at(summary, measure.path)
                if value is None and measure.path == HELD_OUT_NODE_TYPE_ACCURACY:
                    continue
                if not is_finite_number(value):
                    raise RunsRefused(f"{measure.path} is {value!r}, not a finite number")
            if not isinstance(summary["arguments"].get("epochs"), int):
                raise RunsRefused("arguments.epochs is not a whole number: the comparison reads runs of fixed length")
            for section, split, outcome_name in PER_RULE_OUTCOMES:
                rule_keys = value_at(summary, f"{section}.{split}.rule_keys")
                outcomes = value_at(summary, f"{section}.{split}.{outcome_name}")
                if not (isinstance(rule_keys, list) and isinstance(outcomes, list) and len(outcomes) == len(rule_keys)):
                    raise RunsRefused(f"{section}.{split}.{outcome_name} does not hold one outcome per rule")
            wrong_by_rule = value_at(summary, HELD_OUT_DECISIONS_WRONG_BY_RULE)
            held_out_rule_keys = value_at(summary, "rules.test_rule_keys")
            if not (isinstance(wrong_by_rule, list) and len(wrong_by_rule) == len(held_out_rule_keys)):
                raise RunsRefused(f"{HELD_OUT_DECISIONS_WRONG_BY_RULE} does not hold one count per rule")
            if not all(is_finite_number(count) for count in wrong_by_rule):
                raise RunsRefused(f"{HELD_OUT_DECISIONS_WRONG_BY_RULE} holds a value that is not a finite number")
        except RunsRefused as refusal:
            raise RunsRefused(f"{run_name(*run)}/{SUMMARY_FILE_NAME}: {refusal}") from refusal


def arm_of_the_options(arguments: Dict) -> Optional[str]:
    """The arm whose options ``arguments`` holds; None for options of no arm."""
    unscored_rules = arguments["unscored_training_rules"]
    copies = arguments["unscored_copies_per_training_rule"]
    if unscored_rules == 0 and copies == 0:
        return BASELINE_ARM
    if unscored_rules == 0 and copies > 0:
        return COPIES_ARM
    if unscored_rules > 0 and copies == 0:
        return MORE_GRAPHS_ARM
    return None


def check_each_summary_against_its_directory(summaries: Runs) -> None:
    for (arm, training_seed), summary in sorted(summaries.items()):
        name = run_name(arm, training_seed)
        for dotted_path in ("seeds.training_seed", "arguments.training_seed"):
            found = value_at(summary, dotted_path)
            if found != training_seed:
                raise RunsRefused(
                    f"{name}/{SUMMARY_FILE_NAME}: {dotted_path} is {found!r}, but the directory name says"
                    f" {training_seed!r}"
                )
        if value_at(summary, "seeds.random_seed") != value_at(summary, "arguments.random_seed"):
            raise RunsRefused(f"{name}/{SUMMARY_FILE_NAME}: seeds.random_seed differs from arguments.random_seed")
        options_arm = arm_of_the_options(summary["arguments"])
        if options_arm != arm:
            options = ", ".join(f"{option} {summary['arguments'][option]}" for option in ARM_OPTIONS)
            raise RunsRefused(f"{name}/{SUMMARY_FILE_NAME}: the options ({options}) are not those of the arm {arm}")
        if value_at(summary, "arguments.split_by_graph") is not True or value_at(summary, "rules.split") != "by_graph":
            raise RunsRefused(f"{name}/{SUMMARY_FILE_NAME}: the run did not hold out its rules with --split-by-graph")


def refuse_unless_one_value(summaries: Runs, value_of, what: str) -> None:
    names_by_value: Dict[str, List[str]] = {}
    for run, summary in sorted(summaries.items()):
        names_by_value.setdefault(json.dumps(value_of(summary), sort_keys=True), []).append(run_name(*run))
    if len(names_by_value) > 1:
        listed = "; ".join(
            f"{value if len(value) <= 80 else value[:77] + '...'}: {', '.join(names)}"
            for value, names in names_by_value.items()
        )
        raise RunsRefused(f"the runs differ in {what} ({listed})")


def check_code_rules_and_items(summaries: Runs) -> None:
    """One commit without uncommitted changes, one set of arguments up to those of the arms, one held-out and
    training rule set, one unscored rule set per arm, no held-out graph among the training graphs and as many
    training items and optimizer steps as the options give."""
    for run, summary in sorted(summaries.items()):
        if value_at(summary, "run_start.git_commit") is None:
            raise RunsRefused(f"{run_name(*run)}: the commit of the run is unknown (run_start.git_commit is null)")
        if value_at(summary, "run_start.git_diff_sha256") is not None:
            raise RunsRefused(
                f"{run_name(*run)}: the run had uncommitted changes (run_start.git_diff_sha256 is"
                f" {value_at(summary, 'run_start.git_diff_sha256')})"
            )
    refuse_unless_one_value(summaries, lambda summary: value_at(summary, "run_start.git_commit"), "their commit")
    argument_names = sorted(set().union(*(summary["arguments"] for summary in summaries.values())))
    for argument_name in argument_names:
        if argument_name in ARGUMENTS_THAT_NAME_THE_RUN:
            continue
        if argument_name in ARM_OPTIONS:
            for arm in ARMS:
                runs_of_the_arm = {run: summary for run, summary in summaries.items() if run[0] == arm}
                refuse_unless_one_value(
                    runs_of_the_arm,
                    lambda summary: summary["arguments"].get(argument_name),
                    f"the argument {argument_name} within the arm {arm}",
                )
            continue
        refuse_unless_one_value(
            summaries, lambda summary: summary["arguments"].get(argument_name), f"the argument {argument_name}"
        )
    for dotted_path in SHARED_LISTS:
        refuse_unless_one_value(summaries, lambda summary: value_at(summary, dotted_path), dotted_path)
    for arm in ARMS:
        runs_of_the_arm = {run: summary for run, summary in summaries.items() if run[0] == arm}
        for dotted_path in LISTS_SHARED_WITHIN_AN_ARM:
            refuse_unless_one_value(
                runs_of_the_arm, lambda summary: value_at(summary, dotted_path), f"{dotted_path} within the arm {arm}"
            )
    for run, summary in sorted(summaries.items()):
        name = run_name(*run)
        if value_at(summary, "teacher_forced_decisions.test.rule_keys") != value_at(summary, "rules.test_rule_keys"):
            raise RunsRefused(f"{name}: teacher forcing did not measure the held-out rules in the order of rules")
        if value_at(summary, "teacher_forced_decisions.train.rule_keys") != value_at(summary, "rules.train_rule_keys"):
            raise RunsRefused(f"{name}: teacher forcing did not measure the training rules in the order of rules")
        held_out_graphs = set(value_at(summary, "rules.test_rule_graph_sha256"))
        for kind, dotted_path in (
            ("scored", "rules.train_rule_graph_sha256"),
            ("unscored", "rules.unscored_training_rule_graph_sha256"),
        ):
            shared = held_out_graphs & set(value_at(summary, dotted_path))
            if shared:
                raise RunsRefused(
                    f"{name}: {len(shared)} of the {len(held_out_graphs)} held-out graphs are also {kind} training"
                    " graphs of the run"
                )
        arguments = summary["arguments"]
        scored = value_at(summary, "rules.train")
        unscored = arguments["unscored_copies_per_training_rule"] * scored + arguments["unscored_training_rules"]
        if len(value_at(summary, "rules.unscored_training_rule_keys")) != arguments["unscored_training_rules"]:
            raise RunsRefused(f"{name}: the run lists another number of unscored training rules than it asked for")
        expected_items = {
            "training_items.scored": scored,
            "training_items.unscored": unscored,
            "training_items.graphs_in_the_fitness_loss_of_the_last_epoch": scored,
            "optimizer_steps": arguments["epochs"] * math.ceil((scored + unscored) / arguments["batch_size"]),
        }
        for dotted_path, expected in expected_items.items():
            if value_at(summary, dotted_path) != expected:
                raise RunsRefused(
                    f"{name}: {dotted_path} is {value_at(summary, dotted_path)!r}, but the options of the run give"
                    f" {expected}"
                )


def check_training_seeds(summaries: Runs) -> None:
    """The runs of one training seed start from the same decoder seed and the same seed of the training run."""
    for training_seed in sorted({seed for _, seed in summaries}):
        runs_of_the_seed = {run: summary for run, summary in summaries.items() if run[1] == training_seed}
        for seed_name in ("decoder_seed", "seed_of_the_training_run"):
            refuse_unless_one_value(
                runs_of_the_seed,
                lambda summary: value_at(summary, f"seeds.{seed_name}"),
                f"seeds.{seed_name} at training seed {training_seed}",
            )


# --------------------------------------------------------------------------------------------------
# The comparison
# --------------------------------------------------------------------------------------------------
def paired_seeds_of(
    summaries: Runs, runs_without_a_summary: Sequence[Tuple[str, int]], first_arm: str, second_arm: str
) -> Tuple[List[int], List[Dict]]:
    """The training seeds with a summary of both arms, and a record of every other training seed of the runs."""
    training_seeds = sorted({seed for _, seed in summaries} | {seed for _, seed in runs_without_a_summary})
    paired_seeds, left_out = [], []
    for training_seed in training_seeds:
        reasons = []
        for arm in (first_arm, second_arm):
            if (arm, training_seed) in summaries:
                continue
            if (arm, training_seed) in runs_without_a_summary:
                reasons.append(f"{run_name(arm, training_seed)} has no {SUMMARY_FILE_NAME}")
            else:
                reasons.append(f"there is no run directory {run_name(arm, training_seed)}")
        if reasons:
            left_out.append({"training_seed": training_seed, "reason": "; ".join(reasons)})
        else:
            paired_seeds.append(training_seed)
    return paired_seeds, left_out


def favoured_arm(contrast: Contrast, one_sided_p_value_negative: float, one_sided_p_value_positive: float):
    """The arm that the differences favour by the measure's better direction; None when neither side leads."""
    if one_sided_p_value_negative == one_sided_p_value_positive:
        return None
    differences_lean_negative = one_sided_p_value_negative < one_sided_p_value_positive
    first_arm_is_lower = differences_lean_negative
    lower_is_better = MEASURES[contrast.measure].better == "lower"
    return contrast.first_arm if first_arm_is_lower == lower_is_better else contrast.second_arm


def contrast_test(contrast: Contrast, summaries: Runs, runs_without_a_summary: Sequence[Tuple[str, int]]) -> Dict:
    """Signed-rank test, Hodges–Lehmann estimate and sign test of the differences first arm minus second arm."""
    paired_seeds, left_out = paired_seeds_of(summaries, runs_without_a_summary, contrast.first_arm, contrast.second_arm)
    if not paired_seeds:
        raise RunsRefused(f"no training seed has runs of both {contrast.first_arm} and {contrast.second_arm}")
    first_values = [value_at(summaries[(contrast.first_arm, seed)], contrast.measure) for seed in paired_seeds]
    second_values = [value_at(summaries[(contrast.second_arm, seed)], contrast.measure) for seed in paired_seeds]
    differences = [float(first) - float(second) for first, second in zip(first_values, second_values)]
    signed_rank = exact_signed_rank_test(differences)
    estimate = hodges_lehmann_estimate(differences)
    sign = exact_sign_test(differences)
    has_interval = estimate.interval_lower is not None
    return {
        "name": contrast.name,
        "measure": contrast.measure,
        "label": MEASURES[contrast.measure].label,
        "better": MEASURES[contrast.measure].better,
        "first_arm": contrast.first_arm,
        "second_arm": contrast.second_arm,
        "training_seeds": paired_seeds,
        "left_out_training_seeds": left_out,
        "first_arm_values": first_values,
        "second_arm_values": second_values,
        "differences": differences,
        "lower": signed_rank.negative_count,
        "higher": signed_rank.positive_count,
        "tied": signed_rank.zero_count,
        "two_sided_p_value": signed_rank.two_sided_p_value,
        "one_sided_p_value_negative": signed_rank.one_sided_p_value_negative,
        "one_sided_p_value_positive": signed_rank.one_sided_p_value_positive,
        "favoured_arm": favoured_arm(
            contrast, signed_rank.one_sided_p_value_negative, signed_rank.one_sided_p_value_positive
        ),
        "hodges_lehmann_estimate": estimate.estimate,
        "interval": [estimate.interval_lower, estimate.interval_upper] if has_interval else None,
        "achieved_confidence": estimate.achieved_confidence,
        "requested_confidence": estimate.requested_confidence,
        "sign_test_two_sided_p_value": sign.two_sided_p_value,
    }


def decision_of(test: Dict, p_value: float) -> str:
    if p_value <= LEVEL and test["favoured_arm"] is not None:
        return f"rejects in favour of {test['favoured_arm']}"
    return "does not reject"


def fixed_sequence(summaries: Runs, runs_without_a_summary: Sequence[Tuple[str, int]]) -> List[Dict]:
    """H1 to H3; a test is made only if every earlier one rejected in favour of more_graphs. The statistics of a
    test that is not made are given all the same, with the decision "not made"."""
    tests = []
    every_earlier_test_favours_more_graphs = True
    for contrast in FIXED_SEQUENCE:
        test = contrast_test(contrast, summaries, runs_without_a_summary)
        test["made"] = every_earlier_test_favours_more_graphs
        test["decision"] = decision_of(test, test["two_sided_p_value"]) if test["made"] else "not made"
        every_earlier_test_favours_more_graphs = test["decision"] == f"rejects in favour of {MORE_GRAPHS_ARM}"
        tests.append(test)
    return tests


def holm_family(summaries: Runs, runs_without_a_summary: Sequence[Tuple[str, int]]) -> List[Dict]:
    tests = [contrast_test(contrast, summaries, runs_without_a_summary) for contrast in HOLM_FAMILY]
    adjusted = holm_adjusted_p_values([test["two_sided_p_value"] for test in tests])
    for test, adjusted_p_value in zip(tests, adjusted):
        test["holm_adjusted_p_value"] = adjusted_p_value
        test["decision"] = decision_of(test, adjusted_p_value)
    return tests


def runs_of(summaries: Runs, arm: str) -> List[Tuple[int, Dict]]:
    return [(seed, summary) for (run_arm, seed), summary in sorted(summaries.items()) if run_arm == arm]


def describe(values: Sequence[Optional[float]]) -> Dict:
    """The number of the values that are not None, with their median, smallest and largest."""
    defined = [value for value in values if value is not None]
    if not defined:
        return {"median": None, "smallest": None, "largest": None, "runs": 0}
    return {
        "median": statistics.median(defined),
        "smallest": min(defined),
        "largest": max(defined),
        "runs": len(defined),
    }


def recall_account_check(summaries: Runs) -> Dict:
    """The medians of held-out rules right under teacher forcing in baseline and copies; a median of 1 or more in
    either contradicts the recall account."""
    medians = {}
    for arm in (BASELINE_ARM, COPIES_ARM):
        values = [value_at(summary, HELD_OUT_RULES_RIGHT) for _, summary in runs_of(summaries, arm)]
        medians[arm] = statistics.median(values) if values else None
    defined = [median for median in medians.values() if median is not None]
    return {
        "medians_of_held_out_rules_right": medians,
        "contradicts_the_recall_account": any(median >= 1 for median in defined) if defined else None,
    }


def training_rule_classes(summary: Dict) -> Dict[str, List[int]]:
    """Indices of the training rules whose graph no tuned seed has: ``pair`` when exactly two training rules have
    the graph, ``unique`` when no other training rule has it and ``three_or_more`` otherwise."""
    training_graphs = value_at(summary, "rules.train_rule_graph_sha256")
    seed_graphs = set(value_at(summary, "rules.tuned_seed_graph_sha256"))
    graph_counts = Counter(training_graphs)
    classes: Dict[str, List[int]] = {"pair": [], "unique": [], "three_or_more": []}
    for index, graph in enumerate(training_graphs):
        if graph not in seed_graphs:
            classes[{1: "unique", 2: "pair"}.get(graph_counts[graph], "three_or_more")].append(index)
    return classes


def seed_status_check(summaries: Runs) -> Dict:
    """In baseline, the share of the pair rules and of the unique rules (training_rule_classes) right under
    teacher forcing in each run, and the exact sign test of the differences pair minus unique over the runs."""
    baseline_runs = runs_of(summaries, BASELINE_ARM)
    if not baseline_runs:
        return {"runs": 0, "sign_test": None}
    classes = training_rule_classes(baseline_runs[0][1])
    training_graphs = value_at(baseline_runs[0][1], "rules.train_rule_graph_sha256")
    shares: Dict[str, List[Optional[float]]] = {"pair": [], "unique": []}
    for _, summary in baseline_runs:
        right_by_rule = value_at(summary, TRAINING_RIGHT_BY_RULE)
        for class_name in shares:
            indices = classes[class_name]
            right = sum(bool(right_by_rule[index]) for index in indices)
            shares[class_name].append(right / len(indices) if indices else None)
    differences: List[float] = []
    sign_record = None
    if classes["pair"] and classes["unique"]:
        differences = [pair - unique for pair, unique in zip(shares["pair"], shares["unique"])]
        sign = exact_sign_test(differences)
        sign_record = {
            "higher": sign.positive_count,
            "lower": sign.negative_count,
            "tied": sign.zero_count,
            "two_sided_p_value": sign.two_sided_p_value,
        }
    return {
        "runs": len(baseline_runs),
        "training_seeds": [seed for seed, _ in baseline_runs],
        "pair_rules": len(classes["pair"]),
        "pair_graphs": len({training_graphs[index] for index in classes["pair"]}),
        "unique_rules": len(classes["unique"]),
        "rules_of_graphs_of_three_or_more_rules": len(classes["three_or_more"]),
        "share_right_by_run": shares,
        "differences": differences,
        "sign_test": sign_record,
    }


def descriptive_rows(summaries: Runs) -> List[Dict]:
    rows = []
    for path in DESCRIPTIVE_MEASURES:
        measure = MEASURES[path]
        rows.append(
            {
                "measure": path,
                "label": measure.label,
                "kind": measure.kind,
                **{arm: describe([value_at(summary, path) for _, summary in runs_of(summaries, arm)]) for arm in ARMS},
            }
        )
    return rows


def per_rule_outcomes(summaries: Runs) -> Dict:
    """For each outcome of PER_RULE_OUTCOMES, the number of runs of each arm in which each rule is right, and how
    many rules each arm gets right in one run or more and in every run."""
    outcomes = {}
    any_summary = next(iter(summaries.values()))
    run_counts = {arm: len(runs_of(summaries, arm)) for arm in ARMS}
    for section, split, outcome_name in PER_RULE_OUTCOMES:
        rule_keys = value_at(any_summary, f"{section}.{split}.rule_keys")
        path = f"{section}.{split}.{outcome_name}"
        runs_right_by_rule = {}
        for arm in ARMS:
            outcomes_of_the_runs = [value_at(summary, path) for _, summary in runs_of(summaries, arm)]
            runs_right_by_rule[arm] = [
                sum(bool(outcomes_of_a_run[index]) for outcomes_of_a_run in outcomes_of_the_runs)
                for index in range(len(rule_keys))
            ]
        outcomes[path] = {
            "rules": len(rule_keys),
            "runs": run_counts,
            "rules_right_in_one_run_or_more": {
                arm: sum(count > 0 for count in runs_right_by_rule[arm]) for arm in ARMS
            },
            "rules_right_in_every_run": {
                arm: sum(run_counts[arm] > 0 and count == run_counts[arm] for count in runs_right_by_rule[arm])
                for arm in ARMS
            },
            "rule_keys": rule_keys,
            "runs_right_by_rule": runs_right_by_rule,
        }
    return outcomes


def held_out_distances(summaries: Runs, primary: Dict) -> Dict:
    """The token edit distance of each held-out rule to the nearest scored training graph and to the nearest
    unscored training graph of more_graphs, and H1's per-rule outcomes split by whether an unscored training graph
    of more_graphs lies at distance 1: by rule, the wrong decisions of the first arm of H1 minus those of the
    second summed over H1's training seeds, and the rule-runs right under teacher forcing of each of the two arms.
    """
    any_summary = next(iter(summaries.values()))
    rule_keys = value_at(any_summary, "rules.test_rule_keys")
    scored_distances = value_at(any_summary, "rules.test_rule_distance_to_the_nearest_scored_training_graph")
    more_graphs_runs = runs_of(summaries, MORE_GRAPHS_ARM)
    unscored_distances = (
        value_at(more_graphs_runs[0][1], "rules.test_rule_distance_to_the_nearest_unscored_training_graph")
        if more_graphs_runs
        else [None] * len(rule_keys)
    )
    first_arm, second_arm = primary["first_arm"], primary["second_arm"]

    def outcome_lists(arm: str, path: str) -> List[List]:
        return [value_at(summaries[(arm, seed)], path) for seed in primary["training_seeds"]]

    first_wrong = outcome_lists(first_arm, HELD_OUT_DECISIONS_WRONG_BY_RULE)
    second_wrong = outcome_lists(second_arm, HELD_OUT_DECISIONS_WRONG_BY_RULE)
    right = {arm: outcome_lists(arm, HELD_OUT_RIGHT_BY_RULE) for arm in (first_arm, second_arm)}
    difference_by_rule = [
        sum(first_run[index] - second_run[index] for first_run, second_run in zip(first_wrong, second_wrong))
        for index in range(len(rule_keys))
    ]
    groups = {}
    for group_name, in_group in (
        ("an unscored training graph at distance 1", lambda distance: distance == 1),
        ("no unscored training graph at distance 1", lambda distance: distance != 1),
    ):
        indices = [index for index, distance in enumerate(unscored_distances) if in_group(distance)]
        groups[group_name] = {
            "rules": len(indices),
            "rule_keys": [rule_keys[index] for index in indices],
            "summed_difference": sum(difference_by_rule[index] for index in indices),
            "rules_with_fewer_wrong_decisions": sum(difference_by_rule[index] < 0 for index in indices),
            "rules_with_more_wrong_decisions": sum(difference_by_rule[index] > 0 for index in indices),
            "rules_with_as_many": sum(difference_by_rule[index] == 0 for index in indices),
            "rule_runs_right": {
                arm: sum(bool(run[index]) for run in right[arm] for index in indices) for arm in (first_arm, second_arm)
            },
        }
    return {
        "rule_keys": rule_keys,
        "distance_to_the_nearest_scored_training_graph": scored_distances,
        "distance_to_the_nearest_unscored_training_graph": unscored_distances,
        "primary_difference_by_rule": difference_by_rule,
        "primary_by_distance": groups,
    }


def compare_runs(run_directory) -> Dict:
    """Read, check and compare the runs in ``run_directory``; RunsRefused when they cannot be compared."""
    run_directory = Path(run_directory)
    summaries, runs_without_a_summary = read_runs(run_directory)
    if not summaries:
        raise RunsRefused(f"{run_directory} holds no run directory <arm>_seed<k> with a {SUMMARY_FILE_NAME}")
    check_each_summary_has_its_entries(summaries)
    check_each_summary_against_its_directory(summaries)
    check_code_rules_and_items(summaries)
    check_training_seeds(summaries)
    sequence = fixed_sequence(summaries, runs_without_a_summary)
    any_summary = next(iter(summaries.values()))
    return {
        "format": COMPARISON_FORMAT,
        "git_commit": value_at(any_summary, "run_start.git_commit"),
        "random_seed": value_at(any_summary, "seeds.random_seed"),
        "runs": {arm: [seed for seed, _ in runs_of(summaries, arm)] for arm in ARMS},
        "runs_without_a_summary": [run_name(*run) for run in sorted(runs_without_a_summary)],
        "held_out_rules": len(value_at(any_summary, "rules.test_rule_keys")),
        "training_rules": len(value_at(any_summary, "rules.train_rule_keys")),
        "fixed_sequence": sequence,
        "holm_family": holm_family(summaries, runs_without_a_summary),
        "recall_account": recall_account_check(summaries),
        "seed_status_in_baseline": seed_status_check(summaries),
        "descriptive": descriptive_rows(summaries),
        "per_rule": per_rule_outcomes(summaries),
        "held_out_distances": held_out_distances(summaries, sequence[0]),
    }


# --------------------------------------------------------------------------------------------------
# Text
# --------------------------------------------------------------------------------------------------
def count_text(value) -> str:
    """A count, or a median or estimate of counts, exactly: 21, 143.5, 11.25."""
    if float(value).is_integer():
        return str(int(value))
    return f"{float(value):f}".rstrip("0")


def number_text(value, kind: str) -> str:
    """Counts exactly, rates to three decimals, seconds as whole numbers; "–" for None."""
    if value is None:
        return "–"
    if kind == "count":
        return count_text(value)
    if kind == "seconds":
        return f"{value:.0f}"
    return f"{value:.3f}"


def difference_text(value) -> str:
    """A difference of counts with its sign; "0" for zero."""
    if value == 0:
        return "0"
    return ("+" if value > 0 else "-") + count_text(abs(value))


def exact_decimal_text(value: Optional[float]) -> str:
    """A p-value or a confidence level as the shortest decimal that reads back as the same number, written without
    an exponent (0.0078125, 1); "–" for None. With up to 15 pairs these numbers are multiples of a power of one
    half (times a whole number for Holm's adjustment) and their shortest decimals are exact."""
    if value is None:
        return "–"
    text = format(Decimal(repr(float(value))), "f")
    return text[: -len(".0")] if text.endswith(".0") else text


def seeds_text(training_seeds: Sequence[int]) -> str:
    """``0 to 7`` for consecutive seeds, otherwise the seeds joined by commas and ``and``."""
    training_seeds = list(training_seeds)
    if len(training_seeds) > 2 and training_seeds == list(range(training_seeds[0], training_seeds[-1] + 1)):
        return f"{training_seeds[0]} to {training_seeds[-1]}"
    words = [str(seed) for seed in training_seeds]
    if not words:
        return "none"
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def markdown_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> List[str]:
    def cell(text) -> str:
        return str(text).replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(cell(title) for title in header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines.extend("| " + " | ".join(cell(text) for text in row) + " |" for row in rows)
    return lines


def estimate_text(test: Dict) -> str:
    estimate = difference_text(test["hodges_lehmann_estimate"])
    if test["interval"] is None:
        return estimate
    lower, upper = (difference_text(bound) for bound in test["interval"])
    return f"{estimate} [{lower}, {upper}] ({exact_decimal_text(test['achieved_confidence'])})"


def rows_of_the_tests(tests: Sequence[Dict], with_holm: bool) -> List[List[str]]:
    rows = []
    for test in tests:
        row = [
            test["name"],
            f"{test['first_arm']} minus {test['second_arm']}",
            f"{test['label']} ({test['better']} is better)",
            f"{seeds_text(test['training_seeds'])} ({len(test['training_seeds'])})",
            f"{test['lower']} / {test['higher']} / {test['tied']}",
            exact_decimal_text(test["two_sided_p_value"]),
        ]
        if with_holm:
            row.append(exact_decimal_text(test["holm_adjusted_p_value"]))
        row += [test["decision"], estimate_text(test), exact_decimal_text(test["sign_test_two_sided_p_value"])]
        rows.append(row)
    return rows


def tests_lines(comparison: Dict) -> List[str]:
    header = ["test", "contrast", "measure", "training seeds (pairs)", "lower / higher / tied", "p"]
    tail = ["decision", "Hodges–Lehmann estimate [interval] (confidence)", "sign test p"]
    lines = [
        "Fixed sequence at level 0.05: each test is made only if every earlier one rejected in favour of"
        " more_graphs. A difference is the first arm minus the second; lower, higher and tied count the pairs in"
        " which the first arm is below, above or equal to the second. p is the p-value of the exact two-sided"
        " Wilcoxon signed-rank test with Pratt's treatment of zeros; the sign test is a descriptive check.",
        "",
    ]
    lines += markdown_table(header + tail, rows_of_the_tests(comparison["fixed_sequence"], with_holm=False))
    lines += ["", "Holm's adjustment at level 0.05 over four tests:", ""]
    lines += markdown_table(
        header + ["Holm-adjusted p"] + tail, rows_of_the_tests(comparison["holm_family"], with_holm=True)
    )
    return lines


def explanation_lines(comparison: Dict) -> List[str]:
    recall = comparison["recall_account"]
    medians = ", ".join(
        f"{arm} {number_text(median, 'count')}" for arm, median in recall["medians_of_held_out_rules_right"].items()
    )
    if recall["contradicts_the_recall_account"] is None:
        verdict = "no run of baseline or copies"
    elif recall["contradicts_the_recall_account"]:
        verdict = "a median of 1 or more contradicts the recall account"
    else:
        verdict = "consistent with the recall account, which predicts a median of 0"
    lines = [f"Recall account: median held-out rules right under teacher forcing: {medians}; {verdict}."]
    seed_status = comparison["seed_status_in_baseline"]
    if seed_status.get("sign_test") is None:
        lines.append("Seed status in baseline: no baseline run, or no pair or no unique training rule.")
    else:
        sign = seed_status["sign_test"]
        lines.append(
            f"Seed status in baseline (decides nothing about the tests): the {seed_status['pair_rules']} training"
            f" rules of the {seed_status['pair_graphs']} pairs whose graph no tuned seed has against the"
            f" {seed_status['unique_rules']} unique training rules whose graph no tuned seed has"
            f" ({seed_status['rules_of_graphs_of_three_or_more_rules']} rules of non-seed graphs of three or more"
            " training rules are in neither class); share right under teacher forcing, pair minus unique, over"
            f" {seed_status['runs']} runs: higher / lower / tied {sign['higher']} / {sign['lower']} / {sign['tied']},"
            f" exact sign test p = {exact_decimal_text(sign['two_sided_p_value'])}."
        )
    return lines


def descriptive_lines(comparison: Dict) -> List[str]:
    header = ["measurement (median [smallest, largest] over the runs)"] + [
        f"{arm} ({len(comparison['runs'][arm])} runs)" for arm in ARMS
    ]
    rows = []
    for row in comparison["descriptive"]:
        cells = [row["label"]]
        for arm in ARMS:
            description = row[arm]
            if description["runs"] == 0:
                cells.append("–")
                continue
            median, smallest, largest = (
                number_text(description[name], row["kind"]) for name in ("median", "smallest", "largest")
            )
            text = f"{median} [{smallest}, {largest}]"
            if description["runs"] < len(comparison["runs"][arm]):
                text += f" ({description['runs']} runs)"
            cells.append(text)
        rows.append(cells)
    return markdown_table(header, rows)


def per_rule_lines(comparison: Dict) -> List[str]:
    header = [
        "outcome by rule",
        "rules",
        "right in one run or more: " + " / ".join(ARMS),
        "right in every run: " + " / ".join(ARMS),
    ]
    rows = []
    for path, outcome in comparison["per_rule"].items():
        rows.append(
            [
                f"`{path}`",
                str(outcome["rules"]),
                " / ".join(str(outcome["rules_right_in_one_run_or_more"][arm]) for arm in ARMS),
                " / ".join(str(outcome["rules_right_in_every_run"][arm]) for arm in ARMS),
            ]
        )
    return markdown_table(header, rows)


def distance_lines(comparison: Dict) -> List[str]:
    distances = comparison["held_out_distances"]
    primary = comparison["fixed_sequence"][0]
    scored = Counter(distances["distance_to_the_nearest_scored_training_graph"])
    unscored = Counter(distances["distance_to_the_nearest_unscored_training_graph"])

    def histogram(counts: Counter) -> str:
        return ", ".join(
            f"{'–' if distance is None else distance}: {count}"
            for distance, count in sorted(counts.items(), key=lambda item: (item[0] is None, item[0] or 0))
        )

    lines = [
        "Token edit distance of the held-out rules to the nearest training graph (distance: rules): scored"
        f" {histogram(scored)}; unscored (more_graphs) {histogram(unscored)}.",
        "",
        f"H1 by rule: wrong decisions of {primary['first_arm']} minus those of {primary['second_arm']}, summed over"
        f" the training seeds {seeds_text(primary['training_seeds'])}, and the rule-runs right under teacher forcing:",
        "",
    ]
    arms = (primary["first_arm"], primary["second_arm"])
    header = [
        "held-out rules",
        "rules",
        "summed difference",
        "rules with fewer / more / as many wrong decisions",
        "rule-runs right: " + " / ".join(arms),
    ]
    rows = [
        [
            group_name,
            str(group["rules"]),
            difference_text(group["summed_difference"]),
            f"{group['rules_with_fewer_wrong_decisions']} / {group['rules_with_more_wrong_decisions']} /"
            f" {group['rules_with_as_many']}",
            " / ".join(str(group["rule_runs_right"][arm]) for arm in arms),
        ]
        for group_name, group in distances["primary_by_distance"].items()
    ]
    return lines + markdown_table(header, rows)


def directory_name_in_the_tables(run_directory) -> str:
    """The name of ``run_directory`` in the begin marker: its path from the top directory of the repository when
    it lies in the repository, otherwise the path as given."""
    run_path = Path(run_directory)
    try:
        return run_path.resolve().relative_to(REPOSITORY_DIRECTORY).as_posix()
    except ValueError:
        return run_path.as_posix()


def tables_begin_marker(run_directory) -> str:
    return (
        f"{TABLES_BEGIN_MARKER_START} Generated by scripts/compare_arms.py"
        f" {directory_name_in_the_tables(run_directory)} --tables; do not edit by hand. -->"
    )


def render_tables(comparison: Dict, run_directory) -> str:
    """The block of tables of the runs in ``run_directory``, from the begin marker to the end marker."""
    left_out = [
        f"{test['name']}: training seed {record['training_seed']} ({record['reason']})"
        for test in comparison["fixed_sequence"] + comparison["holm_family"]
        for record in test["left_out_training_seeds"]
    ]
    lines = [
        tables_begin_marker(run_directory),
        "",
        f"Runs of commit {comparison['git_commit']} at --random-seed {comparison['random_seed']}:"
        f" {comparison['held_out_rules']} held-out and {comparison['training_rules']} training rules; "
        + "; ".join(f"{arm} at training seeds {seeds_text(comparison['runs'][arm])}" for arm in ARMS)
        + ".",
    ]
    if left_out:
        lines.append("Left out: " + "; ".join(left_out) + ".")
    lines += [""] + tests_lines(comparison) + [""] + explanation_lines(comparison) + [""]
    lines += ["Descriptive (decides nothing):", ""] + descriptive_lines(comparison) + [""]
    lines += ["Per-rule outcomes (descriptive):", ""] + per_rule_lines(comparison) + [""]
    lines += distance_lines(comparison) + ["", TABLES_END_MARKER]
    return "\n".join(lines)


def render_report(comparison: Dict, run_directory) -> str:
    lines = ["# Paired comparison of the arms of the more-graphs study", "", f"Runs: {run_directory}.", ""]
    lines.append(render_tables(comparison, run_directory))
    lines += ["", "## Values by training seed", ""]
    header = ["test", "training seed", "first arm", "second arm", "difference"]
    rows = []
    for test in comparison["fixed_sequence"] + comparison["holm_family"]:
        for seed, first, second, difference in zip(
            test["training_seeds"], test["first_arm_values"], test["second_arm_values"], test["differences"]
        ):
            rows.append([test["name"], str(seed), count_text(first), count_text(second), difference_text(difference)])
    lines += markdown_table(header, rows)
    return "\n".join(lines) + "\n"


def tables_of(record_text: str, run_directory) -> Optional[str]:
    """The block of tables of ``run_directory`` in ``record_text``, both markers included; None when there is no
    such block. ValueError when the begin and end markers do not alternate or the directory has two blocks."""
    marker_pattern = re.compile(f"{re.escape(TABLES_BEGIN_MARKER_START)}|{re.escape(TABLES_END_MARKER)}")
    marker_kinds = [
        "end" if marker.group() == TABLES_END_MARKER else "begin" for marker in marker_pattern.finditer(record_text)
    ]
    if marker_kinds != ["begin", "end"] * (len(marker_kinds) // 2):
        raise ValueError(
            "a record must hold each block of more-graphs comparison tables as a begin marker followed by an end"
            f" marker, not the markers {', '.join(marker_kinds)}"
        )
    begin_marker = tables_begin_marker(run_directory)
    block_count = record_text.count(begin_marker)
    if block_count == 0:
        return None
    if block_count > 1:
        raise ValueError(
            f"the record holds {block_count} blocks of tables of {directory_name_in_the_tables(run_directory)}"
        )
    begin = record_text.index(begin_marker)
    end = record_text.index(TABLES_END_MARKER, begin)
    return record_text[begin : end + len(TABLES_END_MARKER)]


# --------------------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------------------
def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_directory", help="Directory with one subdirectory <arm>_seed<training seed> per run.")
    parser.add_argument("--output", help="Write the comparison as JSON to this file.")
    parser.add_argument("--tables", action="store_true", help="Print only the block of tables of a record.")
    parser.add_argument(
        "--check",
        metavar="RECORD",
        help="Compare the block of tables with the one in the file RECORD; exit with status 1 when they differ.",
    )
    return parser


def main(argument_list: Optional[Sequence[str]] = None) -> Dict:
    """Run from the command line, or from ``argument_list`` in place of ``sys.argv[1:]``; return the comparison."""
    parser = build_argument_parser()
    parsed_arguments = parser.parse_args(argument_list)
    try:
        comparison = compare_runs(parsed_arguments.run_directory)
    except RunsRefused as refusal:
        parser.error(str(refusal))
    if parsed_arguments.output:
        output_path = Path(parsed_arguments.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(comparison, indent=1) + "\n")
    tables = render_tables(comparison, parsed_arguments.run_directory)
    if parsed_arguments.check:
        try:
            committed_tables = tables_of(Path(parsed_arguments.check).read_text(), parsed_arguments.run_directory)
        except (OSError, ValueError) as error:
            print(f"{parsed_arguments.check}: {error}", file=sys.stderr)
            raise SystemExit(1)
        if committed_tables is None:
            print(f"{parsed_arguments.check} holds no block of tables of these runs", file=sys.stderr)
            raise SystemExit(1)
        if committed_tables != tables:
            difference = difflib.unified_diff(
                committed_tables.splitlines(), tables.splitlines(), parsed_arguments.check, "the runs", lineterm=""
            )
            print("\n".join(difference), file=sys.stderr)
            raise SystemExit(1)
        print(f"the tables of {parsed_arguments.check} are those of the runs")
    elif parsed_arguments.tables:
        print(tables)
    else:
        print(render_report(comparison, parsed_arguments.run_directory), end="")
    return comparison


if __name__ == "__main__":
    main()
