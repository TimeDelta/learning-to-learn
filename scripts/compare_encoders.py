"""Compare the two graph encoders of scripts/evaluate_latent_guidance.py over paired runs, as the plan in
docs/encoder_comparison_plan.md fixes it.

    python scripts/compare_encoders.py results/graph_vae/encoder_comparison_98ed5a2
    python scripts/compare_encoders.py results/graph_vae/encoder_comparison_98ed5a2 --readme-table
    python scripts/compare_encoders.py results/graph_vae/encoder_comparison_98ed5a2 --output comparison.json

The directory holds one subdirectory per run, named ``<encoder>_seed<training seed>`` (for example
``attention_seed0``), with the ``summary.json`` that scripts/evaluate_latent_guidance.py wrote into it. Other
entries of the directory are not read. The encoders are ``attention`` (the baseline) and ``asynchronous`` (the
candidate). A pair is the two runs of one training seed, and a difference is the value of the asynchronous run
minus that of the attention run.

Which runs are refused
----------------------

The script stops with exit status 2 and says why when

* a summary cannot be read, lacks an entry that the comparison reads, holds a value that is not a finite number
  where the comparison reads a number or has a total that is not a whole number;
* a summary names another encoder or another training seed than the name of its directory;
* the runs come from different commits or have different ``--random-seed`` values;
* a run had uncommitted changes (``run_start.git_diff_sha256`` is not null) or does not know its commit;
* the arguments of two runs differ in anything but ``output_dir``, ``message_passing`` and ``training_seed``;
* the two runs of a pair have different ``decoder_seed`` or ``seed_of_the_training_run`` values;
* two runs list the training rules or the held-out rules in different orders (the ``rule_keys`` of
  ``teacher_forced_decisions`` and of ``reconstruction``).

A training seed at which one of the two runs has no summary (it failed or did not run) is reported and its
pair is left out, as the plan says. The run of the other encoder at that seed enters no statistic, but it is
checked with the other runs, and a mismatch in it refuses the comparison.

What is computed
----------------

* The tests of the plan. The primary endpoint is
  ``teacher_forced_decisions.train.rules_with_every_structure_decision_right``. The secondary endpoints are
  ``teacher_forced_decisions.test.rules_with_every_structure_decision_right``,
  ``reconstruction.train.same_structure_ignoring_constants``,
  ``reconstruction.test.same_structure_ignoring_constants`` and
  ``teacher_forced_decisions.train.attribute_value_close``. For each, over the pairs: the numbers of pairs in
  which the asynchronous run is higher, lower or equal, the exact two-sided Wilcoxon signed-rank test with
  Pratt's treatment of zeros (``update_rule_statistics.exact_signed_rank_test``) and the Hodges–Lehmann
  estimate of the difference with its interval (``update_rule_statistics.hodges_lehmann_estimate``). The
  interval is taken from the null distribution of the signed-rank statistic without ties. If the differences
  are independent draws from a distribution that is symmetric about its centre, its confidence level is exact
  when that distribution is continuous and a lower bound when it is not, as for differences of counts. The
  plan names the estimate and its interval for the primary endpoint only. The p-values of the secondary
  endpoints are Holm-adjusted together (``update_rule_statistics.holm_adjusted_p_values``); their intervals
  are not adjusted for multiplicity.
* Per-rule outcomes (descriptive): for every rule of the outcome lists
  ``teacher_forced_decisions.<split>.every_structure_decision_right_by_rule`` and
  ``reconstruction.<split>.same_structure_by_rule``, for the training rules (``train``) and the held-out rules
  (``test``), the number of training seeds at which each encoder got it right, and from these the rules right
  at more seeds with each encoder, at every seed and at one seed or more.
* The descriptive table with the rows that README.md shows: the median, the smallest and the largest value
  over the runs of each encoder, and the numbers of pairs in which the asynchronous run is higher, lower or
  equal (exploratory; the plan tests none of these rows other than the endpoints). The totals of counts
  (rules, proposals, children) come from the summaries. "Distinct new valid structures" of the decoded
  proposals adds the counts of the four sources ``decoded_from_parent_latents``,
  ``decoded_from_perturbed_parent_latents``, ``decoded_after_descent_on_predicted_value`` and
  ``decoded_from_samples_around_the_training_latents``: each source counts the structures that it found and
  that none of the scored rules has, so a structure found by two sources counts twice.
* More measurements of the predictions, described in the same way: the correlations on the valid held-out
  rules, the width of the bootstrap interval of the fitness head's correlation and the ridge regression over
  random splits; and the number of runs of each encoder whose 95% bootstrap interval of the fitness head's
  correlation on the held-out rules includes 0.

Output
------

Without ``--readme-table`` the script prints a report with all of the above and the values of every pair.
``--readme-table`` prints only the block of the runs that README.md holds between the comment lines
``<!-- encoder comparison tables: begin. ... -->`` and ``<!-- encoder comparison tables: end -->``: the tests
and the descriptive table. The begin marker names the directory of the runs, by its path from the top directory
of the repository when it lies in the repository and otherwise by the path as given. README.md holds one block
for each directory of committed runs in results/graph_vae, and a test checks that each block is the one rendered
from the runs of its directory. ``--output`` writes the comparison as JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

REPOSITORY_DIRECTORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_DIRECTORY))

from update_rule_statistics import exact_signed_rank_test, hodges_lehmann_estimate, holm_adjusted_p_values  # noqa: E402

BASELINE_ENCODER = "attention"
CANDIDATE_ENCODER = "asynchronous"
ENCODERS = (BASELINE_ENCODER, CANDIDATE_ENCODER)
SUMMARY_FILE_NAME = "summary.json"
RUN_DIRECTORY_NAME_PATTERN = re.compile(r"^(?P<encoder>attention|asynchronous)_seed(?P<training_seed>0|[1-9][0-9]*)$")
# The arguments in which the runs of one comparison may differ: they name the run, its encoder and its seed.
ARGUMENTS_THAT_MAY_DIFFER = ("output_dir", "message_passing", "training_seed")
COMPARISON_FORMAT = "comparison of scripts/compare_encoders.py, version 1"
# README.md holds one block of tables for each directory of committed runs. The begin marker of a block names its
# directory (readme_table_begin_marker); the end marker is the same for every block.
README_TABLE_BEGIN_MARKER_START = "<!-- encoder comparison tables: begin."
README_TABLE_END_MARKER = "<!-- encoder comparison tables: end -->"

DECODED_PROPOSAL_SOURCES = (
    "decoded_from_parent_latents",
    "decoded_from_perturbed_parent_latents",
    "decoded_after_descent_on_predicted_value",
    "decoded_from_samples_around_the_training_latents",
)
MUTATION_SOURCE = "one_mutation_children_of_the_same_parents"
# (section, outcome by rule) of the per-rule outcomes; each is read for the training and the held-out rules
PER_RULE_OUTCOMES = (
    ("teacher_forced_decisions", "every_structure_decision_right_by_rule"),
    ("reconstruction", "same_structure_by_rule"),
)
SPLITS = ("train", "test")
SPLIT_NAMES = {"train": "training rules", "test": "held-out rules"}


class RunsRefused(ValueError):
    """The runs cannot be compared as the plan says; the message says why."""


# --------------------------------------------------------------------------------------------------
# Measurements
# --------------------------------------------------------------------------------------------------
class Measurement(NamedTuple):
    """One number of a run: the label of its row, how it is printed and how it is read from a summary.

    ``label`` holds ``{total}`` where the row names a total, such as the number of rules of a count;
    ``total_of`` reads that total from a summary. ``kind`` is "count", "rate", "correlation" or "seconds".
    (A NamedTuple and not a dataclass: the tests load the script without registering it in sys.modules.)
    """

    key: str
    label: str
    kind: str
    value_of: Callable[[Dict], Optional[float]]
    total_of: Optional[Callable[[Dict], int]] = None


def value_at(summary: Dict, dotted_path: str):
    """The entry of ``summary`` at ``dotted_path`` (keys joined by dots); RunsRefused when one is missing."""
    node = summary
    for key in dotted_path.split("."):
        if not isinstance(node, dict) or key not in node:
            raise RunsRefused(f"no entry {dotted_path}")
        node = node[key]
    return node


def entry(dotted_path: str) -> Callable[[Dict], Optional[float]]:
    return lambda summary: value_at(summary, dotted_path)


def proposal_total(sources: Sequence[str], field_name: str) -> Callable[[Dict], int]:
    """The sum of ``field_name`` over the proposal sources ``sources`` of a summary."""
    return lambda summary: sum(value_at(summary, f"proposal.{source}.{field_name}") for source in sources)


def count_measurement(key: str, label: str, dotted_path: str, total_path: str) -> Measurement:
    return Measurement(key, label, "count", entry(dotted_path), entry(total_path))


PRIMARY_ENDPOINT = count_measurement(
    "teacher_forced_decisions.train.rules_with_every_structure_decision_right",
    "training rules with every structure decision right under teacher forcing (of {total})",
    "teacher_forced_decisions.train.rules_with_every_structure_decision_right",
    "teacher_forced_decisions.train.rules",
)
HELD_OUT_TEACHER_FORCED = count_measurement(
    "teacher_forced_decisions.test.rules_with_every_structure_decision_right",
    "held-out rules with every structure decision right under teacher forcing (of {total})",
    "teacher_forced_decisions.test.rules_with_every_structure_decision_right",
    "teacher_forced_decisions.test.rules",
)
TRAINING_SAME_STRUCTURE = count_measurement(
    "reconstruction.train.same_structure_ignoring_constants",
    "training rules decoded with the same structure, constants ignored (of {total})",
    "reconstruction.train.same_structure_ignoring_constants",
    "reconstruction.train.rules",
)
HELD_OUT_SAME_STRUCTURE = count_measurement(
    "reconstruction.test.same_structure_ignoring_constants",
    "held-out rules decoded with the same structure, constants ignored (of {total})",
    "reconstruction.test.same_structure_ignoring_constants",
    "reconstruction.test.rules",
)
ATTRIBUTE_VALUES_WITHIN_TOLERANCE = Measurement(
    "teacher_forced_decisions.train.attribute_value_close",
    "share of attribute values within tolerance under teacher forcing, training rules",
    "rate",
    entry("teacher_forced_decisions.train.attribute_value_close"),
)
SECONDARY_ENDPOINTS = (
    HELD_OUT_TEACHER_FORCED,
    TRAINING_SAME_STRUCTURE,
    HELD_OUT_SAME_STRUCTURE,
    ATTRIBUTE_VALUES_WITHIN_TOLERANCE,
)

DESCRIPTIVE_ROWS = (
    PRIMARY_ENDPOINT,
    HELD_OUT_TEACHER_FORCED,
    count_measurement(
        "reconstruction.train.readable_as_update_rule",
        "training rules decoded from their latent mean as an update rule (of {total})",
        "reconstruction.train.readable_as_update_rule",
        "reconstruction.train.rules",
    ),
    TRAINING_SAME_STRUCTURE,
    HELD_OUT_SAME_STRUCTURE,
    Measurement(
        "teacher_forced_decisions.train.node_type_accuracy",
        "node-type accuracy under teacher forcing, training rules",
        "rate",
        entry("teacher_forced_decisions.train.node_type_accuracy"),
    ),
    Measurement(
        "teacher_forced_decisions.train.edge_recall",
        "edge recall under teacher forcing, training rules",
        "rate",
        entry("teacher_forced_decisions.train.edge_recall"),
    ),
    ATTRIBUTE_VALUES_WITHIN_TOLERANCE,
    Measurement(
        "prediction.latent_fitness_head.test_rules.spearman",
        "Spearman correlation of the fitness head's prediction with the objective, the {total} held-out rules",
        "correlation",
        entry("prediction.latent_fitness_head.test_rules.spearman"),
        entry("prediction.latent_fitness_head.test_rules.rules"),
    ),
    Measurement(
        "prediction.ridge_on_six_graph_features.test_rules.spearman",
        "Spearman correlation of ridge regression on six graph features with the objective, the {total} held-out"
        " rules",
        "correlation",
        entry("prediction.ridge_on_six_graph_features.test_rules.spearman"),
        entry("prediction.ridge_on_six_graph_features.test_rules.rules"),
    ),
    Measurement(
        "decoded_proposals.valid_optimizers",
        "valid optimizers among the {total} decoded proposals",
        "count",
        proposal_total(DECODED_PROPOSAL_SOURCES, "valid_optimizers"),
        proposal_total(DECODED_PROPOSAL_SOURCES, "proposed"),
    ),
    Measurement(
        "decoded_proposals.distinct_new_valid_structures",
        "distinct new valid structures among the {total} decoded proposals, summed over the four sources",
        "count",
        proposal_total(DECODED_PROPOSAL_SOURCES, "distinct_new_valid_structures"),
        proposal_total(DECODED_PROPOSAL_SOURCES, "proposed"),
    ),
    Measurement(
        "decoded_proposals.better_than_best_parent",
        "decoded proposals better than the best parent (of {total})",
        "count",
        proposal_total(DECODED_PROPOSAL_SOURCES, "better_than_best_parent"),
        proposal_total(DECODED_PROPOSAL_SOURCES, "proposed"),
    ),
    Measurement(
        "one_mutation_children.valid_optimizers",
        "valid optimizers among the {total} one-mutation children",
        "count",
        proposal_total((MUTATION_SOURCE,), "valid_optimizers"),
        proposal_total((MUTATION_SOURCE,), "proposed"),
    ),
    Measurement(
        "one_mutation_children.distinct_new_valid_structures",
        "distinct new valid structures among the {total} one-mutation children",
        "count",
        proposal_total((MUTATION_SOURCE,), "distinct_new_valid_structures"),
        proposal_total((MUTATION_SOURCE,), "proposed"),
    ),
    Measurement(
        "one_mutation_children.better_than_best_parent",
        "one-mutation children better than the best parent (of {total})",
        "count",
        proposal_total((MUTATION_SOURCE,), "better_than_best_parent"),
        proposal_total((MUTATION_SOURCE,), "proposed"),
    ),
    Measurement("seconds.training_the_vae", "seconds training the VAE", "seconds", entry("seconds.training_the_vae")),
)

FITNESS_HEAD_ON_HELD_OUT_RULES = "prediction.latent_fitness_head.test_rules"


def interval_width(dotted_path: str) -> Callable[[Dict], Optional[float]]:
    """The width of the ``interval_95`` at ``dotted_path``; None when the summary has no interval there."""

    def width_of(summary: Dict) -> Optional[float]:
        interval = value_at(summary, f"{dotted_path}.interval_95")
        return None if interval is None else interval[1] - interval[0]

    return width_of


# Rows that only the report prints (and --output writes): more measurements of the predictions.
FURTHER_DESCRIPTIVE_ROWS = (
    Measurement(
        "prediction.latent_fitness_head.valid_test_rules.spearman",
        "Spearman correlation of the fitness head's prediction with the objective, the {total} valid held-out rules",
        "correlation",
        entry("prediction.latent_fitness_head.valid_test_rules.spearman"),
        entry("prediction.latent_fitness_head.valid_test_rules.rules"),
    ),
    Measurement(
        f"{FITNESS_HEAD_ON_HELD_OUT_RULES}.interval_95 width",
        "width of the 95% bootstrap interval of the fitness head's correlation, the {total} held-out rules",
        "correlation",
        interval_width(FITNESS_HEAD_ON_HELD_OUT_RULES),
        entry(f"{FITNESS_HEAD_ON_HELD_OUT_RULES}.rules"),
    ),
    Measurement(
        "prediction.ridge_on_six_graph_features.valid_test_rules.spearman",
        "Spearman correlation of ridge regression on six graph features with the objective, the {total} valid"
        " held-out rules",
        "correlation",
        entry("prediction.ridge_on_six_graph_features.valid_test_rules.spearman"),
        entry("prediction.ridge_on_six_graph_features.valid_test_rules.rules"),
    ),
    Measurement(
        "prediction.ridge_on_six_graph_features.test_rules_over_random_splits.mean",
        "Spearman correlation of ridge regression on six graph features with the objective, held-out rules: mean"
        " over {total} random splits of the scored rules",
        "correlation",
        entry("prediction.ridge_on_six_graph_features.test_rules_over_random_splits.mean"),
        entry("prediction.ridge_on_six_graph_features.test_rules_over_random_splits.splits"),
    ),
)


MEASUREMENTS = (PRIMARY_ENDPOINT,) + SECONDARY_ENDPOINTS + DESCRIPTIVE_ROWS + FURTHER_DESCRIPTIVE_ROWS
# The lists of rule keys that every run must hold in the same order.
RULE_ORDER_ENTRIES = tuple(f"{section}.{split}.rule_keys" for section, _ in PER_RULE_OUTCOMES for split in SPLITS)
# The entries that the checks read, besides those of MEASUREMENTS.
CHECKED_ENTRIES = (
    "arguments.message_passing",
    "arguments.training_seed",
    "arguments.random_seed",
    "run_start.git_commit",
    "run_start.git_diff_sha256",
    "seeds.random_seed",
    "seeds.training_seed",
    "seeds.decoder_seed",
    "seeds.seed_of_the_training_run",
    "encoder.message_passing",
) + tuple(
    f"{section}.{split}.{entry_name}"
    for section, outcome_name in PER_RULE_OUTCOMES
    for split in SPLITS
    for entry_name in ("rule_keys", outcome_name)
)


# --------------------------------------------------------------------------------------------------
# Reading and checking the runs
# --------------------------------------------------------------------------------------------------
def run_name(encoder: str, training_seed: int) -> str:
    return f"{encoder}_seed{training_seed}"


def read_summary(summary_path: Path) -> Dict:
    try:
        summary = json.loads(summary_path.read_text())
    except (OSError, ValueError) as error:
        raise RunsRefused(f"{summary_path} cannot be read as JSON: {error}") from error
    if not isinstance(summary, dict):
        raise RunsRefused(f"{summary_path} does not hold a JSON object")
    return summary


def read_runs(run_directory: Path) -> Tuple[Dict[Tuple[str, int], Dict], List[Tuple[str, int]]]:
    """The summary of every run directory in ``run_directory``, keyed by (encoder, training seed), and the
    (encoder, training seed) of every run directory without a summary."""
    if not run_directory.is_dir():
        raise RunsRefused(f"{run_directory} is not a directory")
    summaries: Dict[Tuple[str, int], Dict] = {}
    runs_without_a_summary: List[Tuple[str, int]] = []
    for path in sorted(run_directory.iterdir()):
        name_match = RUN_DIRECTORY_NAME_PATTERN.match(path.name)
        if name_match is None or not path.is_dir():
            continue
        run = (name_match["encoder"], int(name_match["training_seed"]))
        summary_path = path / SUMMARY_FILE_NAME
        if summary_path.is_file():
            summaries[run] = read_summary(summary_path)
        else:
            runs_without_a_summary.append(run)
    return summaries, runs_without_a_summary


def is_finite_number(value) -> bool:
    """True for an int or a float that is neither NaN nor infinite; False for a bool, None and anything else."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def check_each_summary_has_its_entries(summaries: Dict[Tuple[str, int], Dict]) -> None:
    """Every summary holds every entry that the checks and the measurements read, every measurement is a finite
    number or None and every total is a whole number; otherwise RunsRefused names the run and the entry."""
    for run, summary in sorted(summaries.items()):
        try:
            if not isinstance(summary.get("arguments"), dict):
                raise RunsRefused("arguments is not a JSON object")
            for dotted_path in CHECKED_ENTRIES:
                value_at(summary, dotted_path)
            for measurement in MEASUREMENTS:
                try:
                    value = measurement.value_of(summary)
                    total = None if measurement.total_of is None else measurement.total_of(summary)
                except (TypeError, IndexError) as error:
                    raise RunsRefused(f"{measurement.key} cannot be read: {error}") from error
                if value is not None and not is_finite_number(value):
                    raise RunsRefused(f"{measurement.key} is {value!r}, not a finite number")
                if measurement.total_of is not None and (not isinstance(total, int) or isinstance(total, bool)):
                    raise RunsRefused(f"the total of {measurement.key} is {total!r}, not a whole number")
        except RunsRefused as refusal:
            raise RunsRefused(f"{run_name(*run)}/{SUMMARY_FILE_NAME}: {refusal}") from refusal


def check_each_summary_against_its_directory(summaries: Dict[Tuple[str, int], Dict]) -> None:
    for (encoder, training_seed), summary in summaries.items():
        name = run_name(encoder, training_seed)
        for dotted_path, expected in (
            ("encoder.message_passing", encoder),
            ("arguments.message_passing", encoder),
            ("seeds.training_seed", training_seed),
            ("arguments.training_seed", training_seed),
        ):
            found = value_at(summary, dotted_path)
            if found != expected:
                raise RunsRefused(
                    f"{name}/{SUMMARY_FILE_NAME}: {dotted_path} is {found!r}, but the directory name says {expected!r}"
                )
        if value_at(summary, "seeds.random_seed") != value_at(summary, "arguments.random_seed"):
            raise RunsRefused(f"{name}/{SUMMARY_FILE_NAME}: seeds.random_seed differs from arguments.random_seed")


def runs_by_value(summaries: Dict[Tuple[str, int], Dict], value_of: Callable[[Dict], object]) -> Dict[str, List[str]]:
    """The names of the runs that have each value (as JSON text) of ``value_of``."""
    names_by_value: Dict[str, List[str]] = {}
    for run, summary in sorted(summaries.items()):
        names_by_value.setdefault(json.dumps(value_of(summary), sort_keys=True), []).append(run_name(*run))
    return names_by_value


def refuse_unless_one_value(summaries: Dict[Tuple[str, int], Dict], value_of: Callable[[Dict], object], what: str):
    names_by_value = runs_by_value(summaries, value_of)
    if len(names_by_value) > 1:
        listed = "; ".join(f"{value}: {', '.join(names)}" for value, names in names_by_value.items())
        raise RunsRefused(f"the runs differ in {what} ({listed})")


def refuse_unless_one_rule_order(summaries: Dict[Tuple[str, int], Dict], dotted_path: str) -> None:
    """RunsRefused unless every run holds the same list of rule keys at ``dotted_path``. The message names the
    runs whose list differs from the most common one and, for the first of them, the first position where the
    two lists differ, not the whole lists."""
    rule_keys_by_run = {run: value_at(summary, dotted_path) for run, summary in sorted(summaries.items())}
    for run, rule_keys in rule_keys_by_run.items():
        if not isinstance(rule_keys, list):
            raise RunsRefused(f"{run_name(*run)}: {dotted_path} is not a list")
    # The lists as JSON text, which can be counted.
    run_count_by_order = Counter(json.dumps(rule_keys) for rule_keys in rule_keys_by_run.values())
    if len(run_count_by_order) == 1:
        return
    most_common_order = max(run_count_by_order, key=run_count_by_order.get)
    runs_with_the_most_common_order = [
        run for run, rule_keys in rule_keys_by_run.items() if json.dumps(rule_keys) == most_common_order
    ]
    differing_runs = [run for run in rule_keys_by_run if run not in runs_with_the_most_common_order]
    reference_run, first_differing_run = runs_with_the_most_common_order[0], differing_runs[0]
    reference_keys, first_differing_keys = rule_keys_by_run[reference_run], rule_keys_by_run[first_differing_run]
    reference_name, first_differing_name = run_name(*reference_run), run_name(*first_differing_run)
    first_differing_position = next(
        (
            rule_position
            for rule_position, (rule_key, reference_rule_key) in enumerate(zip(first_differing_keys, reference_keys))
            if rule_key != reference_rule_key
        ),
        None,
    )
    if first_differing_position is None:
        # One list starts with the whole other list.
        first_difference = (
            f"{first_differing_name} lists {len(first_differing_keys)} rules and {reference_name}"
            f" lists {len(reference_keys)}"
        )
    else:
        first_difference = (
            f"at position {first_differing_position} {first_differing_name} lists"
            f" {first_differing_keys[first_differing_position]!r} and {reference_name} lists"
            f" {reference_keys[first_differing_position]!r}"
        )
    other_run_count = len(runs_with_the_most_common_order) - 1
    reference_text = reference_name
    if other_run_count:
        reference_text += f" and {other_run_count} other run" + ("" if other_run_count == 1 else "s")
    verb = "differs" if len(differing_runs) == 1 else "differ"
    raise RunsRefused(
        f"the runs differ in {dotted_path}: {', '.join(run_name(*run) for run in differing_runs)} {verb} from"
        f" {reference_text}; {first_difference}"
    )


def check_code_and_rules(summaries: Dict[Tuple[str, int], Dict]) -> None:
    """One commit without uncommitted changes, one --random-seed, one set of arguments and one rule order."""
    for run, summary in sorted(summaries.items()):
        if value_at(summary, "run_start.git_commit") is None:
            raise RunsRefused(f"{run_name(*run)}: the commit of the run is unknown (run_start.git_commit is null)")
        if value_at(summary, "run_start.git_diff_sha256") is not None:
            raise RunsRefused(
                f"{run_name(*run)}: the run had uncommitted changes (run_start.git_diff_sha256 is"
                f" {value_at(summary, 'run_start.git_diff_sha256')})"
            )
    refuse_unless_one_value(summaries, entry("run_start.git_commit"), "their commit")
    refuse_unless_one_value(summaries, entry("seeds.random_seed"), "--random-seed")
    argument_names = sorted(set().union(*(value_at(summary, "arguments") for summary in summaries.values())))
    for argument_name in argument_names:
        if argument_name not in ARGUMENTS_THAT_MAY_DIFFER:
            refuse_unless_one_value(
                summaries, lambda summary: summary["arguments"].get(argument_name), f"the argument {argument_name}"
            )
    for dotted_path in RULE_ORDER_ENTRIES:
        refuse_unless_one_rule_order(summaries, dotted_path)
    for section, outcome_name in PER_RULE_OUTCOMES:
        for split in SPLITS:
            for run, summary in sorted(summaries.items()):
                rule_count = len(value_at(summary, f"{section}.{split}.rule_keys"))
                outcomes = value_at(summary, f"{section}.{split}.{outcome_name}")
                if not isinstance(outcomes, list) or len(outcomes) != rule_count:
                    raise RunsRefused(
                        f"{run_name(*run)}: {section}.{split}.{outcome_name} does not hold one outcome per rule"
                    )


def check_pairs(summaries: Dict[Tuple[str, int], Dict], paired_seeds: Sequence[int]) -> None:
    """The two runs of a pair start from the same decoder seed and the same seed of the training run."""
    for training_seed in paired_seeds:
        for seed_name in ("decoder_seed", "seed_of_the_training_run"):
            baseline_value = value_at(summaries[(BASELINE_ENCODER, training_seed)], f"seeds.{seed_name}")
            candidate_value = value_at(summaries[(CANDIDATE_ENCODER, training_seed)], f"seeds.{seed_name}")
            if baseline_value != candidate_value:
                raise RunsRefused(
                    f"the pair of training seed {training_seed} differs in {seed_name}:"
                    f" {BASELINE_ENCODER} {baseline_value}, {CANDIDATE_ENCODER} {candidate_value}"
                )


def pair_runs(
    summaries: Dict[Tuple[str, int], Dict], runs_without_a_summary: Sequence[Tuple[str, int]]
) -> Tuple[List[int], List[Dict]]:
    """The training seeds with a summary of both encoders, and a record of every other training seed."""
    training_seeds = sorted({seed for _, seed in summaries} | {seed for _, seed in runs_without_a_summary})
    paired_seeds, left_out = [], []
    for training_seed in training_seeds:
        reasons = []
        for encoder in ENCODERS:
            if (encoder, training_seed) in summaries:
                continue
            if (encoder, training_seed) in runs_without_a_summary:
                reasons.append(f"{run_name(encoder, training_seed)} has no {SUMMARY_FILE_NAME}")
            else:
                reasons.append(f"there is no run directory {run_name(encoder, training_seed)}")
        if reasons:
            left_out.append({"training_seed": training_seed, "reason": "; ".join(reasons)})
        else:
            paired_seeds.append(training_seed)
    return paired_seeds, left_out


# --------------------------------------------------------------------------------------------------
# The comparison
# --------------------------------------------------------------------------------------------------
def values_of(measurement: Measurement, summaries: Dict, encoder: str, paired_seeds: Sequence[int]) -> List:
    return [measurement.value_of(summaries[(encoder, training_seed)]) for training_seed in paired_seeds]


def totals_of(measurement: Measurement, summaries: Dict, paired_seeds: Sequence[int]) -> Optional[List[int]]:
    """The distinct totals of a count over the paired runs, smallest first; None for a measurement without one."""
    if measurement.total_of is None:
        return None
    return sorted(
        {
            int(measurement.total_of(summaries[(encoder, training_seed)]))
            for encoder in ENCODERS
            for training_seed in paired_seeds
        }
    )


def paired_test(measurement: Measurement, summaries: Dict, paired_seeds: Sequence[int]) -> Dict:
    """Signed-rank test and Hodges–Lehmann estimate of the differences asynchronous minus attention."""
    baseline_values = values_of(measurement, summaries, BASELINE_ENCODER, paired_seeds)
    candidate_values = values_of(measurement, summaries, CANDIDATE_ENCODER, paired_seeds)
    for encoder, values in ((BASELINE_ENCODER, baseline_values), (CANDIDATE_ENCODER, candidate_values)):
        for training_seed, value in zip(paired_seeds, values):
            if not is_finite_number(value):
                raise RunsRefused(f"{run_name(encoder, training_seed)}: {measurement.key} is {value!r}, not a number")
    differences = [float(candidate) - float(baseline) for candidate, baseline in zip(candidate_values, baseline_values)]
    test = exact_signed_rank_test(differences)
    estimate = hodges_lehmann_estimate(differences)
    has_interval = estimate.interval_lower is not None
    return {
        "endpoint": measurement.key,
        "label": measurement.label,
        "kind": measurement.kind,
        "totals": totals_of(measurement, summaries, paired_seeds),
        "training_seeds": list(paired_seeds),
        BASELINE_ENCODER: baseline_values,
        CANDIDATE_ENCODER: candidate_values,
        "differences": differences,
        "higher": test.positive_count,
        "lower": test.negative_count,
        "tied": test.zero_count,
        "two_sided_p_value": test.two_sided_p_value,
        "hodges_lehmann_estimate": estimate.estimate,
        "interval": [estimate.interval_lower, estimate.interval_upper] if has_interval else None,
        "achieved_confidence": estimate.achieved_confidence,
        "requested_confidence": estimate.requested_confidence,
    }


def per_rule_counts(summaries: Dict, paired_seeds: Sequence[int]) -> Dict:
    """For every outcome of PER_RULE_OUTCOMES and split, how many rules each encoder got right at how many seeds."""
    counts = {}
    first_summary = summaries[(BASELINE_ENCODER, paired_seeds[0])]
    seed_count = len(paired_seeds)
    for section, outcome_name in PER_RULE_OUTCOMES:
        for split in SPLITS:
            rule_keys = value_at(first_summary, f"{section}.{split}.rule_keys")
            outcome_path = f"{section}.{split}.{outcome_name}"
            seeds_right_by_rule = {
                encoder: [
                    sum(
                        bool(value_at(summaries[(encoder, training_seed)], outcome_path)[rule_index])
                        for training_seed in paired_seeds
                    )
                    for rule_index in range(len(rule_keys))
                ]
                for encoder in ENCODERS
            }
            # For each rule, the number of seeds at which the baseline and the number at which the candidate got it
            # right.
            seeds_right_with_each_encoder_by_rule = list(
                zip(seeds_right_by_rule[BASELINE_ENCODER], seeds_right_by_rule[CANDIDATE_ENCODER])
            )
            counts[outcome_path] = {
                "rules": len(rule_keys),
                "seeds": seed_count,
                "rules_right_at_more_seeds": {
                    BASELINE_ENCODER: sum(
                        baseline_seeds_right > candidate_seeds_right
                        for baseline_seeds_right, candidate_seeds_right in seeds_right_with_each_encoder_by_rule
                    ),
                    CANDIDATE_ENCODER: sum(
                        candidate_seeds_right > baseline_seeds_right
                        for baseline_seeds_right, candidate_seeds_right in seeds_right_with_each_encoder_by_rule
                    ),
                },
                "rules_right_at_as_many_seeds": sum(
                    baseline_seeds_right == candidate_seeds_right
                    for baseline_seeds_right, candidate_seeds_right in seeds_right_with_each_encoder_by_rule
                ),
                "rules_right_at_every_seed": {
                    encoder: sum(count == seed_count for count in seeds_right_by_rule[encoder]) for encoder in ENCODERS
                },
                "rules_right_at_every_seed_with_both_encoders": sum(
                    baseline_seeds_right == seed_count and candidate_seeds_right == seed_count
                    for baseline_seeds_right, candidate_seeds_right in seeds_right_with_each_encoder_by_rule
                ),
                "rules_right_at_one_seed_or_more": {
                    encoder: sum(count > 0 for count in seeds_right_by_rule[encoder]) for encoder in ENCODERS
                },
                "rule_keys": rule_keys,
                "seeds_right_by_rule": seeds_right_by_rule,
            }
    return counts


def describe(values: Sequence[Optional[float]]) -> Dict:
    """Median, smallest and largest of the values that are not None, and their number."""
    defined = [value for value in values if value is not None]
    if not defined:
        return {"median": None, "smallest": None, "largest": None, "runs": 0}
    return {
        "median": statistics.median(defined),
        "smallest": min(defined),
        "largest": max(defined),
        "runs": len(defined),
    }


def descriptive_row(measurement: Measurement, summaries: Dict, paired_seeds: Sequence[int]) -> Dict:
    values = {encoder: values_of(measurement, summaries, encoder, paired_seeds) for encoder in ENCODERS}
    defined_pairs = [
        (baseline, candidate)
        for baseline, candidate in zip(values[BASELINE_ENCODER], values[CANDIDATE_ENCODER])
        if baseline is not None and candidate is not None
    ]
    return {
        "key": measurement.key,
        "label": measurement.label,
        "kind": measurement.kind,
        "totals": totals_of(measurement, summaries, paired_seeds),
        **{encoder: describe(values[encoder]) for encoder in ENCODERS},
        "values": values,
        "pairs": {
            "higher": sum(candidate > baseline for baseline, candidate in defined_pairs),
            "lower": sum(candidate < baseline for baseline, candidate in defined_pairs),
            "tied": sum(candidate == baseline for baseline, candidate in defined_pairs),
            "pairs": len(defined_pairs),
        },
    }


def intervals_including_zero(summaries: Dict, paired_seeds: Sequence[int], dotted_path: str) -> Dict:
    """For each encoder, the number of runs whose ``interval_95`` at ``dotted_path`` includes 0, and the number
    of runs that have an interval there."""
    counts = {}
    for encoder in ENCODERS:
        intervals = [
            value_at(summaries[(encoder, training_seed)], f"{dotted_path}.interval_95")
            for training_seed in paired_seeds
        ]
        intervals = [interval for interval in intervals if interval is not None]
        counts[encoder] = {
            "including_zero": sum(lower <= 0.0 <= upper for lower, upper in intervals),
            "runs_with_an_interval": len(intervals),
        }
    return counts


def compare_runs(run_directory) -> Dict:
    """Read, check and compare the runs in ``run_directory``; RunsRefused when they cannot be compared."""
    run_directory = Path(run_directory)
    summaries, runs_without_a_summary = read_runs(run_directory)
    if not summaries:
        raise RunsRefused(f"{run_directory} holds no run directory <encoder>_seed<k> with a {SUMMARY_FILE_NAME}")
    check_each_summary_has_its_entries(summaries)
    check_each_summary_against_its_directory(summaries)
    check_code_and_rules(summaries)
    paired_seeds, left_out = pair_runs(summaries, runs_without_a_summary)
    if not paired_seeds:
        raise RunsRefused("no training seed has the runs of both encoders")
    check_pairs(summaries, paired_seeds)
    primary = paired_test(PRIMARY_ENDPOINT, summaries, paired_seeds)
    secondary = [paired_test(endpoint, summaries, paired_seeds) for endpoint in SECONDARY_ENDPOINTS]
    adjusted_p_values = holm_adjusted_p_values([test["two_sided_p_value"] for test in secondary])
    for test, adjusted_p_value in zip(secondary, adjusted_p_values):
        test["holm_adjusted_p_value"] = adjusted_p_value
    first_summary = summaries[(BASELINE_ENCODER, paired_seeds[0])]
    return {
        "format": COMPARISON_FORMAT,
        "baseline_encoder": BASELINE_ENCODER,
        "candidate_encoder": CANDIDATE_ENCODER,
        "git_commit": value_at(first_summary, "run_start.git_commit"),
        "random_seed": value_at(first_summary, "seeds.random_seed"),
        "paired_training_seeds": paired_seeds,
        "left_out_training_seeds": left_out,
        "primary": primary,
        "secondary": secondary,
        "per_rule": per_rule_counts(summaries, paired_seeds),
        "descriptive": [descriptive_row(row, summaries, paired_seeds) for row in DESCRIPTIVE_ROWS],
        "further_descriptive": [descriptive_row(row, summaries, paired_seeds) for row in FURTHER_DESCRIPTIVE_ROWS],
        "fitness_head_intervals_including_zero": intervals_including_zero(
            summaries, paired_seeds, FITNESS_HEAD_ON_HELD_OUT_RULES
        ),
    }


# --------------------------------------------------------------------------------------------------
# Text
# --------------------------------------------------------------------------------------------------
def count_text(value) -> str:
    """A count, or a median or estimate of counts, exactly: 21, 143.5, 11.25 (not 144 or 11.2)."""
    if float(value).is_integer():
        return str(int(value))
    return f"{float(value):f}".rstrip("0")


def number_text(value, kind: str) -> str:
    """Counts exactly, rates and correlations to two decimals, seconds as whole numbers; "–" for None."""
    if value is None:
        return "–"
    if kind == "count":
        return count_text(value)
    if kind == "seconds":
        return f"{value:.0f}"
    return f"{value:.2f}"


def difference_text(value, kind: str) -> str:
    """A difference with its sign: counts exactly and rates to three decimals; "0" for zero."""
    if value == 0:
        return "0"
    sign = "+" if value > 0 else "-"
    magnitude = count_text(abs(value)) if kind == "count" else f"{abs(value):.3f}"
    return sign + magnitude


def exact_decimal_text(value: Optional[float]) -> str:
    """A p-value or a confidence level as the shortest decimal that reads back as the same number, written without
    an exponent (0.0078125, 0.03125, 1); "–" for None.

    The exact test and the interval give multiples of a power of one half: a count of sign assignments divided
    by 2 ** n, where n is the number of nonzero differences for the test and the number of differences for the
    interval. Holm's adjustment multiplies such a p-value by a whole number and caps it at 1. Up to n = 15 such a
    number has at most 15 significant digits, so its shortest decimal is its exact value (a test checks this);
    the p-values of 8 pairs are multiples of 1/256.
    """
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
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def pairs_text(pair_count: int) -> str:
    return "1 pair" if pair_count == 1 else f"{pair_count} pairs"


def runs_text(run_count: int) -> str:
    return "1 run" if run_count == 1 else f"{run_count} runs"


def label_text(row: Dict) -> str:
    """The label of a row with the total of its count, or the range of totals when the runs differ in it."""
    totals = row["totals"]
    if totals is None:
        return row["label"]
    total = str(totals[0]) if len(totals) == 1 else f"{totals[0]} to {totals[-1]}"
    return row["label"].format(total=total)


def markdown_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> List[str]:
    def cell(text) -> str:
        return str(text).replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(cell(title) for title in header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines.extend("| " + " | ".join(cell(text) for text in row) + " |" for row in rows)
    return lines


def estimate_text(test: Dict) -> str:
    estimate = difference_text(test["hodges_lehmann_estimate"], test["kind"])
    if test["interval"] is None:
        return estimate
    lower, upper = (difference_text(bound, test["kind"]) for bound in test["interval"])
    return f"{estimate} [{lower}, {upper}]"


def tests_lines(comparison: Dict) -> List[str]:
    """The caption and the table of the tests of the plan, and the line on the estimate and its interval."""
    pair_count = len(comparison["paired_training_seeds"])
    achieved_confidence = comparison["primary"]["achieved_confidence"]
    lines = [
        f"Tests of the plan over {pairs_text(pair_count)} (training seeds"
        f" {seeds_text(comparison['paired_training_seeds'])}), with the difference of a pair taken as the"
        " asynchronous run minus the attention run."
    ]
    for left_out in comparison["left_out_training_seeds"]:
        lines.append(f"Left out: training seed {left_out['training_seed']} ({left_out['reason']}).")
    lines += [
        "Higher, lower and tied count the pairs in which the asynchronous run is above, below or equal to the"
        " attention run.",
        "p is the p-value of the exact two-sided Wilcoxon signed-rank test with Pratt's treatment of zeros, and the"
        " p-values of the four secondary endpoints are Holm-adjusted together.",
        # Every endpoint has the same number of pairs, so all of them have an interval or none has.
        "The plan names the estimate and its interval for the primary endpoint only"
        + (
            "."
            if achieved_confidence is None
            else "; the intervals of the secondary endpoints are not adjusted for multiplicity."
        ),
        "",
    ]
    rows = []
    for test in [comparison["primary"]] + comparison["secondary"]:
        is_primary = test is comparison["primary"]
        rows.append(
            [
                ("primary: " if is_primary else "") + label_text(test),
                str(test["higher"]),
                str(test["lower"]),
                str(test["tied"]),
                exact_decimal_text(test["two_sided_p_value"]),
                "–" if is_primary else exact_decimal_text(test["holm_adjusted_p_value"]),
                estimate_text(test),
            ]
        )
    header = ["endpoint", "higher", "lower", "tied", "p", "Holm-adjusted p", "estimate [interval]"]
    lines += markdown_table(header, rows)
    if achieved_confidence is None:
        estimate_line = (
            "The estimate is the Hodges–Lehmann estimate of the difference; with"
            f" {pairs_text(pair_count)} there is no interval at a confidence of"
            f" {comparison['primary']['requested_confidence']}."
        )
    else:
        # The interval comes from the null distribution of the signed-rank statistic without ties; the docstring of
        # update_rule_statistics.hodges_lehmann_estimate gives the two levels.
        confidence_text = exact_decimal_text(achieved_confidence)
        estimate_line = (
            "The estimate is the Hodges–Lehmann estimate of the difference; if the differences are independent draws"
            " from a distribution that is symmetric about its centre, its interval has a confidence level of"
            f" {confidence_text} with {pairs_text(pair_count)} when that distribution is continuous and of at least"
            f" {confidence_text} when it is not, as for differences of counts."
        )
    return lines + ["", estimate_line]


def descriptive_cell(description: Dict, kind: str, run_count: int) -> str:
    if description["runs"] == 0:
        return "–"
    text = (
        f"{number_text(description['median'], kind)} [{number_text(description['smallest'], kind)},"
        f" {number_text(description['largest'], kind)}]"
    )
    if description["runs"] < run_count:
        text += f" ({runs_text(description['runs'])})"
    return text


def descriptive_lines(comparison: Dict, with_pairs: bool = False, rows_key: str = "descriptive") -> List[str]:
    """The descriptive table of the rows ``comparison[rows_key]``; with ``with_pairs`` a column with the pairs in
    which the asynchronous run is higher, lower or equal."""
    run_count = len(comparison["paired_training_seeds"])
    header = [
        "measurement (median [smallest, largest] over the runs)",
        f"{BASELINE_ENCODER} ({runs_text(run_count)})",
        f"{CANDIDATE_ENCODER} ({runs_text(run_count)})",
    ]
    if with_pairs:
        header.append("pairs: asynchronous higher / lower / tied")
    rows = []
    for row in comparison[rows_key]:
        cells = [label_text(row)] + [descriptive_cell(row[encoder], row["kind"], run_count) for encoder in ENCODERS]
        if with_pairs:
            cells.append(f"{row['pairs']['higher']} / {row['pairs']['lower']} / {row['pairs']['tied']}")
        rows.append(cells)
    return markdown_table(header, rows)


def directory_name_in_the_readme(run_directory) -> str:
    """The name of ``run_directory`` in the begin marker of its block: its path from the top directory of the
    repository when it lies in the repository, whatever the working directory, otherwise the path as given."""
    run_path = Path(run_directory)
    try:
        return run_path.resolve().relative_to(REPOSITORY_DIRECTORY).as_posix()
    except ValueError:
        return run_path.as_posix()


def readme_table_begin_marker(run_directory) -> str:
    """The comment line with which the block of tables of the runs in ``run_directory`` begins in README.md."""
    return (
        f"{README_TABLE_BEGIN_MARKER_START} Generated by scripts/compare_encoders.py"
        f" {directory_name_in_the_readme(run_directory)} --readme-table; do not edit by hand. -->"
    )


def render_readme_table(comparison: Dict, run_directory) -> str:
    """The block that README.md shows for the runs in ``run_directory``, from the begin marker to the end marker."""
    lines = [readme_table_begin_marker(run_directory), ""] + tests_lines(comparison) + [""]
    lines += [
        "Descriptive table: the median over the runs of each encoder, with the smallest and the largest value in"
        " brackets; the plan tests none of its rows other than the five endpoints above.",
        "",
    ]
    lines += descriptive_lines(comparison) + ["", README_TABLE_END_MARKER]
    return "\n".join(lines)


def per_rule_lines(comparison: Dict) -> List[str]:
    header = [
        "outcome",
        "rules",
        "right at more seeds: attention / asynchronous",
        "at as many seeds",
        "right at every seed: attention / asynchronous / both",
        "right at one seed or more: attention / asynchronous",
    ]
    rows = []
    for outcome_key, counts in comparison["per_rule"].items():
        rows.append(
            [
                f"`{outcome_key}`",
                str(counts["rules"]),
                " / ".join(str(counts["rules_right_at_more_seeds"][encoder]) for encoder in ENCODERS),
                str(counts["rules_right_at_as_many_seeds"]),
                " / ".join(str(counts["rules_right_at_every_seed"][encoder]) for encoder in ENCODERS)
                + f" / {counts['rules_right_at_every_seed_with_both_encoders']}",
                " / ".join(str(counts["rules_right_at_one_seed_or_more"][encoder]) for encoder in ENCODERS),
            ]
        )
    return markdown_table(header, rows)


def values_by_seed_lines(comparison: Dict) -> List[str]:
    header = ["endpoint", "training seed", BASELINE_ENCODER, CANDIDATE_ENCODER, "difference"]
    rows = []
    for test in [comparison["primary"]] + comparison["secondary"]:
        for training_seed, baseline, candidate, difference in zip(
            test["training_seeds"], test[BASELINE_ENCODER], test[CANDIDATE_ENCODER], test["differences"]
        ):
            kind = test["kind"]
            rows.append(
                [
                    f"`{test['endpoint']}`",
                    str(training_seed),
                    count_text(baseline) if kind == "count" else f"{baseline:.3f}",
                    count_text(candidate) if kind == "count" else f"{candidate:.3f}",
                    difference_text(difference, kind),
                ]
            )
    return markdown_table(header, rows)


def render_report(comparison: Dict, run_directory) -> str:
    lines = ["# Paired comparison of the encoders of scripts/evaluate_latent_guidance.py", ""]
    lines += [
        f"Runs: {run_directory}; commit {comparison['git_commit']}; --random-seed {comparison['random_seed']}.",
        "",
        "## Tests of the plan",
        "",
    ]
    lines += tests_lines(comparison)
    lines += ["", "### Values by training seed", ""] + values_by_seed_lines(comparison)
    lines += [
        "",
        "## Per-rule outcomes (descriptive)",
        "",
        "For each rule, the number of training seeds at which each encoder got it right; rules are not"
        " replicates of an encoder.",
        "",
    ]
    lines += per_rule_lines(comparison)
    lines += [
        "",
        "## Descriptive measurements",
        "",
        "The pairs column is exploratory: the plan tests none of these rows except the endpoints above.",
        "",
    ]
    lines += descriptive_lines(comparison, with_pairs=True)
    counts_including_zero = [
        f"{encoder} {counts['including_zero']} of {counts['runs_with_an_interval']}"
        for encoder, counts in comparison["fitness_head_intervals_including_zero"].items()
    ]
    lines += [
        "",
        "## Predictions (descriptive)",
        "",
        "The table above holds the correlations on all held-out rules; this one holds those on the valid held-out"
        " rules, the width of the bootstrap interval and the ridge regression over random splits.",
        "",
    ]
    lines += descriptive_lines(comparison, with_pairs=True, rows_key="further_descriptive")
    lines += [
        "",
        "Runs whose 95% bootstrap interval of the fitness head's correlation on the held-out rules includes 0: "
        + ", ".join(counts_including_zero)
        + ".",
    ]
    return "\n".join(lines) + "\n"


def readme_table_of(readme_text: str, run_directory) -> Optional[str]:
    """The block of tables of the runs in ``run_directory``: the text from its begin marker to the end marker after
    it, both included; None when README.md holds no block of that directory. ValueError unless the begin markers
    and the end markers of all blocks alternate, beginning with a begin marker and ending with an end marker, and
    the directory has at most one block."""
    marker_pattern = re.compile(f"{re.escape(README_TABLE_BEGIN_MARKER_START)}|{re.escape(README_TABLE_END_MARKER)}")
    marker_kinds = [
        "end" if marker.group() == README_TABLE_END_MARKER else "begin"
        for marker in marker_pattern.finditer(readme_text)
    ]
    if marker_kinds != ["begin", "end"] * (len(marker_kinds) // 2):
        raise ValueError(
            "README.md must hold each block of encoder comparison tables as a begin marker followed by an end marker,"
            f" one block after the other, not the markers {', '.join(marker_kinds)}"
        )
    begin_marker = readme_table_begin_marker(run_directory)
    block_count = readme_text.count(begin_marker)
    if block_count == 0:
        return None
    if block_count > 1:
        raise ValueError(
            f"README.md holds {block_count} blocks of encoder comparison tables of"
            f" {directory_name_in_the_readme(run_directory)}, not one"
        )
    begin = readme_text.index(begin_marker)
    end = readme_text.index(README_TABLE_END_MARKER, begin)
    return readme_text[begin : end + len(README_TABLE_END_MARKER)]


# --------------------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------------------
def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_directory", help="Directory with one subdirectory <encoder>_seed<training seed> per run.")
    parser.add_argument("--output", help="Write the comparison as JSON to this file.")
    parser.add_argument(
        "--readme-table",
        action="store_true",
        help="Print only the block of tables that README.md shows for these runs.",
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
    for left_out in comparison["left_out_training_seeds"]:
        print(f"left out training seed {left_out['training_seed']}: {left_out['reason']}", file=sys.stderr)
    if parsed_arguments.output:
        output_path = Path(parsed_arguments.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(comparison, indent=1) + "\n")
    if parsed_arguments.readme_table:
        print(render_readme_table(comparison, parsed_arguments.run_directory))
    else:
        print(render_report(comparison, parsed_arguments.run_directory), end="")
    return comparison


if __name__ == "__main__":
    main()
