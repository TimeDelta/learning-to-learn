"""Combine runs of evolve_update_rules.py over task seeds: the primary analysis over runs, secondary tables and
a compact extract of the runs.

    python scripts/summarize_update_rule_runs.py artifacts/update_rules/task_seed_1?_search_seed_* \
        --expected-task-seeds 10 11 12 13 14 15 16 17 18 19 \
        --extract-output results/update_rules/runs.json --report-output update_rule_runs.md
    python scripts/summarize_update_rule_runs.py --from-extract results/update_rules/runs.json
    python scripts/summarize_update_rule_runs.py --from-extract results/update_rules/runs.json --readme-table

Each positional argument is the output directory of one run or a file in it. The script reads ``protocol.json``,
``selection.json`` and ``summary.json`` of every run. It refuses a directory in which one of them is missing and
a directory whose ``summary.json`` does not hold the other two files (files of different runs).

``--expected-task-seeds`` lists the task seeds of the analysis (give it after the run directories; given more than
once, its entries are joined). A listed task seed without a run counts as a task seed without a rule in every
claim, family and secondary row, and the number of task seeds of the analysis (in the tables of the primary
analysis, in the sentence on the smallest p-values and in the README caption) is the number listed; the Runs line
of the report counts the task seeds with a run. Without the option the task seeds of the analysis are those of the
runs.

Which runs are refused
----------------------

* With ``--expected-task-seeds``, a run whose task seed is not listed: one line names its directory and its task
  seed. A list is refused too when it lists no task seed, an entry twice or an entry that is no task seed: a task
  seed is an integer from 0 to ``evolve_update_rules.LARGEST_TASK_SEED``, the range that a run accepts.
* Exact duplicates: two runs with the same task seed, search seed, arguments that define the protocol and code
  version are one run listed twice.
* Runs whose primary analysis differs (``protocol["primary_analysis"]`` without the entries that only say
  whether the run could make it): their claims are about different quantities.
* Unless ``--allow-differing-arguments`` is given, runs whose arguments that define the protocol differ: every
  argument except those of ``ARGUMENTS_THAT_DO_NOT_DEFINE_THE_PROTOCOL``.
* Unless ``--allow-differing-code`` is given, runs whose code version differs and runs whose code changed while
  they ran. The code version is the SHA-256 of every source file that the run loaded and of its NEAT config, the
  versions of the libraries of ``LIBRARY_NAMES`` and the entries of the environment record that can change a
  score (``ENVIRONMENT_ENTRIES_COMPARED``: the neat-python commit, the CPU capability of torch, the BLAS, LAPACK,
  MKL and MKL-DNN of torch, the BLAS of NumPy, the environment variables that choose instruction sets and the
  instruction-set flags of the processor). ``--allow-differing-processors`` leaves the entries that only another
  processor changes (``PROCESSOR_ENTRIES``: the CPU capability of torch and the instruction-set flags of the
  processor) out of the code version and lists them; every other entry is still compared. Commits, changed
  tracked files, the platform, the model name of the processor and the environment variables that set thread
  counts (``ENVIRONMENT_ENTRIES_LISTED``) are listed in the report but not compared: two commits with the same
  source files run the same code, the model name of a processor adds nothing to its instruction-set flags and the
  thread counts are not known to change a score.

When a flag allows a difference, the report lists every differing entry with its values and the runs that have
each value.

Primary analysis over runs
--------------------------

The rule is the one of ``evolve_update_rules.COMBINING_RUNS``, which every run writes to ``protocol.json``; the
report says so when the runs wrote another text. Candidate, comparators, horizon, families, score field and
level are those of ``protocol["primary_analysis"]``.

1. The number of a run for a claim and a training family is the Hodges-Lehmann estimate of the run's own
   primary comparison (``summary["primary_analysis"]``): candidate minus comparator, so a number below zero
   means that the run's Hodges-Lehmann estimate (the pseudo-median of its differences) is below zero, which
   does not say that the candidate is lower on most problems. The comparator "best tuned seed" is the rule that
   the run resolved and wrote to ``selection.json`` before any held-out problem was scored; the script chooses
   nothing. A run has no number, and counts as without a rule, when it has no primary analysis (no ``evolved``
   rule), when the claim is not available (its comparator was not run) or when no candidate of the structure
   search was valid on the selection problems: such a run reports a failed selection, not a difference.
2. The unit is the task seed. The value of a task seed is the mean of the numbers of its runs; a task seed with
   a run without a number is without a rule, and so is a task seed that ``--expected-task-seeds`` lists and no
   run has.
3. For each claim and family: the median of the values over the task seeds that have one, with the two-sided
   interval between two order statistics and the confidence level it reaches
   (``update_rule_statistics.median_with_order_statistic_interval`` at ``DEFAULT_CONFIDENCE``; at 0.95 there is
   no interval below 6 task seeds); the numbers of task seeds whose value is below zero (lower), above zero
   (higher) or exactly zero (equal: a tie) and of task seeds without a rule, out of all task seeds; and the
   one-sided exact sign test that the candidate is lower, in which a task seed that is equal or without a rule
   counts as higher. Every task seed that is not below zero counts against the claim, so the test is the exact
   one-sided binomial test over all task seeds that the value of a task seed is below zero with a probability
   above one half: is the candidate lower in most task seeds? ``update_rule_statistics.exact_sign_test``
   leaves zero differences out, so the script passes an equal task seed to it as a positive difference.
4. The p-value of a claim is the largest of its per-family p-values (intersection-union). The p-values of the
   two claims are adjusted for each other by Holm's method; a claim holds when its adjusted p-value is at most
   the level. With N task seeds (with ``--expected-task-seeds``, the number listed) the sign test cannot go below
   2^-N and the adjusted p-value of a claim not below 2^(1-N), so at level 0.05 a claim can hold only with 6
   task seeds or more. When only k of the N listed task seeds have a run, the others count against every claim
   and the sign test cannot go below P(Bin(N, 1/2) >= k) (``smallest_p_values_with_the_runs``). The report gives
   these bounds and says when no claim can hold with the runs.

Beside the estimates the report gives the failure counts of the held-out problems behind them, summed over the
runs whose number enters the value of a task seed (a run with a number, of a task seed with a value): the
problems on which candidate and comparator diverged or ended above their initial validation loss and the two
discordant counts of the latter. The table of the runs says of a run with a number whose task seed is without a
rule that its number is not used, and names the runs of that task seed without a number.

Secondary comparisons
---------------------

The tables of ``SECONDARY_TABLES`` are computed as in steps 1 to 3 from the paired tests that every run stored.
Four of them hold the two primary comparisons: at the long horizon, in the score fields of the two other
selection objectives, on the held-out families with the rules as selected and on the held-out families with
retuned update scales. The fifth compares the ``constants_only`` rule with the best tuned seed. Each table is
one family for Holm's adjustment over its rows; nothing is adjusted across tables. A row rests on the runs that
define it and, with ``--expected-task-seeds``, on the listed task seeds without a run, which are without a rule in
every row; a listed task seed whose runs do not define a row is no task seed of that row (runs define different
rows only when ``--allow-differing-arguments`` or ``--allow-differing-code`` lets them differ). The number of runs
in which one of the two rules of a row was not valid before held-out scoring in the family of the row is given
beside it. Such a test is still used here, also where its run reports it separately
(``tests_reported_separately``, at the long horizon).

Extract and README table
------------------------

``--extract-output`` writes the runs as compact records (``extract_run``) and the analysis computed from them.
The file is meant to be committed (``COMMITTED_EXTRACT_PATH``), so it holds no path: the arguments
``output_directory_name`` and ``config_file_name`` are left out and the untracked files of a checkout are given
by their number only. It stores the list of ``--expected-task-seeds`` under ``expected_task_seeds`` (null when
the option was not given). ``--from-extract`` reads such a file, applies the refusals again with the flags and
the list stored in it, computes the analysis from its runs and refuses the file when the stored analysis
differs. With ``--from-extract``, ``--expected-task-seeds`` is accepted only when it lists the stored task seeds.
``render_readme_table`` renders the tables of the primary analysis that README.md shows between
``README_TABLE_BEGIN_MARKER`` and ``README_TABLE_END_MARKER``; ``--readme-table`` prints them, and a test checks
that README.md holds the tables rendered from the committed extract.
"""

from __future__ import annotations

import argparse
import collections.abc
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPOSITORY_DIRECTORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_DIRECTORY))

import evolve_update_rules  # noqa: E402
from update_rule_statistics import (  # noqa: E402
    DEFAULT_CONFIDENCE,
    exact_sign_test,
    holm_adjusted_p_values,
    intersection_union_p_value,
    median_with_order_statistic_interval,
)

RUN_FILE_NAMES_READ = (
    evolve_update_rules.PROTOCOL_FILE_NAME,
    evolve_update_rules.SELECTION_FILE_NAME,
    evolve_update_rules.SUMMARY_FILE_NAME,
)
BEST_TUNED_SEED = evolve_update_rules.BEST_TUNED_SEED
CONTROL_RULE = evolve_update_rules.CONTROL_RULE
# version 2: an equal task seed counts as higher in the sign test, and the extract stores expected_task_seeds
# version 3: the failure counts beside the estimates sum only the runs whose number enters the value of a task
# seed, and a run stores the entries of its environment record of ENVIRONMENT_ENTRIES_COMPARED and
# ENVIRONMENT_ENTRIES_LISTED
# version 4: allowed_differences stores whether --allow-differing-processors was given (processors)
EXTRACT_FORMAT = "extract of scripts/summarize_update_rule_runs.py, version 4"
COMMITTED_EXTRACT_PATH = "results/update_rules/runs.json"
README_TABLE_BEGIN_MARKER = (
    "<!-- update-rule results table: begin. Generated by scripts/summarize_update_rule_runs.py --from-extract"
    " results/update_rules/runs.json --readme-table; do not edit by hand. -->"
)
README_TABLE_END_MARKER = "<!-- update-rule results table: end -->"

# argument -> why runs that differ in it still follow one protocol
ARGUMENTS_THAT_DO_NOT_DEFINE_THE_PROTOCOL = {
    "task_seed": "the unit of the analysis",
    "search_seed": "runs that share a task seed are averaged",
    "random_seed": "only the default of the task seed and of the search seed, which are recorded themselves",
    "generations": "only the default of rules_per_search, which is compared",
    "workers": "the number of processes that score rules; it does not change a result",
    "overwrite_output_dir": "whether the files of an earlier run were removed first",
    "output_directory_name": "the name of the output directory",
    "config_file_name": "the name of the NEAT config; its SHA-256 is part of the code version",
}
ARGUMENTS_LEFT_OUT_OF_THE_EXTRACT = ("output_directory_name", "config_file_name")
LIBRARY_NAMES = ("python", "torch", "numpy", "scipy", "neat_python")
# Entries of protocol["environment"] that can change a score and are compared like the library versions: the commit
# of neat-python, the instruction sets that torch, MKL, oneDNN, NumPy and its OpenBLAS use and the builds of their
# BLAS.
ENVIRONMENT_ENTRIES_COMPARED = (
    "neat_python_commit",
    "torch_cpu_capability",
    "torch_blas_info",
    "torch_lapack_info",
    "torch_mkl_version",
    "torch_mkldnn_version",
    "numpy_blas_name",
    "numpy_blas_version",
    "instruction_set_variables",
    "cpu_instruction_set_flags",
)
# Entries of ENVIRONMENT_ENTRIES_COMPARED that only another processor changes: --allow-differing-processors leaves them
# out of the code version and lists them with ENVIRONMENT_ENTRIES_LISTED.
PROCESSOR_ENTRIES = ("torch_cpu_capability", "cpu_instruction_set_flags")
# Entries of protocol["environment"] that are listed with the platform: the model name of a processor adds nothing to
# its instruction-set flags, and the thread counts of OpenMP, MKL and OpenBLAS are not known to change a score (torch
# scores rules and draws problems with one thread, and the problems of all five families drawn with one and with four
# threads had the same digests).
ENVIRONMENT_ENTRIES_LISTED = ("cpu_model", "thread_count_variables")
# entries of protocol["primary_analysis"] that say whether a run could make the analysis, not what it is
SPECIFICATION_ENTRIES_ABOUT_THE_RUN = ("candidate_is_run", "reason_without_candidate")
CLAIM_ENTRIES_ABOUT_THE_RUN = ("comparator_is_run",)

# table name -> what the table compares
SECONDARY_TABLES = {
    "long_horizon": "the two primary comparisons at the long horizon on the held-out problems of the training families",
    "other_score_fields": (
        "the two primary comparisons at the training horizon on the training families, in the score fields of the"
        " two other selection objectives"
    ),
    "held_out_families_as_selected": "the two primary comparisons on the held-out families, the rules as selected",
    "held_out_families_update_scale_retuned": (
        "the two primary comparisons on the held-out families after the update scale of every rule was retuned on"
        " the retuning problems of the family"
    ),
    "constants_only_against_the_best_tuned_seed": (
        "the constants_only rule against the best tuned seed at the training horizon on the training families"
    ),
}
SECONDARY_ROW_KEYS = ("table", "candidate", "comparator_role", "horizon_steps", "family", "score_field")

# entries of one paired test that the summary keeps, under the names of the primary analysis of a run
PAIRED_TEST_KEYS = (
    "problem_count",
    "one_sided_p_candidate_lower",
    "candidate_lower_on_problems",
    "candidate_higher_on_problems",
    "candidate_equal_on_problems",
    "discordant_count_candidate_ends_above_initial",
    "discordant_count_comparator_ends_above_initial",
)
FAILURE_COUNT_KEYS = (
    "problem_count",
    "candidate_diverged_problem_count",
    "candidate_problem_count_ending_above_initial_validation_loss",
    "comparator_diverged_problem_count",
    "comparator_problem_count_ending_above_initial_validation_loss",
    "discordant_count_candidate_ends_above_initial",
    "discordant_count_comparator_ends_above_initial",
)


class RunsRefused(ValueError):
    """The runs cannot be combined; the message says why."""


def failed_selection_reason(candidate: str) -> str:
    return f"no candidate of the {candidate} search was valid on the selection problems: a failed selection"


def join_words(words: Sequence) -> str:
    """``a``, ``a and b``, ``a, b and c``."""
    words = [str(word) for word in words]
    if len(words) <= 1:
        return "".join(words)
    return ", ".join(words[:-1]) + " and " + words[-1]


def describe_run(run: Dict) -> str:
    return f"task seed {run['task_seed']} (search seed {run['search_seed']})"


def counted(count: int, singular: str) -> str:
    """``count`` followed by ``singular``, with an s after it unless ``count`` is 1: 1 run, 2 runs."""
    return f"{count} {singular if count == 1 else singular + 's'}"


def _json_text(value) -> str:
    return json.dumps(value, default=repr)


def checked_expected_task_seeds(expected_task_seeds, source: str = "--expected-task-seeds") -> Optional[List[int]]:
    """The task seeds that ``expected_task_seeds`` lists, in increasing order, or None for None (the option was not
    given). ``source`` names the list in the messages (for a list stored in an extract, the key and the file).

    Raises ``RunsRefused`` for a value that is not a list, for a list without an entry, for an entry that is not an
    integer (a boolean included), for an entry outside 0 to ``evolve_update_rules.LARGEST_TASK_SEED`` (the task
    seeds that a run accepts) and for an entry listed twice."""
    if expected_task_seeds is None:
        return None
    if isinstance(expected_task_seeds, (str, bytes)) or not isinstance(expected_task_seeds, collections.abc.Sequence):
        raise RunsRefused(f"{source} is {_json_text(expected_task_seeds)}, not a list of task seeds")
    expected_task_seeds = list(expected_task_seeds)
    if not expected_task_seeds:
        raise RunsRefused(f"{source} lists no task seed")
    # type(True) is bool, a subclass of int
    entries_that_are_not_integers = [entry for entry in expected_task_seeds if type(entry) is not int]
    if entries_that_are_not_integers:
        raise RunsRefused(
            f"{source} lists {join_words([_json_text(entry) for entry in entries_that_are_not_integers])}, which"
            f" {'is not an integer' if len(entries_that_are_not_integers) == 1 else 'are not integers'}"
        )
    largest_task_seed = evolve_update_rules.LARGEST_TASK_SEED
    task_seeds_out_of_range = sorted(
        {task_seed for task_seed in expected_task_seeds if not 0 <= task_seed <= largest_task_seed}
    )
    if task_seeds_out_of_range:
        raise RunsRefused(
            f"{source} lists {join_words(task_seeds_out_of_range)}: a task seed lies between 0 and"
            f" {largest_task_seed} (evolve_update_rules.LARGEST_TASK_SEED)"
        )
    task_seeds_listed_twice = sorted(
        {task_seed for task_seed in expected_task_seeds if expected_task_seeds.count(task_seed) > 1}
    )
    if task_seeds_listed_twice:
        raise RunsRefused(f"{source} lists {join_words(task_seeds_listed_twice)} more than once")
    return sorted(expected_task_seeds)


# --------------------------------------------------------------------------------------------------
# Reading the files of a run
# --------------------------------------------------------------------------------------------------
def run_directory_of(path) -> Path:
    """The run directory that ``path`` names: the path itself, or its parent for one of the files read."""
    path = Path(path)
    return path.parent if path.name in RUN_FILE_NAMES_READ else path


def _refuse_constant(constant: str):
    raise ValueError(f"the file holds {constant}, which is not standard JSON")


def read_json(path) -> Dict:
    """Read a JSON file; a file that is not standard JSON is refused, NaN and infinities included (the run files
    write a missing number as null)."""
    with open(path) as handle:
        try:
            return json.load(handle, parse_constant=_refuse_constant)
        except ValueError as error:
            raise RunsRefused(f"{path}: {error}") from error


def read_run(path) -> Tuple[Dict, Dict, Dict]:
    """``protocol.json``, ``selection.json`` and ``summary.json`` of the run that ``path`` names, checked to
    come from one run."""
    directory = run_directory_of(path)
    missing_file_names = [name for name in RUN_FILE_NAMES_READ if not (directory / name).is_file()]
    if missing_file_names:
        raise RunsRefused(
            f"{directory} holds no {' and no '.join(missing_file_names)}: it is not the directory of a finished run"
        )
    protocol, selection, summary = (read_json(directory / name) for name in RUN_FILE_NAMES_READ)
    if summary.get("protocol") != protocol or summary.get("selection") != selection:
        raise RunsRefused(
            f"{directory}: summary.json does not hold the protocol.json and the selection.json of the directory, so"
            " the files come from different runs"
        )
    return protocol, selection, summary


# --------------------------------------------------------------------------------------------------
# The compact record of a run
# --------------------------------------------------------------------------------------------------
def _numbers_of_test(test: Dict) -> Dict:
    """A test of ``comparison["tests"]`` under the names of ``summary["primary_analysis"]``."""
    return {
        "problem_count": test["problems"],
        "one_sided_p_candidate_lower": test["signed_rank_test"]["one_sided_p_candidate_lower"],
        "hodges_lehmann": test["hodges_lehmann"],
        "candidate_lower_on_problems": test["candidate_lower_on_problems"],
        "candidate_higher_on_problems": test["candidate_higher_on_problems"],
        "candidate_equal_on_problems": test["candidate_equal_on_problems"],
        "discordant_count_candidate_ends_above_initial": test["discordant_count_candidate_ends_above_initial"],
        "discordant_count_comparator_ends_above_initial": test["discordant_count_other_ends_above_initial"],
    }


def _paired_record(comparison: Dict, candidate: str, comparator: str, family: str, numbers: Dict) -> Dict:
    """The numbers of one paired test and the failure counts of its two rules in the family.

    ``<role>_valid_before_held_out_scoring`` is the mark of the rule in the family (null where the check
    before held-out scoring did not cover the family); runs that mark rules only as a whole give that mark."""
    record = {key: numbers[key] for key in PAIRED_TEST_KEYS}
    record["hodges_lehmann_estimate"] = numbers["hodges_lehmann"]["estimate"]
    for role, rule in (("candidate", candidate), ("comparator", comparator)):
        rule_row = comparison["rules"].get(rule, {})
        family_row = rule_row.get("by_family", {}).get(family, {})
        record[f"{role}_diverged_problem_count"] = family_row.get("diverged_problem_count")
        record[f"{role}_problem_count_ending_above_initial_validation_loss"] = family_row.get(
            "problem_count_ending_above_initial_validation_loss"
        )
        record[f"{role}_valid_before_held_out_scoring"] = family_row.get(
            "valid_before_held_out_scoring", rule_row.get("valid_before_held_out_scoring")
        )
    return record


def stored_test(comparison: Dict, candidate: str, family: str, score_field: str, comparator: str) -> Optional[Dict]:
    """The stored test of candidate against comparator, among the tests of the comparison or among those that
    the run reports separately (a rule not valid in the check before held-out scoring); None without one."""
    for key in ("tests", "tests_reported_separately"):
        test = comparison.get(key, {}).get(candidate, {}).get(family, {}).get(score_field, {}).get(comparator)
        if test is not None:
            return test
    return None


def _primary_analysis_of_run(protocol: Dict, summary: Dict) -> Dict:
    specification = protocol["primary_analysis"]
    result = summary["primary_analysis"]
    comparison = summary["comparison"].get(specification["comparison"])
    primary = {
        "available": bool(result["available"]),
        "reason": result["reason"],
        "candidate_valid_on_selection_problems": result.get("candidate_valid_on_selection_problems"),
        "claims": {},
    }
    for claim_specification in specification["claims"]:
        claim_result = result["claims"].get(claim_specification["name"], {})
        claim = {
            "comparator": claim_result.get("comparator"),
            "available": bool(claim_result.get("available", False)),
            "reason": claim_result.get("reason", result["reason"]),
            "comparator_valid_on_selection_problems": claim_result.get("comparator_valid_on_selection_problems"),
            "by_family": None,
            "intersection_union_p_value": claim_result.get("intersection_union_p_value"),
            "holm_adjusted_p_value": claim_result.get("holm_adjusted_p_value"),
            "holds_at_level": claim_result.get("holds_at_level"),
        }
        if claim["available"]:
            claim["by_family"] = {
                family: _paired_record(
                    comparison, specification["candidate"], claim_result["comparator"], family, family_result
                )
                for family, family_result in claim_result["by_family"].items()
            }
        primary["claims"][claim_specification["name"]] = claim
    return primary


def _secondary_row(
    table: str,
    comparison: Dict,
    horizon_steps: int,
    family: str,
    score_field: str,
    candidate: str,
    comparator_role: str,
    comparator: str,
    selection: Dict,
) -> Dict:
    candidate_record = selection["methods"].get(candidate)
    test = stored_test(comparison, candidate, family, score_field, comparator)
    record = None if test is None else _paired_record(comparison, candidate, comparator, family, _numbers_of_test(test))
    return {
        "table": table,
        "candidate": candidate,
        "comparator_role": comparator_role,
        "comparator": comparator,
        "horizon_steps": horizon_steps,
        "family": family,
        "score_field": score_field,
        "candidate_valid_on_selection_problems": (
            None if candidate_record is None else not candidate_record["no_candidate_valid"]
        ),
        "hodges_lehmann_estimate": None if record is None else record["hodges_lehmann_estimate"],
        "problem_count": None if record is None else record["problem_count"],
        "a_rule_not_valid_before_held_out_scoring": (
            None
            if record is None
            else record["candidate_valid_before_held_out_scoring"] is False
            or record["comparator_valid_before_held_out_scoring"] is False
        ),
    }


def _secondary_rows_of_run(protocol: Dict, selection: Dict, summary: Dict) -> List[Dict]:
    """One row for every secondary comparison that the run defines; see ``SECONDARY_TABLES``."""
    specification = protocol["primary_analysis"]
    candidate = specification["candidate"]
    primary_score_field = specification["score_field"]
    training_horizon = specification["horizon_steps"]
    long_horizon = protocol["arguments"]["long_horizon_steps"]
    horizons = sorted({training_horizon, long_horizon})
    # a comparator other than the best tuned seed is named by its role itself
    comparator_by_role = {BEST_TUNED_SEED: selection["best_tuned_seed"]["rule"]}
    other_score_fields = [
        field_name
        for field_name in (
            evolve_update_rules.SCORE_FIELD_BY_SELECTION_OBJECTIVE[objective]
            for objective in evolve_update_rules.SELECTION_OBJECTIVES
        )
        if field_name != primary_score_field
    ]
    comparisons = summary["comparison"]
    retuned_comparisons = summary["comparison_update_scale_retuned"]
    rows: List[Dict] = []

    def add_row(table, comparison, horizon_steps, family, score_field, row_candidate, comparator_role):
        rows.append(
            _secondary_row(
                table,
                comparison,
                horizon_steps,
                family,
                score_field,
                row_candidate,
                comparator_role,
                comparator_by_role.get(comparator_role, comparator_role),
                selection,
            )
        )

    for comparator_role in (claim["comparator"] for claim in specification["claims"]):
        for family in specification["families"]:
            if long_horizon != training_horizon:
                add_row(
                    "long_horizon",
                    comparisons[f"held_out_{long_horizon}_steps"],
                    long_horizon,
                    family,
                    primary_score_field,
                    candidate,
                    comparator_role,
                )
            for score_field in other_score_fields:
                add_row(
                    "other_score_fields",
                    comparisons[specification["comparison"]],
                    training_horizon,
                    family,
                    score_field,
                    candidate,
                    comparator_role,
                )
        for family in protocol["arguments"]["held_out_families"]:
            for horizon_steps in horizons:
                add_row(
                    "held_out_families_as_selected",
                    comparisons[f"held_out_{horizon_steps}_steps"],
                    horizon_steps,
                    family,
                    primary_score_field,
                    candidate,
                    comparator_role,
                )
            if family not in retuned_comparisons:
                continue
            for horizon_steps in horizons:
                add_row(
                    "held_out_families_update_scale_retuned",
                    retuned_comparisons[family][f"held_out_{horizon_steps}_steps"],
                    horizon_steps,
                    family,
                    primary_score_field,
                    candidate,
                    comparator_role,
                )
    for family in specification["families"]:
        add_row(
            "constants_only_against_the_best_tuned_seed",
            comparisons[specification["comparison"]],
            training_horizon,
            family,
            primary_score_field,
            CONTROL_RULE,
            BEST_TUNED_SEED,
        )
    return rows


def extract_run(protocol: Dict, selection: Dict, summary: Dict) -> Dict:
    """The record of one run that the analysis and the report are made from; it holds no path."""
    code = protocol["code"]
    best_tuned_seed = selection["best_tuned_seed"]
    long_horizon_check = selection["long_horizon_check"]
    return {
        "task_seed": protocol["task_seed"],
        "search_seed": protocol["search_seed"],
        "arguments": {
            name: value
            for name, value in protocol["arguments"].items()
            if name not in ARGUMENTS_LEFT_OUT_OF_THE_EXTRACT
        },
        "code": {
            "git_commit": code["git_commit"],
            "git_changed_tracked_files": list(code["git_changed_tracked_files"]),
            "git_untracked_file_count": len(code["git_untracked_files"]),
            "source_file_sha256": dict(code["source_file_sha256"]),
            "config_file_sha256": code["config_file_sha256"],
            "library_versions": {name: protocol["environment"][name] for name in LIBRARY_NAMES},
            # A run made before these entries were recorded has None for each.
            "environment": {name: protocol["environment"].get(name) for name in ENVIRONMENT_ENTRIES_COMPARED},
            "changed_during_run": bool(summary["code_changed_during_run"]),
            "differences_during_run": list(summary["code_differences"]),
        },
        "platform": protocol["environment"]["platform"],
        "environment_listed": {name: protocol["environment"].get(name) for name in ENVIRONMENT_ENTRIES_LISTED},
        "primary_analysis": protocol["primary_analysis"],
        "combining_runs": protocol["combining_runs"],
        "selection": {
            "selection_problem_set": selection["selection_problem_set"],
            "best_tuned_seed": best_tuned_seed["rule"],
            "best_tuned_seed_valid_on_selection_problems": best_tuned_seed["valid_on_selection_problems"],
            "tuned_seed_rule_count": len(best_tuned_seed["rules_considered"]),
            "rules_without_a_candidate_valid_on_selection_problems": [
                name for name, record in selection["methods"].items() if record["no_candidate_valid"]
            ],
            "rules_not_valid_at_the_long_horizon": (
                None if long_horizon_check is None else list(long_horizon_check["rules_not_valid"])
            ),
        },
        "evolutions": {
            name: {
                key: record.get(key)
                for key in (
                    "rule",
                    "rule_is_structurally_new",
                    "rule_complexity",
                    "rules_run",
                    "rule_budget",
                    "budget_reached",
                )
            }
            for name, record in summary["evolutions"].items()
        },
        "primary": _primary_analysis_of_run(protocol, summary),
        "secondary_rows": _secondary_rows_of_run(protocol, selection, summary),
    }


# --------------------------------------------------------------------------------------------------
# Refusals
# --------------------------------------------------------------------------------------------------
def _primary_analysis_entries(run: Dict) -> Dict:
    specification = run["primary_analysis"]
    entries = {
        f"primary_analysis {key}": value
        for key, value in specification.items()
        if key not in SPECIFICATION_ENTRIES_ABOUT_THE_RUN and key != "claims"
    }
    entries["primary_analysis claims"] = [
        {key: value for key, value in claim.items() if key not in CLAIM_ENTRIES_ABOUT_THE_RUN}
        for claim in specification["claims"]
    ]
    return entries


def _defining_arguments(run: Dict) -> Dict:
    return {
        name: value for name, value in run["arguments"].items() if name not in ARGUMENTS_THAT_DO_NOT_DEFINE_THE_PROTOCOL
    }


def _environment_entries(environment: Dict) -> Dict:
    """The entries of a part of the environment record, with one entry for each environment variable."""
    entries = {}
    for name, value in environment.items():
        if name.endswith("_variables"):
            entries.update({f"environment variable {variable}": text for variable, text in (value or {}).items()})
        else:
            entries[name] = value
    return entries


def _code_version_entries(run: Dict, allow_differing_processors: bool = False) -> Dict:
    """The entries of the code version of a run; with ``allow_differing_processors`` without PROCESSOR_ENTRIES."""
    code = run["code"]
    entries = {"SHA-256 of the NEAT config": code["config_file_sha256"]}
    entries.update({f"SHA-256 of {path}": digest for path, digest in sorted(code["source_file_sha256"].items())})
    entries.update({f"{library} version": version for library, version in code["library_versions"].items()})
    left_out = PROCESSOR_ENTRIES if allow_differing_processors else ()
    entries.update(
        _environment_entries({name: value for name, value in code["environment"].items() if name not in left_out})
    )
    return entries


def _entries_listed_only(run: Dict, allow_differing_processors: bool = False) -> Dict:
    """The entries of a run that are listed but not compared; with ``allow_differing_processors`` PROCESSOR_ENTRIES
    among them."""
    code = run["code"]
    listed = {name: code["environment"].get(name) for name in PROCESSOR_ENTRIES} if allow_differing_processors else {}
    return {
        "git commit": code["git_commit"],
        "changed tracked files": code["git_changed_tracked_files"],
        "untracked files": code["git_untracked_file_count"],
        "platform": run["platform"],
        **_environment_entries({**listed, **run["environment_listed"]}),
    }


def differing_entries(entries_of_runs: Sequence[Dict], run_labels: Sequence[str]) -> List[Dict]:
    """The entries whose values are not the same in every run, each with its values and the runs that have
    each value; an entry that a run lacks has the value None there."""
    names: List[str] = []
    for entries in entries_of_runs:
        names.extend(name for name in entries if name not in names)
    differences = []
    for name in names:
        labels_by_value: Dict[str, List[str]] = {}
        for entries, label in zip(entries_of_runs, run_labels):
            labels_by_value.setdefault(json.dumps(entries.get(name), sort_keys=True), []).append(label)
        if len(labels_by_value) > 1:
            differences.append(
                {
                    "entry": name,
                    "values": [
                        {"value": json.loads(value_text), "runs": labels}
                        for value_text, labels in labels_by_value.items()
                    ],
                }
            )
    return differences


def describe_differences(differences: Sequence[Dict]) -> List[str]:
    """One line for every differing entry: ``entry: value in runs; value in runs``."""
    return [
        f"{difference['entry']}: "
        + "; ".join(f"{json.dumps(value['value'])} in {join_words(value['runs'])}" for value in difference["values"])
        for difference in differences
    ]


def check_runs(
    runs: Sequence[Dict],
    allow_differing_arguments: bool = False,
    allow_differing_code: bool = False,
    run_labels: Optional[Sequence[str]] = None,
    expected_task_seeds: Optional[Sequence[int]] = None,
    allow_differing_processors: bool = False,
) -> Dict:
    """Raise ``RunsRefused`` for runs that cannot be combined (see the module docstring); return the
    differences between the runs that the flags allowed and those that are only listed.

    ``run_labels`` name the runs in the messages (default: their seeds); the returned differences always name
    the runs by their seeds, so that they can be stored in an extract. ``expected_task_seeds`` is the list of
    ``--expected-task-seeds`` (None without the option); a run whose task seed it does not list is refused.
    ``allow_differing_processors`` leaves PROCESSOR_ENTRIES out of the code version and lists them.
    """
    if not runs:
        raise RunsRefused("no run was given")
    seed_labels = [describe_run(run) for run in runs]
    run_labels = seed_labels if run_labels is None else list(run_labels)
    expected_task_seeds = checked_expected_task_seeds(expected_task_seeds)
    if expected_task_seeds is not None:
        lines_of_runs_not_listed = [
            f"{label} is refused: its task seed is not listed by --expected-task-seeds"
            f" ({join_words(expected_task_seeds)})"
            for run, label in zip(runs, run_labels)
            if run["task_seed"] not in expected_task_seeds
        ]
        if lines_of_runs_not_listed:
            raise RunsRefused("\n".join(lines_of_runs_not_listed))
    code_version_entries = [_code_version_entries(run, allow_differing_processors) for run in runs]
    label_by_identity: Dict[str, str] = {}
    for run, label, code_version in zip(runs, run_labels, code_version_entries):
        identity = json.dumps(
            [run["task_seed"], run["search_seed"], _defining_arguments(run), code_version], sort_keys=True
        )
        if identity in label_by_identity:
            raise RunsRefused(
                f"{label_by_identity[identity]} and {label} are one run listed twice: the same task seed and search"
                " seed, the same arguments that define the protocol and the same code version"
            )
        label_by_identity[identity] = label
    endpoint_differences = differing_entries([_primary_analysis_entries(run) for run in runs], run_labels)
    if endpoint_differences:
        raise RunsRefused(
            "the runs have different primary analyses, so their claims are about different quantities:\n"
            + "\n".join(describe_differences(endpoint_differences))
        )
    argument_differences = differing_entries([_defining_arguments(run) for run in runs], run_labels)
    if argument_differences and not allow_differing_arguments:
        raise RunsRefused(
            "the runs differ in arguments that define the protocol (--allow-differing-arguments allows it):\n"
            + "\n".join(describe_differences(argument_differences))
        )
    code_differences = differing_entries(code_version_entries, run_labels)
    runs_whose_code_changed = [label for run, label in zip(runs, run_labels) if run["code"]["changed_during_run"]]
    if (code_differences or runs_whose_code_changed) and not allow_differing_code:
        lines = describe_differences(code_differences)
        if runs_whose_code_changed:
            lines.append(f"the code changed while these runs ran: {join_words(runs_whose_code_changed)}")
        raise RunsRefused(
            "the runs differ in their code version (--allow-differing-code allows it):\n" + "\n".join(lines)
        )
    return {
        "arguments": differing_entries([_defining_arguments(run) for run in runs], seed_labels),
        "code": differing_entries(code_version_entries, seed_labels),
        "runs_whose_code_changed_during_the_run": [
            label for run, label in zip(runs, seed_labels) if run["code"]["changed_during_run"]
        ],
        "listed_only": differing_entries(
            [_entries_listed_only(run, allow_differing_processors) for run in runs], seed_labels
        ),
    }


# --------------------------------------------------------------------------------------------------
# Statistics over task seeds
# --------------------------------------------------------------------------------------------------
def primary_number_of_run(run: Dict, claim_name: str, family: str) -> Tuple[Optional[float], Optional[str]]:
    """The number of a run for a claim and a family, or None and the reason why the run is without a rule."""
    primary = run["primary"]
    if not primary["available"]:
        return None, primary["reason"]
    if primary["candidate_valid_on_selection_problems"] is False:
        return None, failed_selection_reason(run["primary_analysis"]["candidate"])
    claim = primary["claims"][claim_name]
    if not claim["available"]:
        return None, claim["reason"]
    return claim["by_family"][family]["hodges_lehmann_estimate"], None


def secondary_number_of_row(row: Dict) -> Tuple[Optional[float], Optional[str]]:
    """The number of a run in a secondary row, or None and the reason why the run is without a rule there."""
    if row["candidate_valid_on_selection_problems"] is None:
        return None, f"the run has no {row['candidate']} rule"
    if row["candidate_valid_on_selection_problems"] is False:
        return None, failed_selection_reason(row["candidate"])
    if row["hodges_lehmann_estimate"] is None:
        return None, f"no test of {row['candidate']} against {row['comparator']}"
    return row["hodges_lehmann_estimate"], None


def values_by_task_seed(numbers_of_runs: Sequence[Tuple[int, Optional[float]]]) -> Dict[int, Optional[float]]:
    """The value of every task seed: the mean of the numbers of its runs, or None (without a rule) when one of
    its runs has no number. ``numbers_of_runs`` holds (task seed, number) for every run; a task seed that
    ``--expected-task-seeds`` lists and no run has enters with the number None (``task_seeds_without_a_run``)."""
    numbers_by_task_seed: Dict[int, List[Optional[float]]] = {}
    for task_seed, number in numbers_of_runs:
        numbers_by_task_seed.setdefault(task_seed, []).append(number)
    return {
        task_seed: None if any(number is None for number in numbers) else math.fsum(numbers) / len(numbers)
        for task_seed, numbers in sorted(numbers_by_task_seed.items())
    }


def task_seeds_without_a_run(runs: Sequence[Dict], expected_task_seeds: Optional[Sequence[int]]) -> List[int]:
    """The task seeds that ``expected_task_seeds`` lists and no run has; empty without the option."""
    task_seeds_with_a_run = {run["task_seed"] for run in runs}
    return [task_seed for task_seed in expected_task_seeds or () if task_seed not in task_seeds_with_a_run]


def statistics_over_task_seeds(
    task_seed_values: Dict[int, Optional[float]], run_count: int, confidence: float = DEFAULT_CONFIDENCE
) -> Dict:
    """Median, interval, counts and one-sided sign test (candidate lower) over the values of the task seeds.

    The sign test is the exact one-sided binomial test that the value of a task seed is below zero with a
    probability above one half: its p-value is the probability that a binomial variable with ``task_seed_count``
    trials and probability one half is at least ``lower_count``. Every task seed that is not below zero counts
    against the claim, so a task seed that is equal (a tie: its value exactly zero) or without a rule counts as
    higher; ``equal_count`` and ``without_a_rule_count`` are reported apart from ``higher_count``.
    ``exact_sign_test`` leaves zero differences out, so such task seeds are passed to it as positive differences."""
    values = [value for value in task_seed_values.values() if value is not None]
    lower_count = sum(1 for value in values if value < 0.0)
    higher_count = sum(1 for value in values if value > 0.0)
    equal_count = len(values) - lower_count - higher_count
    without_a_rule_count = len(task_seed_values) - len(values)
    sign_test = exact_sign_test([-1.0] * lower_count + [1.0] * (higher_count + equal_count + without_a_rule_count))
    median = median_with_order_statistic_interval(values, confidence)
    return {
        "task_seed_count": len(task_seed_values),
        "run_count": run_count,
        "value_by_task_seed": {str(task_seed): value for task_seed, value in task_seed_values.items()},
        "median": median.estimate,
        "interval": None if median.interval_lower is None else [median.interval_lower, median.interval_upper],
        "achieved_confidence": median.achieved_confidence,
        "requested_confidence": confidence,
        "lower_count": lower_count,
        "higher_count": higher_count,
        "equal_count": equal_count,
        "without_a_rule_count": without_a_rule_count,
        "one_sided_sign_test_p_value": sign_test.one_sided_p_value_negative,
    }


def smallest_task_seed_count_for_a_claim(level: float, claim_count: int) -> int:
    """The fewest task seeds with which a claim can reach a Holm-adjusted p-value of at most ``level``."""
    if not 0.0 < level < 1.0:
        raise ValueError(f"the level must lie between 0 and 1, not {level}")
    task_seed_count = 1
    while claim_count * 2.0**-task_seed_count > level:
        task_seed_count += 1
    return task_seed_count


def smallest_p_values_with_the_runs(
    task_seed_count: int, task_seed_with_a_run_count: int, claim_count: int
) -> Tuple[float, float]:
    """The smallest one-sided sign test p-value and the smallest Holm-adjusted p-value of a claim that runs of
    ``task_seed_with_a_run_count`` of ``task_seed_count`` task seeds can give: every task seed with a run is
    lower and the others, without a rule, count as higher. The first is P(Bin(task_seed_count, 1/2) >=
    task_seed_with_a_run_count); the second is ``claim_count`` times it, at most 1, as when every claim has it."""
    if not 0 <= task_seed_with_a_run_count <= task_seed_count:
        raise ValueError(
            f"{task_seed_with_a_run_count} task seeds with a run is not between 0 and the {task_seed_count} task seeds"
        )
    sign_test = exact_sign_test(
        [-1.0] * task_seed_with_a_run_count + [1.0] * (task_seed_count - task_seed_with_a_run_count)
    )
    smallest_p_value = sign_test.one_sided_p_value_negative
    return smallest_p_value, min(1.0, claim_count * smallest_p_value)


def smallest_sample_size_with_an_interval(confidence: float) -> int:
    """The fewest values for which ``median_with_order_statistic_interval`` gives an interval."""
    sample_size = 1
    while True:
        values = [float(index) for index in range(sample_size)]
        if median_with_order_statistic_interval(values, confidence).interval_lower is not None:
            return sample_size
        sample_size += 1


def _summed_failure_counts(records: Sequence[Optional[Dict]]) -> Dict:
    present_records = [record for record in records if record is not None]
    counts = {"run_count": len(present_records)}
    for key in FAILURE_COUNT_KEYS:
        counts[key] = sum(record[key] or 0 for record in present_records)
    return counts


def _primary_claims_over_task_seeds(
    runs: Sequence[Dict], specification: Dict, expected_task_seeds: Optional[Sequence[int]] = None
) -> Dict:
    numbers_of_task_seeds_without_a_run = [
        (task_seed, None) for task_seed in task_seeds_without_a_run(runs, expected_task_seeds)
    ]
    claims: Dict[str, Dict] = {}
    for claim_specification in specification["claims"]:
        claim_name = claim_specification["name"]
        claims_of_runs = [run["primary"]["claims"][claim_name] for run in runs]
        by_family = {}
        for family in specification["families"]:
            numbers_of_runs = [primary_number_of_run(run, claim_name, family)[0] for run in runs]
            task_seed_values = values_by_task_seed(
                [(run["task_seed"], number) for run, number in zip(runs, numbers_of_runs)]
                + numbers_of_task_seeds_without_a_run
            )
            statistics = statistics_over_task_seeds(task_seed_values, len(runs))
            # The counts behind the numbers: of the runs whose number enters the value of their task seed.
            statistics["failure_counts"] = _summed_failure_counts(
                [
                    claim["by_family"][family]
                    for run, claim, number in zip(runs, claims_of_runs, numbers_of_runs)
                    if number is not None and task_seed_values[run["task_seed"]] is not None
                ]
            )
            statistics["runs_with_a_comparator_not_valid_on_the_selection_problems"] = sum(
                1 for claim in claims_of_runs if claim["comparator_valid_on_selection_problems"] is False
            )
            by_family[family] = statistics
        claims[claim_name] = {
            "comparator_role": claim_specification["comparator"],
            "comparators": sorted({claim["comparator"] for claim in claims_of_runs if claim["comparator"] is not None}),
            "by_family": by_family,
            "claim_p_value": intersection_union_p_value(
                [statistics["one_sided_sign_test_p_value"] for statistics in by_family.values()]
            ),
        }
    adjusted_p_values = holm_adjusted_p_values([claim["claim_p_value"] for claim in claims.values()])
    for claim, adjusted_p_value in zip(claims.values(), adjusted_p_values):
        claim["holm_adjusted_p_value"] = adjusted_p_value
        claim["holds_at_level"] = adjusted_p_value <= specification["level"]
    return claims


def _secondary_tables_over_task_seeds(
    runs: Sequence[Dict], expected_task_seeds: Optional[Sequence[int]] = None
) -> Dict[str, List[Dict]]:
    """The rows of ``SECONDARY_TABLES``; a row rests on the runs that define it and on the task seeds that
    ``expected_task_seeds`` lists and no run has, which are without a rule in every row."""
    numbers_of_task_seeds_without_a_run = [
        (task_seed, None) for task_seed in task_seeds_without_a_run(runs, expected_task_seeds)
    ]
    entries_by_key: Dict[str, List[Tuple[Dict, Dict]]] = {}
    for run in runs:
        for row in run["secondary_rows"]:
            entries_by_key.setdefault(json.dumps([row[key] for key in SECONDARY_ROW_KEYS]), []).append((run, row))
    tables: Dict[str, List[Dict]] = {table: [] for table in SECONDARY_TABLES}
    for entries in entries_by_key.values():
        first_row = entries[0][1]
        numbers = [(run["task_seed"], secondary_number_of_row(row)[0]) for run, row in entries]
        numbers += numbers_of_task_seeds_without_a_run
        table_row = {key: first_row[key] for key in SECONDARY_ROW_KEYS}
        table_row["comparators"] = sorted({row["comparator"] for _, row in entries})
        table_row.update(statistics_over_task_seeds(values_by_task_seed(numbers), len(entries)))
        table_row["runs_with_a_rule_not_valid_before_held_out_scoring"] = sum(
            1 for _, row in entries if row["a_rule_not_valid_before_held_out_scoring"]
        )
        tables[first_row["table"]].append(table_row)
    for rows in tables.values():
        adjusted_p_values = holm_adjusted_p_values([row["one_sided_sign_test_p_value"] for row in rows])
        for row, adjusted_p_value in zip(rows, adjusted_p_values):
            row["holm_adjusted_p_value_within_this_table"] = adjusted_p_value
            row["holm_family_size"] = len(rows)
    return tables


def combine_runs(runs: Sequence[Dict], differences: Dict, expected_task_seeds: Optional[Sequence[int]] = None) -> Dict:
    """The analysis over runs of the module docstring, for runs that ``check_runs`` accepted.

    ``expected_task_seeds`` is the checked list of ``--expected-task-seeds`` (None without the option); with it
    the task seeds of the analysis are the listed ones, and ``task_seed_count`` is their number."""
    specification = runs[0]["primary_analysis"]
    claim_count = len(specification["claims"])
    task_seed_count = len({run["task_seed"] for run in runs} if expected_task_seeds is None else expected_task_seeds)
    search_seeds_by_task_seed: Dict[str, List[int]] = {}
    for run in runs:
        search_seeds_by_task_seed.setdefault(str(run["task_seed"]), []).append(run["search_seed"])
    return {
        "run_count": len(runs),
        "task_seed_count": task_seed_count,
        "search_seeds_by_task_seed": search_seeds_by_task_seed,
        "expected_task_seeds_without_a_run": (
            None if expected_task_seeds is None else task_seeds_without_a_run(runs, expected_task_seeds)
        ),
        "level": specification["level"],
        "smallest_one_sided_sign_test_p_value": 2.0**-task_seed_count,
        "smallest_holm_adjusted_claim_p_value": min(1.0, claim_count * 2.0**-task_seed_count),
        "smallest_task_seed_count_for_a_claim_at_the_level": smallest_task_seed_count_for_a_claim(
            specification["level"], claim_count
        ),
        "smallest_task_seed_count_for_an_interval": smallest_sample_size_with_an_interval(DEFAULT_CONFIDENCE),
        "differences": differences,
        "runs_whose_protocol_states_another_rule_for_combining_runs": [
            describe_run(run) for run in runs if run["combining_runs"] != evolve_update_rules.COMBINING_RUNS
        ],
        "primary_claims": _primary_claims_over_task_seeds(runs, specification, expected_task_seeds),
        "secondary_tables": _secondary_tables_over_task_seeds(runs, expected_task_seeds),
    }


# --------------------------------------------------------------------------------------------------
# Extract
# --------------------------------------------------------------------------------------------------
def _as_json_value(value):
    return json.loads(json.dumps(evolve_update_rules.json_ready(value), allow_nan=False))


def extract_of_runs(
    runs: Sequence[Dict],
    allow_differing_arguments: bool,
    allow_differing_code: bool,
    expected_task_seeds: Optional[Sequence[int]] = None,
    allow_differing_processors: bool = False,
) -> Dict:
    """Check and combine the records of the runs, given in the order of task seed and search seed;
    ``expected_task_seeds`` is the list of ``--expected-task-seeds`` (None without the option)."""
    expected_task_seeds = checked_expected_task_seeds(expected_task_seeds)
    differences = check_runs(
        runs,
        allow_differing_arguments,
        allow_differing_code,
        expected_task_seeds=expected_task_seeds,
        allow_differing_processors=allow_differing_processors,
    )
    return _as_json_value(
        {
            "format": EXTRACT_FORMAT,
            "allowed_differences": {
                "arguments": allow_differing_arguments,
                "code": allow_differing_code,
                "processors": allow_differing_processors,
            },
            "expected_task_seeds": expected_task_seeds,
            "runs": list(runs),
            "analysis": combine_runs(runs, differences, expected_task_seeds),
        }
    )


def build_extract(
    run_paths: Sequence,
    allow_differing_arguments: bool = False,
    allow_differing_code: bool = False,
    expected_task_seeds: Optional[Sequence[int]] = None,
    allow_differing_processors: bool = False,
) -> Dict:
    """Read, check and combine the runs that ``run_paths`` name; ``expected_task_seeds`` is the list of
    ``--expected-task-seeds`` (None without the option)."""
    expected_task_seeds = checked_expected_task_seeds(expected_task_seeds)
    entries = []
    for path in run_paths:
        protocol, selection, summary = read_run(path)
        entries.append((run_directory_of(path), _as_json_value(extract_run(protocol, selection, summary))))
    entries.sort(key=lambda entry: (entry[1]["task_seed"], entry[1]["search_seed"], str(entry[0])))
    runs = [run for _, run in entries]
    check_runs(
        runs,
        allow_differing_arguments,
        allow_differing_code,
        run_labels=[f"{directory}: {describe_run(run)}" for directory, run in entries],
        expected_task_seeds=expected_task_seeds,
        allow_differing_processors=allow_differing_processors,
    )
    return extract_of_runs(
        runs, allow_differing_arguments, allow_differing_code, expected_task_seeds, allow_differing_processors
    )


def compact_json_text(value, indent: int = 0) -> str:
    """JSON text with one entry per line, except that a list or a dict whose items are all numbers, strings,
    booleans or null stands on one line."""

    def is_scalar(item) -> bool:
        return item is None or isinstance(item, (str, int, float, bool))

    inner_indent = " " * (indent + 1)
    if isinstance(value, dict) and value and not all(is_scalar(item) for item in value.values()):
        items = [
            f"{inner_indent}{json.dumps(key)}: {compact_json_text(item, indent + 1)}" for key, item in value.items()
        ]
        return "{\n" + ",\n".join(items) + "\n" + " " * indent + "}"
    if isinstance(value, list) and value and not all(is_scalar(item) for item in value):
        items = [f"{inner_indent}{compact_json_text(item, indent + 1)}" for item in value]
        return "[\n" + ",\n".join(items) + "\n" + " " * indent + "]"
    return json.dumps(value, allow_nan=False)


def write_extract(path, extract: Dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(compact_json_text(extract) + "\n")


def load_extract(path, expected_task_seeds: Optional[Sequence[int]] = None) -> Dict:
    """Read an extract, apply the refusals again with its stored flags and its stored list of
    ``--expected-task-seeds`` and check its stored analysis. ``expected_task_seeds``, when given, must list the
    task seeds that the extract stores; the stored list is the one used. A stored list is checked as the option is
    (``checked_expected_task_seeds``); an extract without the key ``expected_task_seeds`` or whose
    ``allowed_differences`` holds other keys than the flags arguments, code and processors is refused as edited."""
    stored = read_json(path)
    if stored.get("format") != EXTRACT_FORMAT:
        raise RunsRefused(f"{path} is not an extract of this script (format {stored.get('format')!r})")
    allowed_differences = stored.get("allowed_differences")
    if not isinstance(allowed_differences, dict) or sorted(allowed_differences) != ["arguments", "code", "processors"]:
        raise RunsRefused(
            f"{path}: allowed_differences does not hold the flags arguments, code and processors; the file was edited"
            " or written by another version of this script"
        )
    stored_expected_task_seeds = checked_expected_task_seeds(
        stored.get("expected_task_seeds"), source=f"the expected_task_seeds of {path}"
    )
    if expected_task_seeds is not None:
        given_expected_task_seeds = checked_expected_task_seeds(expected_task_seeds)
        if given_expected_task_seeds != stored_expected_task_seeds:
            stored_text = (
                "no list (the option was not given)"
                if stored_expected_task_seeds is None
                else join_words(stored_expected_task_seeds)
            )
            raise RunsRefused(
                f"--expected-task-seeds lists {join_words(given_expected_task_seeds)}, but {path} stores"
                f" {stored_text}; with --from-extract give the stored list or leave the option out"
            )
    recomputed = extract_of_runs(
        stored["runs"],
        allowed_differences["arguments"],
        allowed_differences["code"],
        stored_expected_task_seeds,
        allowed_differences["processors"],
    )
    if recomputed != stored:
        raise RunsRefused(
            f"{path}: the analysis stored in the extract is not the one computed from its runs; the file was edited"
            " or written by another version of this script"
        )
    return stored


# --------------------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------------------
def format_estimate(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return "0" if value == 0.0 else f"{value:+.4g}"


def format_p_value(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.4g}"


def format_interval(statistics: Dict, smallest_count: int) -> str:
    if statistics["interval"] is None:
        return f"none: fewer than {smallest_count} task seeds with a value"
    lower, upper = statistics["interval"]
    return f"[{lower:+.4g}, {upper:+.4g}] at {statistics['achieved_confidence']:.3f}"


def format_counts(statistics: Dict) -> str:
    return (
        f"{statistics['lower_count']} / {statistics['higher_count']} / {statistics['equal_count']} /"
        f" {statistics['without_a_rule_count']} of {statistics['task_seed_count']}"
    )


def format_task_seeds_and_runs(statistics: Dict) -> str:
    return f"{statistics['task_seed_count']} ({statistics['run_count']})"


def format_median(statistics: Dict) -> str:
    """The median, with the number of task seeds it rests on when some task seeds are without a rule."""
    text = format_estimate(statistics["median"])
    with_a_value_count = statistics["task_seed_count"] - statistics["without_a_rule_count"]
    if statistics["without_a_rule_count"]:
        text += f" (over the {with_a_value_count} of {statistics['task_seed_count']} task seeds with a value)"
    return text


def markdown_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> List[str]:
    def cell(text) -> str:
        return str(text).replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(cell(title) for title in header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines.extend("| " + " | ".join(cell(text) for text in row) + " |" for row in rows)
    return lines


def _claim_title(claim_name: str) -> str:
    return f"`{claim_name}`"


def _comparator_text(claim: Dict) -> str:
    if claim["comparator_role"] == BEST_TUNED_SEED:
        resolved = join_words(claim["comparators"]) if claim["comparators"] else "none"
        return f"best tuned seed as each run resolved it in selection.json: {resolved}"
    return claim["comparator_role"]


def primary_claims_table(analysis: Dict) -> List[str]:
    rows = []
    for claim_name, claim in analysis["primary_claims"].items():
        rows.append(
            [
                _claim_title(claim_name),
                _comparator_text(claim),
                "; ".join(
                    f"{family} {format_p_value(statistics['one_sided_sign_test_p_value'])}"
                    for family, statistics in claim["by_family"].items()
                ),
                format_p_value(claim["claim_p_value"]),
                format_p_value(claim["holm_adjusted_p_value"]),
                "yes" if claim["holds_at_level"] else "no",
                f"{analysis['task_seed_count']} ({analysis['run_count']})",
            ]
        )
    return markdown_table(
        [
            "claim",
            "comparator",
            "one-sided sign test p by family",
            "claim p-value (largest over the families)",
            f"Holm-adjusted over the {len(rows)} claims",
            f"holds at {analysis['level']}",
            "task seeds (runs)",
        ],
        rows,
    )


def _failure_text(counts: Dict) -> str:
    return (
        f"{counted(counts['problem_count'], 'problem')} of {counted(counts['run_count'], 'run')}; diverged: candidate"
        f" {counts['candidate_diverged_problem_count']}, comparator {counts['comparator_diverged_problem_count']};"
        " ended above the initial validation loss: candidate"
        f" {counts['candidate_problem_count_ending_above_initial_validation_loss']}, comparator"
        f" {counts['comparator_problem_count_ending_above_initial_validation_loss']}, only the candidate"
        f" {counts['discordant_count_candidate_ends_above_initial']}, only the comparator"
        f" {counts['discordant_count_comparator_ends_above_initial']}"
    )


def primary_by_family_table(analysis: Dict, with_failure_counts: bool) -> List[str]:
    smallest_count = analysis["smallest_task_seed_count_for_an_interval"]
    rows = []
    for claim_name, claim in analysis["primary_claims"].items():
        for family, statistics in claim["by_family"].items():
            row = [
                _claim_title(claim_name),
                family,
                format_median(statistics),
                format_interval(statistics, smallest_count),
                format_counts(statistics),
                format_p_value(statistics["one_sided_sign_test_p_value"]),
                format_task_seeds_and_runs(statistics),
            ]
            if with_failure_counts:
                row.append(_failure_text(statistics["failure_counts"]))
                row.append(str(statistics["runs_with_a_comparator_not_valid_on_the_selection_problems"]))
            rows.append(row)
    header = [
        "claim",
        "family",
        "median over task seeds",
        "two-sided interval (achieved confidence)",
        "lower / higher / equal / without a rule, of N task seeds",
        "one-sided sign test p",
        "task seeds (runs)",
    ]
    if with_failure_counts:
        header += [
            "failure counts of the held-out problems behind the numbers",
            "runs whose comparator was not valid on the selection problems",
        ]
    return markdown_table(header, rows)


def _run_notes(run: Dict, claim_name: str) -> List[str]:
    notes = []
    claim = run["primary"]["claims"][claim_name]
    if claim["comparator_valid_on_selection_problems"] is False:
        notes.append("the comparator was not valid on the selection problems")
    problem_set = run["selection"]["selection_problem_set"]
    if claim["comparator"] is not None and claim["comparator"] == run["selection"]["best_tuned_seed"]:
        if problem_set != "selection":
            notes.append(f"best tuned seed chosen on the {problem_set} problems (the run had no selection problems)")
    return notes


def _search_seeds_of_runs_without_a_number(runs: Sequence[Dict], claim_name: str, family: str) -> Dict[int, List]:
    """By task seed, the search seeds of the runs that have no number for the claim and the family."""
    search_seeds_by_task_seed: Dict[int, List] = {}
    for run in runs:
        if primary_number_of_run(run, claim_name, family)[0] is None:
            search_seeds_by_task_seed.setdefault(run["task_seed"], []).append(run["search_seed"])
    return search_seeds_by_task_seed


def primary_per_run_table(runs: Sequence[Dict]) -> List[str]:
    rows = []
    search_seeds_without_a_number: Dict[Tuple[str, str], Dict[int, List]] = {}
    for run in runs:
        for claim_name, claim in run["primary"]["claims"].items():
            for family in run["primary_analysis"]["families"]:
                number, reason = primary_number_of_run(run, claim_name, family)
                record = (claim["by_family"] or {}).get(family)
                notes = _run_notes(run, claim_name)
                if reason is not None:
                    notes.insert(0, f"without a rule: {reason}")
                if (claim_name, family) not in search_seeds_without_a_number:
                    search_seeds_without_a_number[(claim_name, family)] = _search_seeds_of_runs_without_a_number(
                        runs, claim_name, family
                    )
                other_search_seeds = search_seeds_without_a_number[(claim_name, family)].get(run["task_seed"], [])
                if number is None:
                    number_text = "none (without a rule)"
                elif other_search_seeds:
                    number_text = "not used (the task seed is without a rule)"
                    notes.insert(
                        0,
                        f"number not used: the {'run' if len(other_search_seeds) == 1 else 'runs'} of task seed"
                        f" {run['task_seed']} with search {'seed' if len(other_search_seeds) == 1 else 'seeds'}"
                        f" {join_words(other_search_seeds)} {'has' if len(other_search_seeds) == 1 else 'have'} no"
                        " number",
                    )
                else:
                    number_text = format_estimate(number)
                estimate_text = problem_text = failure_text = discordant_text = "n/a"
                if record is not None:
                    estimate_text = format_estimate(record["hodges_lehmann_estimate"])
                    problem_text = (
                        f"{record['candidate_lower_on_problems']} / {record['candidate_higher_on_problems']} /"
                        f" {record['candidate_equal_on_problems']} of {record['problem_count']}"
                    )
                    failure_text = (
                        f"candidate {record['candidate_diverged_problem_count']} /"
                        f" {record['candidate_problem_count_ending_above_initial_validation_loss']}, comparator"
                        f" {record['comparator_diverged_problem_count']} /"
                        f" {record['comparator_problem_count_ending_above_initial_validation_loss']}"
                    )
                    discordant_text = (
                        f"{record['discordant_count_candidate_ends_above_initial']} /"
                        f" {record['discordant_count_comparator_ends_above_initial']}"
                    )
                rows.append(
                    [
                        str(run["task_seed"]),
                        str(run["search_seed"]),
                        _claim_title(claim_name),
                        claim["comparator"] or "none",
                        family,
                        estimate_text,
                        number_text,
                        problem_text,
                        failure_text,
                        discordant_text,
                        "; ".join(notes),
                    ]
                )
    return markdown_table(
        [
            "task seed",
            "search seed",
            "claim",
            "comparator",
            "family",
            "Hodges-Lehmann estimate of the run",
            "number used for the task seed",
            "held-out problems lower / higher / equal, of n",
            "problems diverged / ended above the initial validation loss",
            "only the candidate / only the comparator ended above the initial validation loss",
            "notes",
        ],
        rows,
    )


def _header_lines(extract: Dict) -> List[str]:
    runs = extract["runs"]
    analysis = extract["analysis"]
    differences = analysis["differences"]
    task_seed_texts = [
        f"{task_seed} ({'search seed' if len(search_seeds) == 1 else 'search seeds'} {join_words(search_seeds)})"
        for task_seed, search_seeds in analysis["search_seeds_by_task_seed"].items()
    ]
    libraries = ", ".join(f"{name} {version}" for name, version in runs[0]["code"]["library_versions"].items())
    commits = sorted({str(run["code"]["git_commit"])[:12] for run in runs})
    task_seed_with_a_run_count = len(analysis["search_seeds_by_task_seed"])
    lines = [
        f"- Runs: {analysis['run_count']}, of {task_seed_with_a_run_count}"
        f" {'task seed' if task_seed_with_a_run_count == 1 else 'task seeds'}: {join_words(task_seed_texts)}. The"
        " task seed is the unit; runs that share one are averaged before any statistic over runs.",
    ]
    if extract["expected_task_seeds"] is not None:
        expected_task_seeds = extract["expected_task_seeds"]
        without_a_run = analysis["expected_task_seeds_without_a_run"]
        if without_a_run:
            without_a_run_text = (
                "without a run, and so without a rule in every claim, family and secondary row:"
                f" {join_words(without_a_run)}"
            )
        else:
            without_a_run_text = "every listed task seed has a run"
        lines.append(
            f"- Task seeds of the analysis (--expected-task-seeds): {join_words(expected_task_seeds)}"
            f" ({len(expected_task_seeds)} {'task seed' if len(expected_task_seeds) == 1 else 'task seeds'});"
            f" {without_a_run_text}."
        )
    lines.append(
        f"- Code: commit {join_words(commits)}; libraries of the first run: {libraries}; platform of the first run:"
        f" {runs[0]['platform']}; processor of the first run: {runs[0]['environment_listed']['cpu_model']}."
    )
    allowed_differences = differences["arguments"] or differences["code"]
    if not allowed_differences and not differences["runs_whose_code_changed_during_the_run"]:
        lines.append("- Primary analysis, arguments that define the protocol and code version: the same in every run.")
    else:
        flags = [
            flag
            for flag, allowed in (
                ("--allow-differing-arguments", extract["allowed_differences"]["arguments"]),
                ("--allow-differing-code", extract["allowed_differences"]["code"]),
            )
            if allowed
        ]
        lines.append(
            f"- Primary analysis: the same in every run. The runs differ where {join_words(flags)} allowed it:"
        )
        lines += [f"  - {line}" for line in describe_differences(differences["arguments"])]
        lines += [f"  - {line}" for line in describe_differences(differences["code"])]
        if differences["runs_whose_code_changed_during_the_run"]:
            changed_runs = join_words(differences["runs_whose_code_changed_during_the_run"])
            lines.append(f"  - the code changed while these runs ran: {changed_runs}")
    if extract["allowed_differences"]["processors"]:
        lines.append(
            f"- The entries of the processor, {join_words(PROCESSOR_ENTRIES)}, are listed, not compared:"
            " --allow-differing-processors was given."
        )
    if differences["listed_only"]:
        lines.append("- Entries that differ between the runs but do not decide their code (listed, not compared):")
        lines += [f"  - {line}" for line in describe_differences(differences["listed_only"])]
    if analysis["runs_whose_protocol_states_another_rule_for_combining_runs"]:
        runs_with_another_rule = analysis["runs_whose_protocol_states_another_rule_for_combining_runs"]
        runs_with_another_rule = (
            "every run" if len(runs_with_another_rule) == analysis["run_count"] else join_words(runs_with_another_rule)
        )
        lines += [
            "",
            f"Note: the protocol.json of {runs_with_another_rule} states the rule for combining runs in other words"
            " than evolve_update_rules.COMBINING_RUNS, which this script applies and which is given below.",
        ]
    return lines


def _primary_description_lines(extract: Dict) -> List[str]:
    analysis = extract["analysis"]
    specification = extract["runs"][0]["primary_analysis"]
    comparators = join_words([claim["comparator"] for claim in specification["claims"]])
    task_seed_count = analysis["task_seed_count"]
    task_seed_with_a_run_count = len(analysis["search_seeds_by_task_seed"])
    smallest_count = analysis["smallest_task_seed_count_for_a_claim_at_the_level"]
    smallest_p_value_with_the_runs, smallest_holm_adjusted_p_value_with_the_runs = smallest_p_values_with_the_runs(
        task_seed_count, task_seed_with_a_run_count, len(specification["claims"])
    )
    no_claim_can_hold = smallest_holm_adjusted_p_value_with_the_runs > analysis["level"]
    smallest_p_values_sentence = (
        f"With {task_seed_count} {'task seed' if task_seed_count == 1 else 'task seeds'} the one-sided sign test"
        " cannot go below"
        f" {format_p_value(analysis['smallest_one_sided_sign_test_p_value'])} (2^-{task_seed_count}) and the"
        " Holm-adjusted p-value of a claim not below"
        f" {format_p_value(analysis['smallest_holm_adjusted_claim_p_value'])}; at level {analysis['level']} a claim"
        f" can hold only with {smallest_count} task seeds or more"
    )
    if task_seed_with_a_run_count == task_seed_count:
        if no_claim_can_hold:
            smallest_p_values_sentence += ", so no claim can hold with these runs"
    else:
        # listed task seeds without a run are without a rule in every claim and count as higher
        task_seed_without_a_run_count = task_seed_count - task_seed_with_a_run_count
        if task_seed_with_a_run_count == 1:
            task_seeds_with_a_run_text = "the task seed with a run is"
        elif task_seed_with_a_run_count == 2:
            task_seeds_with_a_run_text = "both task seeds with a run are"
        else:
            task_seeds_with_a_run_text = f"all {task_seed_with_a_run_count} task seeds with a run are"
        smallest_p_values_sentence += (
            f". {task_seed_without_a_run_count} of the {task_seed_count} task seeds"
            f" {'has no run and counts' if task_seed_without_a_run_count == 1 else 'have no run and count'} against"
            f" every claim. If {task_seeds_with_a_run_text} lower, the one-sided sign test gives"
            f" {format_p_value(smallest_p_value_with_the_runs)} and the Holm-adjusted p-value of a claim"
            f" {format_p_value(smallest_holm_adjusted_p_value_with_the_runs)}"
        )
        if no_claim_can_hold:
            smallest_p_values_sentence += ", so no claim can hold with these runs"
    smallest_p_values_sentence += (
        f". The median gets an interval from {analysis['smallest_task_seed_count_for_an_interval']} task seeds with"
        " a value on."
    )
    families = specification["families"]
    return [
        f"Candidate `{specification['candidate']}` minus each comparator ({comparators}), at"
        f" {specification['horizon_steps']} steps on the held-out problems of the training"
        f" {'family' if len(families) == 1 else 'families'} {join_words(families)}, score field"
        f" {specification['score_field']} (log loss ratio;"
        " below zero the candidate ends lower). The number of a run in a family is the Hodges-Lehmann estimate of"
        " its paired comparison over the held-out problems of the family. The best tuned seed is the rule that each"
        " run resolved on its selection problems (on its meta-training problems when it had none) and wrote to"
        " selection.json before held-out scoring.",
        "",
        "Rule for combining runs (evolve_update_rules.COMBINING_RUNS):",
        "",
        *[f"- {key}: {text}" for key, text in evolve_update_rules.COMBINING_RUNS.items()],
        "",
        smallest_p_values_sentence,
    ]


def _secondary_lines(analysis: Dict) -> List[str]:
    smallest_count = analysis["smallest_task_seed_count_for_an_interval"]
    lines = [
        "Secondary: none of these p-values is part of the primary analysis. Each table is one family for Holm's"
        " adjustment over its rows, and nothing is adjusted across tables. Values are formed as in the primary"
        " analysis: the Hodges-Lehmann estimate of each run, the mean over the runs of a task seed, the median over"
        " task seeds and the one-sided sign test in which a task seed that is equal or without a rule counts as"
        " higher. A rule that was not valid before held-out scoring in the family of a row (for example at the long"
        " horizon on the selection or retuning problems) is still compared here, although its run reports that test"
        " separately; the last column counts the runs in which one of the two rules of a row was not valid.",
    ]
    for table, title in SECONDARY_TABLES.items():
        rows = analysis["secondary_tables"][table]
        lines += ["", f"### Secondary, not adjusted across tables: {title}", ""]
        if not rows:
            lines.append("No run defines this table.")
            continue
        table_rows = []
        for row in rows:
            comparator_text = row["comparator_role"]
            if row["comparator_role"] == BEST_TUNED_SEED:
                comparator_text += f" ({join_words(row['comparators'])})"
            table_rows.append(
                [
                    row["candidate"],
                    comparator_text,
                    str(row["horizon_steps"]),
                    row["family"],
                    row["score_field"],
                    format_median(row),
                    format_interval(row, smallest_count),
                    format_counts(row),
                    format_p_value(row["one_sided_sign_test_p_value"]),
                    format_p_value(row["holm_adjusted_p_value_within_this_table"]),
                    format_task_seeds_and_runs(row),
                    str(row["runs_with_a_rule_not_valid_before_held_out_scoring"]),
                ]
            )
        lines += markdown_table(
            [
                "candidate",
                "comparator",
                "steps",
                "family",
                "score field",
                "median over task seeds",
                "two-sided interval (achieved confidence)",
                "lower / higher / equal / without a rule, of N task seeds",
                "one-sided sign test p",
                f"Holm-adjusted within this table ({len(rows)} rows)",
                "task seeds (runs)",
                "runs in which a rule was not valid before held-out scoring",
            ],
            table_rows,
        )
    return lines


def _evolution_text(run: Dict, name: str) -> str:
    record = run["evolutions"].get(name)
    if record is None:
        return "not run"
    if record["rule"] is None:
        return f"no valid rule; {record['rules_run']} of {record['rule_budget']} rules run"
    new_text = "structurally new" if record["rule_is_structurally_new"] else "not structurally new"
    budget_text = "" if record["budget_reached"] else ", budget not reached"
    return (
        f"{new_text}, complexity {record['rule_complexity']}; {record['rules_run']} of {record['rule_budget']} rules"
        f" run{budget_text}"
    )


def runs_table(runs: Sequence[Dict]) -> List[str]:
    rows = []
    for run in runs:
        selection = run["selection"]
        validity_text = "" if selection["best_tuned_seed_valid_on_selection_problems"] else ", not valid there"
        run_alone_text = "; ".join(
            f"{_claim_title(name)} {format_p_value(claim['holm_adjusted_p_value'])}"
            for name, claim in run["primary"]["claims"].items()
        )
        rows.append(
            [
                str(run["task_seed"]),
                str(run["search_seed"]),
                f"{selection['best_tuned_seed']} (on the {selection['selection_problem_set']} problems{validity_text})",
                _evolution_text(run, evolve_update_rules.PRIMARY_CANDIDATE),
                _evolution_text(run, CONTROL_RULE),
                run_alone_text if run["primary"]["available"] else f"none: {run['primary']['reason']}",
                join_words(selection["rules_without_a_candidate_valid_on_selection_problems"]) or "none",
                "yes" if run["code"]["changed_during_run"] else "no",
            ]
        )
    return markdown_table(
        [
            "task seed",
            "search seed",
            "best tuned seed (problems it was chosen on)",
            f"{evolve_update_rules.PRIMARY_CANDIDATE} rule",
            f"{CONTROL_RULE} rule",
            "the run alone: Holm-adjusted p-values of its claims (signed-rank tests over its problems)",
            "rules with no candidate valid on the selection problems",
            "code changed during the run",
        ],
        rows,
    )


def _rule_lines(runs: Sequence[Dict]) -> List[str]:
    lines = []
    for run in runs:
        for name, record in run["evolutions"].items():
            lines += ["", f"{describe_run(run)}, {name}:", "", "```", record["rule"] or "no valid rule", "```"]
    return lines


def render_report(extract: Dict) -> str:
    """The report of the module docstring as Markdown."""
    runs = extract["runs"]
    analysis = extract["analysis"]
    lines = ["# Runs of evolve_update_rules.py combined over task seeds", ""]
    lines += _header_lines(extract)
    lines += ["", "## Primary analysis", ""] + _primary_description_lines(extract)
    lines += ["", "### Claims over task seeds", ""] + primary_claims_table(analysis)
    lines += ["", "### By training family over task seeds", ""] + primary_by_family_table(analysis, True)
    lines += ["", "### Per run", ""] + primary_per_run_table(runs)
    lines += ["", "## Secondary comparisons", ""] + _secondary_lines(analysis)
    lines += ["", "## Runs", ""] + runs_table(runs)
    lines += ["", "## Rules of the evolutions"] + _rule_lines(runs)
    return "\n".join(lines) + "\n"


def render_readme_table(extract: Dict) -> str:
    """The tables of the primary analysis that README.md shows, from the begin marker to the end marker."""
    analysis = extract["analysis"]
    runs = extract["runs"]
    specification = runs[0]["primary_analysis"]
    commits = sorted({str(run["code"]["git_commit"])[:12] for run in runs})
    caption = (
        f"Primary analysis over {counted(analysis['task_seed_count'], 'task seed')}"
        f" ({counted(analysis['run_count'], 'run')}, {'commit' if len(commits) == 1 else 'commits'}"
        f" {join_words(commits)}): `{specification['candidate']}` minus the comparator in"
        f" {specification['score_field']} at {specification['horizon_steps']} steps on the held-out problems of each"
        " training family; per run the Hodges-Lehmann estimate, per task seed the mean over its runs, then the"
        " median over task seeds and the one-sided exact sign test, in which a task seed that is equal or without a"
        " rule counts as higher. Below zero the candidate ends lower. The p-value of a claim is the largest over the"
        f" families, Holm-adjusted over the two claims, at level {analysis['level']}; with"
        f" {counted(analysis['task_seed_count'], 'task seed')} the adjusted p-value of a claim cannot go below"
        f" {format_p_value(analysis['smallest_holm_adjusted_claim_p_value'])}."
    )
    if analysis["expected_task_seeds_without_a_run"]:
        caption += (
            " Task seeds listed by --expected-task-seeds without a run, and so without a rule:"
            f" {join_words(analysis['expected_task_seeds_without_a_run'])}."
        )
    lines = [README_TABLE_BEGIN_MARKER, "", caption, ""]
    lines += primary_by_family_table(analysis, with_failure_counts=False)
    lines += [""] + primary_claims_table(analysis)
    lines += ["", README_TABLE_END_MARKER]
    return "\n".join(lines)


def readme_table_of(readme_text: str) -> Optional[str]:
    """The text from the begin marker to the end marker, both included; None when README.md has neither."""
    begin_count = readme_text.count(README_TABLE_BEGIN_MARKER)
    end_count = readme_text.count(README_TABLE_END_MARKER)
    if begin_count == 0 and end_count == 0:
        return None
    if begin_count != 1 or end_count != 1:
        raise ValueError(
            "README.md must hold the begin marker and the end marker of the results table once each, not"
            f" {begin_count} and {end_count} times"
        )
    begin = readme_text.index(README_TABLE_BEGIN_MARKER)
    end = readme_text.index(README_TABLE_END_MARKER)
    if end < begin:
        raise ValueError("the end marker of the results table stands before its begin marker")
    return readme_text[begin : end + len(README_TABLE_END_MARKER)]


# --------------------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------------------
def task_seed_argument(text: str) -> int:
    """An entry of --expected-task-seeds; a run directory given after the option is not one, and the message says
    where the option goes."""
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a task seed; give --expected-task-seeds after the run directories"
        ) from None


def build_argument_parser() -> argparse.ArgumentParser:
    # --expected-task-seeds takes every argument after it that is not an option, so the run directories must come
    # before it; the usage line that argparse composes puts the positional argument last, so it is written out
    usage = (
        "%(prog)s [-h] [--allow-differing-arguments] [--allow-differing-code] [--allow-differing-processors]"
        " [--extract-output FILE] [--report-output FILE] [--readme-table] runs [runs ...]"
        " [--expected-task-seeds T [T ...]]\n"
        "       %(prog)s [-h] --from-extract FILE [--extract-output FILE] [--report-output FILE] [--readme-table]"
        " [--expected-task-seeds T [T ...]]"
    )
    parser = argparse.ArgumentParser(
        usage=usage, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "runs", nargs="*", help="Output directories of runs of evolve_update_rules.py, or files in them."
    )
    parser.add_argument(
        "--from-extract", metavar="FILE", help="Read the runs from an extract written by --extract-output."
    )
    parser.add_argument(
        "--extract-output", metavar="FILE", help="Write the records of the runs and the analysis to this file."
    )
    parser.add_argument("--report-output", metavar="FILE", help="Write the report to this file instead of printing it.")
    parser.add_argument(
        "--readme-table", action="store_true", help="Print or write only the tables that README.md shows."
    )
    parser.add_argument(
        "--allow-differing-arguments",
        action="store_true",
        help="Combine runs whose arguments that define the protocol differ; the report lists the differences.",
    )
    parser.add_argument(
        "--allow-differing-code",
        action="store_true",
        help="Combine runs whose code version differs; the report lists the differences.",
    )
    parser.add_argument(
        "--allow-differing-processors",
        action="store_true",
        help="Leave the entries of the processor (PROCESSOR_ENTRIES: the CPU capability of torch and the"
        " instruction-set flags) out of the code version; the report lists them where they differ.",
    )
    parser.add_argument(
        "--expected-task-seeds",
        nargs="+",
        action="extend",
        type=task_seed_argument,
        metavar="T",
        help=(
            f"The task seeds of the analysis, each from 0 to {evolve_update_rules.LARGEST_TASK_SEED}; give it after"
            " the run directories; given more than once, its entries are joined. A listed task seed without a run"
            " counts as without a rule in every claim, family and secondary row; a run of a task seed that is not"
            " listed is refused. The extract stores the list; with --from-extract only the stored list is accepted."
        ),
    )
    return parser


def main(argument_list: Optional[Sequence[str]] = None) -> Dict:
    """Run from the command line, or from ``argument_list`` in place of ``sys.argv[1:]``; return the extract."""
    parser = build_argument_parser()
    parsed_arguments = parser.parse_args(argument_list)
    if bool(parsed_arguments.runs) == bool(parsed_arguments.from_extract):
        parser.error("give either run directories or --from-extract")
    if parsed_arguments.from_extract and (
        parsed_arguments.allow_differing_arguments
        or parsed_arguments.allow_differing_code
        or parsed_arguments.allow_differing_processors
    ):
        parser.error("an extract stores which differences were allowed; the flags cannot change that")
    try:
        if parsed_arguments.from_extract:
            extract = load_extract(parsed_arguments.from_extract, parsed_arguments.expected_task_seeds)
        else:
            extract = build_extract(
                parsed_arguments.runs,
                parsed_arguments.allow_differing_arguments,
                parsed_arguments.allow_differing_code,
                parsed_arguments.expected_task_seeds,
                parsed_arguments.allow_differing_processors,
            )
    except RunsRefused as refusal:
        parser.error(str(refusal))
    if parsed_arguments.extract_output:
        write_extract(parsed_arguments.extract_output, extract)
    text = render_readme_table(extract) + "\n" if parsed_arguments.readme_table else render_report(extract)
    if parsed_arguments.report_output:
        report_path = Path(parsed_arguments.report_output)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(text)
    else:
        print(text, end="")
    return extract


if __name__ == "__main__":
    main()
