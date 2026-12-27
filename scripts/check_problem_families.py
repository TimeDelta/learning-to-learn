"""Measure whether each problem family separates tuned standard optimizers: the benchmark gate of the families of
``update_rule_problems.PROBLEM_FAMILIES``.

    python scripts/check_problem_families.py --output problem_family_gate.json --workers 2

The primary analysis of ``evolve_update_rules.py`` compares final validation losses on held-out problems of the
training families. That comparison can decide a claim only on a family whose held-out final validation losses
separate tuned standard optimizers at all. This script measures that for every family and task seed and lists the
families that are eligible as training families and as held-out families.

The default task seeds are 60 and 61 (``DEFAULT_TASK_SEEDS``), which no earlier run of the gate or of the search
used. Task seed 40 was used for the cost estimate of the gate, whose results were seen before criterion 1 was
revised; reviews of the code scored rules in smaller runs of the gate at task seeds 40 and 41 and in smaller runs
of the search at task seeds 20 to 25, 31 and 41. Task seeds 70 to 72 and 80 to 99 stay for the pilot and the
confirmatory runs of the search.

What the script does for each task seed
---------------------------------------

1. Draws the problems that a run of ``evolve_update_rules.py`` with that task seed and these families as training
   families would draw: ``evolve_update_rules.draw_problem_sets(families, [], meta_training_problems, 0,
   held_out_problems, 0, task_seed)``. The problems of a family do not depend on the other families named
   (``update_rule_problems.FAMILY_SEED_OFFSETS``). Horizons that would use a training sample of a streaming problem
   twice are refused, as ``evolve_update_rules.check_horizons`` refuses them.
2. For each family, tunes the learning rates of the ten seed rules on the family's meta-training problems at
   ``--steps`` with ``evolve_update_rules.tune_seeds``: an evaluator on that family alone, the grid of
   ``evolve_update_rules.LEARNING_RATE_FACTORS`` with its extension and the selection objective
   ``final_validation``. The reference set is every (seed rule, learning-rate factor) that the tuning scored and
   that is valid on the meta-training problems (``update_rule_evaluation.score_rule``). The scores of the tuning
   are read back from the evaluator, which keeps every score it computed; no rule is run twice.
3. Scores the reference set and the ten tuned seed rules on the family's held-out problems at ``--steps`` and at
   ``--long-horizon-steps`` and decides the three criteria. A tuned seed rule that could not be run there
   (``update_rule_evaluation.score_rule`` then returns a score without per-problem values) ends the check with an
   error, because criteria 2 and 3 need its run on every held-out problem.

Criteria
--------

1. Ranking: Spearman's rank correlation between the meta-training and the held-out family means of the final
   validation log ratio at ``--steps``, over the competitive half of the reference set, is at least
   ``LOWEST_RANK_CORRELATION``. The competitive half is the ceil(n / 2) rules with the lowest meta-training family
   means of the n rules of the reference set; equal means keep the order of the reference set
   (``competitive_half_indices``). The search compares competitive rules. Over the whole reference set the
   correlation mostly measures how the rules respond to the learning rate, because factors far below or above the
   tuned one are bad on both problem sets. Recorded with the criterion, without deciding anything, are the
   correlation over the whole reference set, the correlation over the tuned seed rules that are in the reference set
   (NaN for fewer than two) and the regret: the held-out family mean of the reference rule that the meta-training
   means rank first minus the lowest held-out family mean of the reference set, in log units. The numbers of rules in
   the reference set, in the competitive half and among the tuned seed rules in the reference set are recorded too.
2. Separation: of the pairs of tuned seed rules (45 for ten seed rules), at least ``SMALLEST_SEPARATED_PAIR_COUNT``
   differ in their per-problem held-out final validation log ratios at ``--steps`` at an uncorrected two-sided
   p-value below ``SEPARATION_LEVEL`` of ``update_rule_statistics.exact_signed_rank_test``. With n held-out
   problems no two-sided p-value is below 2^(1 - n), so with fewer than 6 problems no pair is separated and the
   criterion fails.
3. Rise of the validation loss: in at most a share ``LARGEST_RISE_SHARE`` of the (tuned seed rule, held-out problem)
   runs is the final validation loss at ``--long-horizon-steps`` more than ``LARGEST_RISE_FRACTION`` above the one at
   ``--steps``. A run that diverged at either horizon counts as a rise: ``update_rule_evaluation`` gives a diverged
   run the cap (``LOG_RATIO_CAP``) in place of its loss, so its values say nothing about a rise. The run to
   ``--long-horizon-steps`` repeats the run to ``--steps`` step for step and continues it, so a run that met a
   non-finite value by ``--steps`` diverged at both horizons. A run whose final validation loss at ``--steps`` is at
   least exp(``LOG_RATIO_CAP``) times the initial one also counts as diverged there and can end below the cap at the
   long horizon.

A family is eligible as a training family when it passes criteria 1, 2 and 3 at every task seed and as a held-out
family when it passes criteria 2 and 3 at every task seed. The script prints one PASS or FAIL line for every task
seed, family and criterion and then the two lists. The line of criterion 1 gives the correlation over the competitive
half, with more than three decimals when three would show a correlation other than the threshold as the threshold,
and the number of rules in the competitive half and in the reference set.

Output
------

``--output`` is one JSON file; a missing number is written as null (``evolve_update_rules.write_json``). An existing
file is refused. Its keys (``OUTPUT_KEYS``):

``arguments``
    every option after parsing.
``code``, ``code_at_end``, ``code_changed_during_run`` and ``code_differences``
    the code version at the start and at the end (``evolve_update_rules.code_state`` of the NEAT config of the
    tuning and of the repository files this process has loaded, this script included) and the entries in which
    they differ (``evolve_update_rules.code_differences``). The check expects the code of ``code`` until it ends, as
    a run of evolve_update_rules.py does (``update_rule_evaluation.expecting_code``). It stops with
    ``update_rule_evaluation.CodeChangedDuringRun``, which names the file, when a file of ``code`` has another
    SHA-256 as a pool of worker processes is to start and when a ``load_neat_config`` finds another SHA-256 of the
    config. It also stops in a task of a worker process that has loaded a repository file with another SHA-256, one
    written after its pool started or one that ``code`` does not list. Not covered are the installed libraries and a
    file changed after this process read it and before ``code`` was read; a file that cannot be imported, written
    while the workers of a pool start, holds the check until it can be imported again (``update_rule_evaluation``).
``environment``
    the library versions, the builds and the instruction sets of the numerical libraries, the processor and the
    platform (``evolve_update_rules.environment_description``).
``thresholds``
    the constants of the three criteria and, under ``competitive_half``, the definition of the competitive half of
    criterion 1 (``COMPETITIVE_HALF_DEFINITION``).
``problem_sets``
    by task seed, the records of the ``meta_training`` and the ``held_out`` problems (``ProblemSet.record``: seeds
    and SHA-256 digests of every field of a problem that enters a score, ``evolve_update_rules.problem_digest``).
``results``
    by task seed and family, with the keys of ``FAMILY_RESULT_KEYS``:

    ``tuned_factors``
        by seed rule, the tuned learning-rate factor.
    ``grid_end_holding_the_family_optimum``
        by seed rule, ``smallest`` or ``largest`` when the factor with the lowest family mean among all factors
        that the tuning scored, valid or not, is that end of the grid, and null when it lies inside the grid.
        ``tune_seeds`` adds factors beyond an end while that end holds this optimum, so an end holds it after the
        tuning only when no factor beyond that end was left.
    ``grid_end_holding_the_tuned_factor``
        by seed rule, ``smallest`` or ``largest`` when the tuned factor is that end of the factors that the tuning
        scored, and null when it lies inside them. The tuned factor is the best valid factor (the best of all
        factors when none is valid), so an end can hold it while the lowest family mean lies inside the grid at a
        factor that is not valid; ``tune_seeds`` then adds no factor beyond that end.
    ``seed_rule_tuning``
        the tuning records of ``tune_seeds`` (``family_mean_by_factor`` holds final validation log ratios;
        ``best_factor_is_at_grid_edge`` tells whether the tuned factor is an end of the grid).
    ``reference_set``
        one entry per rule, in the order of the seed rules and then of the factors, with the keys of
        ``REFERENCE_RULE_KEYS``: ``seed_rule``, ``learning_rate_factor``, ``meta_training_family_mean``,
        ``in_competitive_half`` (whether the rule is in the competitive half of criterion 1) and, by horizon
        (``steps`` and ``long_horizon_steps``), ``held_out_family_mean`` and ``held_out_diverged_problem_count``. The
        family means are means of the final validation log ratio.
    ``rules_not_valid_on_meta_training_problems``
        the (seed rule, factor) pairs that the tuning scored and that are not valid there.
    ``tuned_seed_rules``
        by seed rule, with the keys of ``TUNED_SEED_RULE_KEYS``: ``learning_rate_factor``,
        ``valid_on_meta_training_problems``, ``in_reference_set`` and, by horizon, the held-out
        ``per_problem_final_validation_log_ratio`` and ``per_problem_diverged`` in the order of the problems.
    ``divergence_counts``
        by horizon, the number of held-out problems on which each tuned seed rule diverged (``tuned_seed_rules``)
        and the sum of these numbers over the rules of the reference set (``reference_set``).
    ``pairwise_two_sided_p_values``
        for every pair of tuned seed rules, ``rules`` and ``two_sided_p_value``.
    ``criteria``
        ``ranking`` (``reference_rule_count``, ``competitive_rule_count``, ``tuned_seed_rule_count``,
        ``spearman_rank_correlation_over_the_competitive_half``, which decides,
        ``spearman_rank_correlation_over_the_reference_set``, ``spearman_rank_correlation_over_the_tuned_seed_rules``,
        ``rule_ranked_first_on_meta_training``, ``rule_lowest_on_held_out``, ``regret`` and ``passes``),
        ``separation`` (``pair_count``, ``separated_pair_count`` and ``passes``) and ``rise_of_validation_loss``
        (``run_count``, ``rise_count``, ``rise_share`` and ``passes``).
    ``passes_as_training_family`` and ``passes_as_held_out_family``
        whether the family passes the criteria of a training family and of a held-out family at this task seed.
    ``seconds``
        wall-clock seconds of the tuning, of the held-out scoring at each horizon and in total.
``eligible_training_families`` and ``eligible_held_out_families``
    the families that pass the criteria of their role at every task seed.
``seconds``
    wall-clock seconds of the whole check.
"""

from __future__ import annotations

import argparse
import itertools
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence

import numpy as np
import torch
from scipy.stats import rankdata

REPOSITORY_DIRECTORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_DIRECTORY))

import evolve_update_rules  # noqa: E402
from update_rule_evaluation import LOG_RATIO_CAP, RuleEvaluator, RuleScore, expecting_code  # noqa: E402
from update_rule_graph import build_seed_genomes, scale_learning_rate  # noqa: E402
from update_rule_problems import PROBLEM_FAMILIES  # noqa: E402
from update_rule_statistics import LARGEST_SAMPLE_SIZE_FOR_EXACT_DISTRIBUTION, exact_signed_rank_test  # noqa: E402

logger = logging.getLogger(__name__)

# The thresholds of the three criteria were fixed before the first full run of the gate. Changing one after that
# run would let its results choose the thresholds, so they stay as they are. Criterion 1 was revised after the cost
# estimate at task seed 40 and before the first full run: it is decided over the competitive half of the reference
# set (COMPETITIVE_HALF_DEFINITION) in place of the whole reference set, with the same threshold. The results of the
# cost estimate were seen before the revision was chosen, so task seed 40 is not a default task seed
# (DEFAULT_TASK_SEEDS).
#
# Criterion 1, ranking. A run tunes the seed rules and searches by scores on meta-training problems; the criterion
# asks that the order of the meta-training means of competitive rules carry over to held-out problems of the same
# family. The correlation of independent orders over m rules has a standard deviation of 1 / sqrt(m - 1). The
# competitive half of a reference set of 45 to 105 rules holds m = 23 to 53 rules (the reference sets of the cost
# estimate held 54 to 92 rules): a standard deviation of 0.213 for 23 and 0.139 for 53 rules. 0.6 is 2.8 to 4.3
# times that standard deviation. A correlation of exactly 0.6 passes: spearman_rank_correlation computes a correlation
# of exactly 3 / 5 as 0.6.
LOWEST_RANK_CORRELATION = 0.6
# The rules of the reference set over which criterion 1 is decided (competitive_half_indices). The search compares
# competitive rules. Over the whole reference set the correlation mostly measures how the rules respond to the
# learning rate: factors far below or above the tuned one are bad on both problem sets, and at the cost estimate (task
# seed 40, 8 held-out problems) the correlation over the whole reference set was 0.947 to 0.998 for every family.
COMPETITIVE_HALF_DEFINITION = (
    "the ceil(n / 2) rules with the lowest meta-training family means of the n rules of the reference set; equal"
    " means keep the order of the reference set"
)
# Criterion 2, separation. Every pair of tuned seed rules is tested at the conventional two-sided level 0.05, without
# correction: the criterion counts rejections and compares the count with chance; it makes no claim about one pair.
SEPARATION_LEVEL = 0.05
# Without any difference between the rules, at most 45 * 0.05 = 2.25 of the 45 pairs are expected below the level
# (the exact test is conservative). The audit measured 19 to 26 separated pairs on a teacher-student prototype with 12
# problems. 10 pairs is more than four times the chance count and about half of the lowest count that prototype gave
# (19).
SMALLEST_SEPARATED_PAIR_COUNT = 10
# Criterion 3, rise of the validation loss. The criterion is meant to count runs whose validation loss grows, not runs
# whose loss has levelled off and still moves a little from step to step (on streaming problems every step uses a new
# batch), so a change of at most 1 percent is not a rise.
LARGEST_RISE_FRACTION = 0.01
# The audit measured rises in 62 to 78 percent of the runs on families with a fixed noisy training set and in 3 to 14
# percent on the others (audit finding tasks-2, correction 3). 30 percent lies between the two groups.
LARGEST_RISE_SHARE = 0.30

# The tuning of a run with --selection-objective final_validation; criteria 1 and 2 compare this score field.
TUNING_SELECTION_OBJECTIVE = "final_validation"
SCORE_FIELD = evolve_update_rules.SCORE_FIELD_BY_SELECTION_OBJECTIVE[TUNING_SELECTION_OBJECTIVE]
# Task seed 40 was used for the cost estimate of the gate (8 meta-training and 8 held-out problems per family), and its
# results were seen before criterion 1 was revised. Its meta-training problems and the first 8 held-out problems of
# every family are those of a full run at task seed 40: make_problems draws the problems of a family one after another
# from one seed, so a draw of more problems begins with the problems of a draw of fewer. The gate therefore leaves
# task seed 40 out. For the same reason it leaves out task seed 41, at which a review scored rules in a smaller run
# of the gate (3 meta-training and 7 held-out problems per family, 10 steps), and the task seeds at which reviews
# made smaller runs of the search (20 to 25, 31 and 41). Task seeds 70 to 72 and 80 to 99 stay for the pilot and
# the confirmatory runs of the search.
DEFAULT_TASK_SEEDS = (60, 61)
# Names of the two horizons in the output: the options that set them.
HORIZON_NAMES = ("steps", "long_horizon_steps")
TRAINING_FAMILY_CRITERIA = ("ranking", "separation", "rise_of_validation_loss")
HELD_OUT_FAMILY_CRITERIA = ("separation", "rise_of_validation_loss")
SCRIPT_PATH = Path(__file__).resolve().relative_to(REPOSITORY_DIRECTORY).as_posix()

# Keys of the output file; the module docstring describes each of them.
OUTPUT_KEYS = (
    "arguments",
    "code",
    "code_at_end",
    "code_changed_during_run",
    "code_differences",
    "environment",
    "thresholds",
    "problem_sets",
    "results",
    "eligible_training_families",
    "eligible_held_out_families",
    "seconds",
)
FAMILY_RESULT_KEYS = (
    "tuned_factors",
    "grid_end_holding_the_family_optimum",
    "grid_end_holding_the_tuned_factor",
    "seed_rule_tuning",
    "reference_set",
    "rules_not_valid_on_meta_training_problems",
    "tuned_seed_rules",
    "divergence_counts",
    "pairwise_two_sided_p_values",
    "criteria",
    "passes_as_training_family",
    "passes_as_held_out_family",
    "seconds",
)
REFERENCE_RULE_KEYS = (
    "seed_rule",
    "learning_rate_factor",
    "meta_training_family_mean",
    "in_competitive_half",
    "held_out_family_mean",
    "held_out_diverged_problem_count",
)
TUNED_SEED_RULE_KEYS = (
    "learning_rate_factor",
    "valid_on_meta_training_problems",
    "in_reference_set",
    "per_problem_final_validation_log_ratio",
    "per_problem_diverged",
)


# --------------------------------------------------------------------------------------------------
# The three criteria
# --------------------------------------------------------------------------------------------------
# scipy.stats.spearmanr computes Pearson's correlation of ranks held as floats. For some correlations of exactly 3 / 5
# it gives 0.5999999999999999, which would fail criterion 1, although a correlation of exactly 0.6 passes: over 26, 29,
# 51, 61, 71 or 75 values without equal ones, of the sizes up to the 90 rules of the largest competitive half (10
# seed rules with at most 18 factors each). spearman_rank_correlation therefore computes the sums of Pearson's
# correlation as integers, from twice the deviations of the ranks from their mean, which are whole numbers
# (doubled_rank_deviations). With c the sum of their products and x and y the sums of their squares, the correlation
# is c / sqrt(x y). When it is exactly 3 / 5, x y is a square number (below 2^53 for up to 90 rules), so the square
# root and the quotient are exact and the result is 0.6. Any other correlation lies at least 1 / (40 x y) from 3 / 5
# (for c >= 0, 25 c^2 - 9 x y is then a whole number other than 0): at least 4e-13 for 90 rules, far more than the
# rounding error of the quotient (about 1e-16). The comparison with LOWEST_RANK_CORRELATION is therefore exact.
def doubled_rank_deviations(values: Sequence[float]) -> List[int]:
    """Twice the deviation of the rank of each value from the mean rank (n + 1) / 2 of the n values, equal values
    sharing the mean of their ranks (``scipy.stats.rankdata``). Twice a mean rank is a whole number, so these are
    integers."""
    return [int(2 * rank) - (len(values) + 1) for rank in rankdata(values)]


def spearman_rank_correlation(first_values: Sequence[float], second_values: Sequence[float]) -> float:
    """Spearman's rank correlation: Pearson's correlation of the ranks, equal values sharing the mean of their ranks,
    as ``scipy.stats.spearmanr`` defines it; NaN for fewer than two values, when the values of one sequence are all
    equal or when a value is NaN. The sums are computed as integers (see the comment above), so a correlation of
    exactly 3 / 5 comes out as 0.6."""
    if len(first_values) != len(second_values):
        raise ValueError(f"{len(first_values)} values cannot be paired with {len(second_values)}")
    if len(first_values) < 2 or len(set(first_values)) == 1 or len(set(second_values)) == 1:
        return float("nan")
    if any(math.isnan(value) for value in itertools.chain(first_values, second_values)):
        return float("nan")
    first_deviations = doubled_rank_deviations(first_values)
    second_deviations = doubled_rank_deviations(second_values)
    product_sum = sum(
        first_deviation * second_deviation
        for first_deviation, second_deviation in zip(first_deviations, second_deviations)
    )
    first_square_sum = sum(deviation * deviation for deviation in first_deviations)
    second_square_sum = sum(deviation * deviation for deviation in second_deviations)
    return product_sum / math.sqrt(first_square_sum * second_square_sum)


def competitive_half_indices(meta_training_family_means: Sequence[float]) -> List[int]:
    """Positions in the reference set, in its order, of the rules of its competitive half: the ceil(n / 2) rules with
    the lowest meta-training family means of its n rules (``COMPETITIVE_HALF_DEFINITION``). The sort is stable, so
    equal means keep the order of the reference set: of two rules with equal means at the cut, the earlier one is in
    the competitive half."""
    competitive_rule_count = math.ceil(len(meta_training_family_means) / 2)
    indices_by_mean = sorted(
        range(len(meta_training_family_means)), key=lambda index: meta_training_family_means[index]
    )
    return sorted(indices_by_mean[:competitive_rule_count])


def ranking_criterion(
    meta_training_family_means: Sequence[float],
    held_out_family_means: Sequence[float],
    tuned_seed_rule_indices: Sequence[int] = (),
) -> Dict:
    """Criterion 1 on the family means of the reference rules, in the same order in both sequences;
    ``tuned_seed_rule_indices`` are the positions in the reference set of the tuned seed rules that are in it.

    Returns ``reference_rule_count``, ``competitive_rule_count``, ``tuned_seed_rule_count``, Spearman's rank
    correlation over the competitive half (``competitive_half_indices``), over the whole reference set and over the
    tuned seed rules (``spearman_rank_correlation_over_the_competitive_half``,
    ``spearman_rank_correlation_over_the_reference_set`` and ``spearman_rank_correlation_over_the_tuned_seed_rules``),
    ``passes`` (the correlation over the competitive half is at least ``LOWEST_RANK_CORRELATION``; false when it is
    NaN), ``competitive_half_indices``, ``index_ranked_first_on_meta_training`` (the rule with the lowest
    meta-training mean; the first of equal ones), ``index_lowest_on_held_out`` and ``regret``: the held-out mean of
    the rule ranked first minus the lowest held-out mean of the reference set. Only the correlation over the
    competitive half decides; the other two correlations and the regret are recorded. Indices are None and the regret
    is NaN without rules.
    """
    # spearman_rank_correlation refuses sequences of unequal length before a position is looked up in them
    correlation_over_the_reference_set = spearman_rank_correlation(meta_training_family_means, held_out_family_means)

    def correlation_over(indices: Sequence[int]) -> float:
        return spearman_rank_correlation(
            [meta_training_family_means[index] for index in indices],
            [held_out_family_means[index] for index in indices],
        )

    competitive_indices = competitive_half_indices(meta_training_family_means)
    correlation_over_the_competitive_half = correlation_over(competitive_indices)
    if len(meta_training_family_means) == 0:
        index_ranked_first, index_lowest, regret = None, None, float("nan")
    else:
        index_ranked_first = int(np.argmin(meta_training_family_means))
        index_lowest = int(np.argmin(held_out_family_means))
        regret = float(held_out_family_means[index_ranked_first] - held_out_family_means[index_lowest])
    return {
        "reference_rule_count": len(meta_training_family_means),
        "competitive_rule_count": len(competitive_indices),
        "tuned_seed_rule_count": len(tuned_seed_rule_indices),
        "spearman_rank_correlation_over_the_competitive_half": correlation_over_the_competitive_half,
        "spearman_rank_correlation_over_the_reference_set": correlation_over_the_reference_set,
        "spearman_rank_correlation_over_the_tuned_seed_rules": correlation_over(tuned_seed_rule_indices),
        "passes": bool(correlation_over_the_competitive_half >= LOWEST_RANK_CORRELATION),
        "competitive_half_indices": competitive_indices,
        "index_ranked_first_on_meta_training": index_ranked_first,
        "index_lowest_on_held_out": index_lowest,
        "regret": regret,
    }


def pairwise_two_sided_p_values(per_problem_values_by_rule: Dict[str, Sequence[float]]) -> List[Dict]:
    """For every pair of rules, in the order of ``itertools.combinations``, the two-sided p-value of the exact
    signed-rank test on the per-problem differences (``update_rule_statistics.exact_signed_rank_test``)."""
    return [
        {
            "rules": [first_rule, second_rule],
            "two_sided_p_value": exact_signed_rank_test(
                np.subtract(per_problem_values_by_rule[first_rule], per_problem_values_by_rule[second_rule])
            ).two_sided_p_value,
        }
        for first_rule, second_rule in itertools.combinations(per_problem_values_by_rule, 2)
    ]


def separation_criterion(two_sided_p_values: Sequence[float]) -> Dict:
    """Criterion 2 on the two-sided p-values of the pairs of tuned seed rules: ``pair_count``,
    ``separated_pair_count`` (p-values below ``SEPARATION_LEVEL``) and ``passes`` (at least
    ``SMALLEST_SEPARATED_PAIR_COUNT`` of them)."""
    separated_pair_count = sum(1 for p_value in two_sided_p_values if p_value < SEPARATION_LEVEL)
    return {
        "pair_count": len(two_sided_p_values),
        "separated_pair_count": separated_pair_count,
        "passes": separated_pair_count >= SMALLEST_SEPARATED_PAIR_COUNT,
    }


def is_rise(
    log_ratio_at_steps: float, log_ratio_at_long_horizon: float, diverged_at_steps: bool, diverged_at_long_horizon: bool
) -> bool:
    """Whether a run counts as a rise in criterion 3: it diverged at either horizon or its final validation loss at
    the long horizon is more than ``LARGEST_RISE_FRACTION`` above the one at ``--steps``.

    Both log ratios are logarithms of the final validation loss over the same initial validation loss, so the loss
    at the long horizon over the loss at ``--steps`` is exp(difference of the log ratios). The log ratio of a
    diverged run is the cap, not a loss, so divergence decides before the values are compared."""
    if diverged_at_steps or diverged_at_long_horizon:
        return True
    return log_ratio_at_long_horizon - log_ratio_at_steps > math.log(1.0 + LARGEST_RISE_FRACTION)


def rise_criterion(
    log_ratios_at_steps: Sequence[float],
    log_ratios_at_long_horizon: Sequence[float],
    diverged_at_steps: Sequence[bool],
    diverged_at_long_horizon: Sequence[bool],
) -> Dict:
    """Criterion 3 on the runs of the tuned seed rules on the held-out problems, one entry per run in each sequence:
    ``run_count``, ``rise_count`` (``is_rise``), ``rise_share`` (NaN without runs) and ``passes`` (the share is at
    most ``LARGEST_RISE_SHARE``; false without runs)."""
    sequences_of_the_runs = (
        log_ratios_at_steps,
        log_ratios_at_long_horizon,
        diverged_at_steps,
        diverged_at_long_horizon,
    )
    if len({len(sequence) for sequence in sequences_of_the_runs}) != 1:
        raise ValueError("every run needs its log ratio and whether it diverged at both horizons")
    run_count = len(log_ratios_at_steps)
    rise_count = sum(1 for values_of_one_run in zip(*sequences_of_the_runs) if is_rise(*values_of_one_run))
    rise_share = rise_count / run_count if run_count else float("nan")
    return {
        "run_count": run_count,
        "rise_count": rise_count,
        "rise_share": rise_share,
        "passes": bool(run_count > 0 and rise_share <= LARGEST_RISE_SHARE),
    }


def rise_criterion_of_scores(scores_at_steps: Sequence[RuleScore], scores_at_long_horizon: Sequence[RuleScore]) -> Dict:
    """Criterion 3 on the scores of the tuned seed rules on the held-out problems at ``--steps`` and at
    ``--long-horizon-steps``, with the rules in the same order at both horizons: one run for every rule and
    problem."""

    def values_of_every_run(scores: Sequence[RuleScore], field_name: str) -> List:
        return [value for score in scores for value in getattr(score, field_name)]

    return rise_criterion(
        values_of_every_run(scores_at_steps, "per_problem_final_validation_log_ratio"),
        values_of_every_run(scores_at_long_horizon, "per_problem_final_validation_log_ratio"),
        values_of_every_run(scores_at_steps, "per_problem_diverged"),
        values_of_every_run(scores_at_long_horizon, "per_problem_diverged"),
    )


def passes_criteria(criteria: Dict[str, Dict], criterion_names: Sequence[str]) -> bool:
    """Whether every criterion of ``criterion_names`` in ``criteria`` (by name, each with ``passes``) passes."""
    return all(criteria[criterion_name]["passes"] for criterion_name in criterion_names)


def eligible_families(criteria_by_task_seed_and_family: Dict, criterion_names: Sequence[str]) -> List[str]:
    """The families that pass every criterion of ``criterion_names`` at every task seed, in the order of the families
    of the first task seed. ``criteria_by_task_seed_and_family[task_seed][family]`` holds the criteria by name."""
    if not criteria_by_task_seed_and_family:
        return []
    families = list(next(iter(criteria_by_task_seed_and_family.values())))
    return [
        family
        for family in families
        if all(
            passes_criteria(criteria_by_family[family], criterion_names)
            for criteria_by_family in criteria_by_task_seed_and_family.values()
        )
    ]


# --------------------------------------------------------------------------------------------------
# Tuning and scoring one family
# --------------------------------------------------------------------------------------------------
class ScoredFactor(NamedTuple):
    """One (seed rule, learning-rate factor) that the tuning scored, with its score on the meta-training problems."""

    seed_rule: str
    learning_rate_factor: float
    genome: object
    meta_training_score: RuleScore


def grid_end_holding_the_family_optimum(tuning_record: Dict, family: str) -> Optional[str]:
    """``smallest`` or ``largest`` when the factor with the lowest family mean in a seed rule's tuning record, among
    all factors that the tuning scored, valid or not, is that end of the grid; None when it lies inside the grid.

    This is the test by which ``tune_seeds`` extends the grid, on the family means that the record holds; of equal
    means the smallest factor counts, as there."""
    family_mean_by_factor = {
        float(factor): family_mean for factor, family_mean in tuning_record["family_mean_by_factor"][family].items()
    }
    factors = sorted(family_mean_by_factor)
    best_factor = min(factors, key=lambda factor: family_mean_by_factor[factor])
    if best_factor == factors[0]:
        return "smallest"
    if best_factor == factors[-1]:
        return "largest"
    return None


def grid_end_holding_the_tuned_factor(tuning_record: Dict) -> Optional[str]:
    """``smallest`` or ``largest`` when the tuned factor of a seed rule's tuning record (``best_factor``) is that end
    of the factors that the tuning scored; None when it lies inside them. ``best_factor_is_at_grid_edge`` of the
    record tells whether an end holds the tuned factor, not which one."""
    factors = sorted(float(factor) for factor in tuning_record["selection_value_by_factor"])
    tuned_factor = float(tuning_record["best_factor"])
    if tuned_factor == factors[0]:
        return "smallest"
    if tuned_factor == factors[-1]:
        return "largest"
    return None


def check_runs_of_the_tuned_seed_rules(
    family: str, tuned_seed_scores: Dict[str, Dict[str, RuleScore]], held_out_problem_count: int
) -> None:
    """Raise RuntimeError unless every tuned seed rule has a final validation log ratio and a divergence flag for
    every held-out problem at both horizons (``tuned_seed_scores[horizon_name][seed_rule]``).

    ``update_rule_evaluation.score_rule`` gives a rule that could not be run a score without per-problem values.
    Criterion 2 pairs the values of two rules problem by problem and criterion 3 counts one run per rule and
    problem. Without this check such a rule ends the check with a ValueError about sequences of unequal length, from
    numpy in criterion 2 or from ``rise_criterion``, and ``rise_criterion_of_scores`` on its own leaves the runs of
    a rule without values at both horizons out of its count."""
    for horizon_name, score_by_seed_rule in tuned_seed_scores.items():
        for seed_rule, score in score_by_seed_rule.items():
            value_count = len(score.per_problem_final_validation_log_ratio)
            flag_count = len(score.per_problem_diverged)
            if value_count != held_out_problem_count or flag_count != held_out_problem_count:
                raise RuntimeError(
                    f"the tuned seed rule {seed_rule} could not be run on the {held_out_problem_count} held-out"
                    f" problems of {family} at --{horizon_name.replace('_', '-')}: its score holds {value_count} final"
                    f" validation log ratios and {flag_count} divergence flags; criteria 2 and 3 need one run per"
                    " problem"
                )


def final_validation_family_mean(score: RuleScore, family: str) -> float:
    """The family mean of the final validation log ratio; the cap for a rule that could not be run."""
    if family not in score.family_means:
        return LOG_RATIO_CAP
    return score.family_means[family][SCORE_FIELD]


def factors_scored_by_the_tuning(
    genome_config, seed_tuning: evolve_update_rules.SeedTuning, meta_training_evaluator: RuleEvaluator
) -> List[ScoredFactor]:
    """Every (seed rule, learning-rate factor) that ``tune_seeds`` scored, in the order of the seed rules and then of
    the factors, with its score on the meta-training problems.

    The genomes are built as ``tune_seeds`` builds them, so the evaluator returns the scores it stored during the
    tuning; a rule that it would have to run is an error, because the tuning did not score it."""
    seed_genomes = build_seed_genomes(genome_config)
    seed_factor_pairs = [
        (seed_rule, learning_rate_factor)
        for seed_rule, tuning_record in seed_tuning.tuning_record_by_seed_rule.items()
        for learning_rate_factor in sorted(float(factor) for factor in tuning_record["selection_value_by_factor"])
    ]
    genomes = [
        scale_learning_rate(seed_genomes[seed_rule], learning_rate_factor)
        for seed_rule, learning_rate_factor in seed_factor_pairs
    ]
    rules_run_before = meta_training_evaluator.rules_run
    scores = meta_training_evaluator.score_many(genomes)
    if meta_training_evaluator.rules_run != rules_run_before:
        raise RuntimeError(
            f"{meta_training_evaluator.rules_run - rules_run_before} (seed rule, factor) pairs of the tuning records"
            " were not scored by the tuning"
        )
    return [
        ScoredFactor(seed_rule, learning_rate_factor, genome, score)
        for (seed_rule, learning_rate_factor), genome, score in zip(seed_factor_pairs, genomes, scores)
    ]


def check_family(
    family: str,
    meta_training_problems: Sequence,
    held_out_problems: Sequence,
    args: argparse.Namespace,
    genome_config,
) -> Dict:
    """Tune the seed rules on the meta-training problems of one family, score the reference set and the tuned seed
    rules on its held-out problems at both horizons and decide the three criteria; return the record of
    ``FAMILY_RESULT_KEYS``."""
    family_start_time = time.perf_counter()
    seconds: Dict[str, float] = {}
    with RuleEvaluator(meta_training_problems, args.steps, args.workers) as meta_training_evaluator:
        seed_tuning = evolve_update_rules.tune_seeds(
            genome_config, meta_training_evaluator, TUNING_SELECTION_OBJECTIVE, extend_grid=True
        )
        scored_factors = factors_scored_by_the_tuning(genome_config, seed_tuning, meta_training_evaluator)
    seconds["tuning"] = time.perf_counter() - family_start_time
    reference_set = [scored_factor for scored_factor in scored_factors if scored_factor.meta_training_score.valid]
    seed_rules = list(seed_tuning.tuned_seeds)
    tuned_factors = {
        seed_rule: seed_tuning.tuning_record_by_seed_rule[seed_rule]["best_factor"] for seed_rule in seed_rules
    }
    meta_training_score_by_pair = {
        (scored_factor.seed_rule, scored_factor.learning_rate_factor): scored_factor.meta_training_score
        for scored_factor in scored_factors
    }

    # The tuned seed rules are scored after the reference set; the evaluator runs each rule once.
    genomes_to_score = [scored_factor.genome for scored_factor in reference_set]
    genomes_to_score += [seed_tuning.tuned_seeds[seed_rule] for seed_rule in seed_rules]
    reference_scores: Dict[str, List[RuleScore]] = {}
    tuned_seed_scores: Dict[str, Dict[str, RuleScore]] = {}
    for horizon_name in HORIZON_NAMES:
        stage_start_time = time.perf_counter()
        with RuleEvaluator(held_out_problems, getattr(args, horizon_name), args.workers) as held_out_evaluator:
            scores = held_out_evaluator.score_many(genomes_to_score)
        seconds[f"held_out_scoring_at_{horizon_name}"] = time.perf_counter() - stage_start_time
        reference_scores[horizon_name] = scores[: len(reference_set)]
        tuned_seed_scores[horizon_name] = dict(zip(seed_rules, scores[len(reference_set) :]))
    check_runs_of_the_tuned_seed_rules(family, tuned_seed_scores, len(held_out_problems))

    reference_pairs = [(scored_factor.seed_rule, scored_factor.learning_rate_factor) for scored_factor in reference_set]
    # Positions in the reference set of the tuned seed rules that are in it: those valid on the meta-training problems.
    tuned_seed_rule_indices = [
        reference_pairs.index((seed_rule, tuned_factors[seed_rule]))
        for seed_rule in seed_rules
        if (seed_rule, tuned_factors[seed_rule]) in reference_pairs
    ]
    ranking = ranking_criterion(
        [final_validation_family_mean(scored_factor.meta_training_score, family) for scored_factor in reference_set],
        [final_validation_family_mean(score, family) for score in reference_scores["steps"]],
        tuned_seed_rule_indices,
    )
    competitive_indices = set(ranking.pop("competitive_half_indices"))

    def reference_rule(index: Optional[int]) -> Optional[Dict]:
        if index is None:
            return None
        return {
            "seed_rule": reference_set[index].seed_rule,
            "learning_rate_factor": reference_set[index].learning_rate_factor,
        }

    ranking["rule_ranked_first_on_meta_training"] = reference_rule(ranking.pop("index_ranked_first_on_meta_training"))
    ranking["rule_lowest_on_held_out"] = reference_rule(ranking.pop("index_lowest_on_held_out"))

    def per_problem_values(horizon_name: str, seed_rule: str) -> List[float]:
        return tuned_seed_scores[horizon_name][seed_rule].per_problem_final_validation_log_ratio

    pairwise_p_values = pairwise_two_sided_p_values(
        {seed_rule: per_problem_values("steps", seed_rule) for seed_rule in seed_rules}
    )
    separation = separation_criterion([entry["two_sided_p_value"] for entry in pairwise_p_values])
    rise = rise_criterion_of_scores(
        [tuned_seed_scores["steps"][seed_rule] for seed_rule in seed_rules],
        [tuned_seed_scores["long_horizon_steps"][seed_rule] for seed_rule in seed_rules],
    )
    criteria = {"ranking": ranking, "separation": separation, "rise_of_validation_loss": rise}
    seconds["total"] = time.perf_counter() - family_start_time
    return {
        "tuned_factors": tuned_factors,
        "grid_end_holding_the_family_optimum": {
            seed_rule: grid_end_holding_the_family_optimum(seed_tuning.tuning_record_by_seed_rule[seed_rule], family)
            for seed_rule in seed_rules
        },
        "grid_end_holding_the_tuned_factor": {
            seed_rule: grid_end_holding_the_tuned_factor(seed_tuning.tuning_record_by_seed_rule[seed_rule])
            for seed_rule in seed_rules
        },
        "seed_rule_tuning": seed_tuning.tuning_record_by_seed_rule,
        "reference_set": [
            {
                "seed_rule": scored_factor.seed_rule,
                "learning_rate_factor": scored_factor.learning_rate_factor,
                "meta_training_family_mean": final_validation_family_mean(scored_factor.meta_training_score, family),
                "in_competitive_half": index in competitive_indices,
                "held_out_family_mean": {
                    horizon_name: final_validation_family_mean(reference_scores[horizon_name][index], family)
                    for horizon_name in HORIZON_NAMES
                },
                "held_out_diverged_problem_count": {
                    horizon_name: reference_scores[horizon_name][index].diverged_problem_count
                    for horizon_name in HORIZON_NAMES
                },
            }
            for index, scored_factor in enumerate(reference_set)
        ],
        "rules_not_valid_on_meta_training_problems": [
            {"seed_rule": scored_factor.seed_rule, "learning_rate_factor": scored_factor.learning_rate_factor}
            for scored_factor in scored_factors
            if not scored_factor.meta_training_score.valid
        ],
        "tuned_seed_rules": {
            seed_rule: {
                "learning_rate_factor": tuned_factors[seed_rule],
                "valid_on_meta_training_problems": meta_training_score_by_pair[
                    (seed_rule, tuned_factors[seed_rule])
                ].valid,
                "in_reference_set": (seed_rule, tuned_factors[seed_rule]) in reference_pairs,
                "per_problem_final_validation_log_ratio": {
                    horizon_name: per_problem_values(horizon_name, seed_rule) for horizon_name in HORIZON_NAMES
                },
                "per_problem_diverged": {
                    horizon_name: tuned_seed_scores[horizon_name][seed_rule].per_problem_diverged
                    for horizon_name in HORIZON_NAMES
                },
            }
            for seed_rule in seed_rules
        },
        "divergence_counts": {
            horizon_name: {
                "tuned_seed_rules": {
                    seed_rule: tuned_seed_scores[horizon_name][seed_rule].diverged_problem_count
                    for seed_rule in seed_rules
                },
                "reference_set": sum(score.diverged_problem_count for score in reference_scores[horizon_name]),
            }
            for horizon_name in HORIZON_NAMES
        },
        "pairwise_two_sided_p_values": pairwise_p_values,
        "criteria": criteria,
        "passes_as_training_family": passes_criteria(criteria, TRAINING_FAMILY_CRITERIA),
        "passes_as_held_out_family": passes_criteria(criteria, HELD_OUT_FAMILY_CRITERIA),
        "seconds": seconds,
    }


# --------------------------------------------------------------------------------------------------
# Arguments, report and main
# --------------------------------------------------------------------------------------------------
def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default_task_seeds_text = " ".join(str(task_seed) for task_seed in DEFAULT_TASK_SEEDS)
    parser.add_argument(
        "--task-seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_TASK_SEEDS),
        help=f"Task seeds whose problems are checked; default: {default_task_seeds_text}, which no earlier run of the"
        " gate or of the search used. Task seeds 70 to 72 and 80 to 99 stay for the pilot and the confirmatory runs of"
        " the search.",
    )
    parser.add_argument(
        "--families",
        nargs="+",
        choices=sorted(PROBLEM_FAMILIES),
        default=list(PROBLEM_FAMILIES),
        help="Families to check; default: every family of update_rule_problems.PROBLEM_FAMILIES.",
    )
    parser.add_argument(
        "--meta-training-problems",
        type=int,
        default=8,
        help="Meta-training problems per family, on which the seed rules are tuned.",
    )
    parser.add_argument(
        "--held-out-problems",
        type=int,
        default=40,
        help=f"Held-out problems per family, at most {LARGEST_SAMPLE_SIZE_FOR_EXACT_DISTRIBUTION}; criterion 2 needs at"
        " least 6.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=30,
        help="Training steps of the tuning, of criteria 1 and 2 and of the first horizon of criterion 3.",
    )
    parser.add_argument(
        "--long-horizon-steps",
        type=int,
        default=150,
        help="Training steps of the second horizon of criterion 3; more than --steps.",
    )
    parser.add_argument("--workers", type=int, default=1, help="Worker processes that score rules.")
    parser.add_argument("--output", required=True, help="Path of the JSON file; an existing file is refused.")
    return parser


def check_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> argparse.Namespace:
    """``parser.error`` on a bad argument. The horizons are checked against the streaming problems by
    ``evolve_update_rules.check_horizons`` after the problems are drawn."""
    for option_name, values in (("--task-seeds", args.task_seeds), ("--families", args.families)):
        repeated_values = sorted({value for value in values if values.count(value) > 1})
        if repeated_values:
            parser.error(f"{option_name} names {repeated_values} more than once")
    for option_name, value in (
        ("--steps", args.steps),
        ("--long-horizon-steps", args.long_horizon_steps),
        ("--meta-training-problems", args.meta_training_problems),
        ("--held-out-problems", args.held_out_problems),
        ("--workers", args.workers),
    ):
        if value < 1:
            parser.error(f"{option_name} must be at least 1, not {value}")
    if args.long_horizon_steps <= args.steps:
        parser.error(
            f"--long-horizon-steps ({args.long_horizon_steps}) must be more than --steps ({args.steps}): criterion 3"
            " compares the final validation loss at the two horizons"
        )
    if args.held_out_problems > LARGEST_SAMPLE_SIZE_FOR_EXACT_DISTRIBUTION:
        parser.error(
            f"--held-out-problems must be at most {LARGEST_SAMPLE_SIZE_FOR_EXACT_DISTRIBUTION}, the largest number of"
            f" differences for which the exact signed-rank test is computed, not {args.held_out_problems}"
        )
    for task_seed in args.task_seeds:
        if not 0 <= task_seed <= evolve_update_rules.LARGEST_TASK_SEED:
            parser.error(
                f"--task-seeds must lie between 0 and {evolve_update_rules.LARGEST_TASK_SEED}, not {task_seed}"
            )
    if os.path.exists(args.output):
        parser.error(f"--output {args.output} exists; choose another path or remove the file")
    return args


def _verdict(passes: bool) -> str:
    return "PASS" if passes else "FAIL"


def _three_decimals_or_none(value: Optional[float]) -> str:
    return "none" if value is None or math.isnan(value) else f"{value:.3f}"


def _three_or_more_decimals_or_none(value: Optional[float], threshold: float) -> str:
    """The value with three decimals, or with as many more as it takes to tell it from ``threshold`` when it is not the
    threshold and three decimals show it as the threshold; "none" for a missing value. 17 decimals tell any two floats
    between 0.1 and 1 apart. A correlation just below the threshold of criterion 1 then never reads as the threshold on
    a FAIL line, nor one just above it on a PASS line."""
    if value is None or math.isnan(value):
        return "none"
    decimal_count = 3
    while (
        value != threshold and decimal_count < 17 and f"{value:.{decimal_count}f}" == f"{threshold:.{decimal_count}f}"
    ):
        decimal_count += 1
    return f"{value:.{decimal_count}f}"


def verdict_lines(results: Dict[int, Dict[str, Dict]]) -> List[str]:
    """One line per task seed, family and criterion."""
    lines = []
    for task_seed, results_by_family in results.items():
        for family, family_result in results_by_family.items():
            ranking = family_result["criteria"]["ranking"]
            separation = family_result["criteria"]["separation"]
            rise = family_result["criteria"]["rise_of_validation_loss"]
            prefix = f"task seed {task_seed}  {family:<32}"
            deciding_correlation = _three_or_more_decimals_or_none(
                ranking["spearman_rank_correlation_over_the_competitive_half"], LOWEST_RANK_CORRELATION
            )
            lines.append(
                f"{prefix}  ranking     {_verdict(ranking['passes'])}  Spearman {deciding_correlation} over the"
                f" competitive half, {ranking['competitive_rule_count']} of {ranking['reference_rule_count']} reference"
                f" rules (at least {LOWEST_RANK_CORRELATION}); regret {_three_decimals_or_none(ranking['regret'])}"
            )
            lines.append(
                f"{prefix}  separation  {_verdict(separation['passes'])}  {separation['separated_pair_count']} of"
                f" {separation['pair_count']} pairs at two-sided p below {SEPARATION_LEVEL} (at least"
                f" {SMALLEST_SEPARATED_PAIR_COUNT})"
            )
            lines.append(
                f"{prefix}  rise        {_verdict(rise['passes'])}  {rise['rise_count']} of {rise['run_count']} runs"
                f" rise, a share of {_three_decimals_or_none(rise['rise_share'])} (at most {LARGEST_RISE_SHARE})"
            )
    return lines


def check_problem_families(args: argparse.Namespace, parser: argparse.ArgumentParser) -> Dict:
    """Run the gate of the module docstring with checked arguments, write ``--output`` and return its contents.

    The check expects the code of its start record until it ends, also when it raises
    (``evolve_update_rules.code_expectation`` and ``update_rule_evaluation.expecting_code``)."""
    start_time = time.perf_counter()
    output_directory = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(output_directory, exist_ok=True)
    source_files = sorted(set(evolve_update_rules.loaded_source_files()) | {SCRIPT_PATH})
    code = evolve_update_rules.code_state(evolve_update_rules.DEFAULT_CONFIG_FILE, source_files)
    with expecting_code(evolve_update_rules.code_expectation(code)):
        return _check_problem_families_with_the_code_record(args, parser, start_time, source_files, code)


def _check_problem_families_with_the_code_record(
    args: argparse.Namespace, parser: argparse.ArgumentParser, start_time: float, source_files: List[str], code: Dict
) -> Dict:
    """``check_problem_families`` after the code record ``code`` of ``source_files`` is read."""
    genome_config = evolve_update_rules.load_neat_config().genome_config
    smallest_two_sided_p_value = 2.0 ** (1 - args.held_out_problems)
    if smallest_two_sided_p_value >= SEPARATION_LEVEL:
        logger.warning(
            "with %d held-out problems no two-sided p-value is below %g, so criterion 2 fails for every family",
            args.held_out_problems,
            smallest_two_sided_p_value,
        )
    problem_set_records: Dict[int, Dict] = {}
    results: Dict[int, Dict[str, Dict]] = {}
    for task_seed in args.task_seeds:
        problem_sets = evolve_update_rules.draw_problem_sets(
            args.families, [], args.meta_training_problems, 0, args.held_out_problems, 0, task_seed
        )
        evolve_update_rules.check_horizons(
            parser, args, problem_sets["meta_training"].problems + problem_sets["held_out"].problems
        )
        problem_set_records[task_seed] = {
            set_name: problem_sets[set_name].record() for set_name in ("meta_training", "held_out")
        }
        results[task_seed] = {}
        for family in args.families:
            results[task_seed][family] = check_family(
                family,
                problem_sets["meta_training"].problems_of_family(family),
                problem_sets["held_out"].problems_of_family(family),
                args,
                genome_config,
            )
            logger.info(
                "task seed %d, %s: %d reference rules, checked in %.0fs",
                task_seed,
                family,
                results[task_seed][family]["criteria"]["ranking"]["reference_rule_count"],
                results[task_seed][family]["seconds"]["total"],
            )
    criteria_by_task_seed_and_family = {
        task_seed: {family: family_result["criteria"] for family, family_result in results_by_family.items()}
        for task_seed, results_by_family in results.items()
    }
    code_at_end = evolve_update_rules.code_state(evolve_update_rules.DEFAULT_CONFIG_FILE, source_files)
    differences = evolve_update_rules.code_differences(code, code_at_end)
    if differences:
        logger.warning("the code changed during the check: %s", ", ".join(differences))
    output = {
        "arguments": vars(args),
        "code": code,
        "code_at_end": code_at_end,
        "code_changed_during_run": bool(differences),
        "code_differences": differences,
        "environment": evolve_update_rules.environment_description(),
        "thresholds": {
            "lowest_rank_correlation": LOWEST_RANK_CORRELATION,
            "competitive_half": COMPETITIVE_HALF_DEFINITION,
            "separation_level": SEPARATION_LEVEL,
            "smallest_separated_pair_count": SMALLEST_SEPARATED_PAIR_COUNT,
            "largest_rise_fraction": LARGEST_RISE_FRACTION,
            "largest_rise_share": LARGEST_RISE_SHARE,
        },
        "problem_sets": problem_set_records,
        "results": results,
        "eligible_training_families": eligible_families(criteria_by_task_seed_and_family, TRAINING_FAMILY_CRITERIA),
        "eligible_held_out_families": eligible_families(criteria_by_task_seed_and_family, HELD_OUT_FAMILY_CRITERIA),
        "seconds": time.perf_counter() - start_time,
    }
    evolve_update_rules.write_json(args.output, output)
    for line in verdict_lines(results):
        print(line)
    print(f"eligible training families: {', '.join(output['eligible_training_families']) or 'none'}")
    print(f"eligible held-out families: {', '.join(output['eligible_held_out_families']) or 'none'}")
    return output


def main(argument_list: Optional[Sequence[str]] = None) -> Dict:
    """Run from the command line, or from ``argument_list`` in place of ``sys.argv[1:]``; return the output."""
    parser = build_argument_parser()
    args = check_arguments(parser, parser.parse_args(argument_list))
    return check_problem_families(args, parser)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    # The models have a few hundred parameters: more intra-op threads cannot make a step faster.
    torch.set_num_threads(1)
    main()
