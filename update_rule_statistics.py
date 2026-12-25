"""Statistics for comparing update rules on the same problems and for summarizing several runs.

Every comparison is paired: both rules ran on the same problems from the same initial parameters. A difference
is the candidate's value on a problem minus the baseline's. The values are log loss ratios (lower is better),
so a negative difference means that the candidate ended lower on that problem. A difference is exactly zero
when both rules reach the floor or both diverge on a problem, and on every problem when the two rules make the
same updates.

One comparison, with the problems as the unit. Test and estimate refer to the same quantity and both use
ranks, so the value given to a failed problem (the cap on a diverged run) counts only through its order.

* ``exact_signed_rank_test`` is the Wilcoxon signed-rank test (Wilcoxon 1945) with Pratt's treatment of zero
  differences (Pratt 1959): the absolute differences are ranked with the zeros included, tied values share the
  mean of their ranks and the ranks of the zeros are then left out of both rank sums. The p-values come from
  the exact null distribution given the observed absolute differences, for every pattern of zeros and ties
  and for every sample size up to ``LARGEST_SAMPLE_SIZE_FOR_EXACT_DISTRIBUTION``; a larger sample is refused,
  not approximated. No normal approximation and no random permutation is used. The function returns both
  one-sided p-values, the two-sided one, both rank sums and the numbers of negative, positive and zero
  differences.
* ``hodges_lehmann_estimate`` is the median of the Walsh averages (the means of all pairs of differences, each
  difference also paired with itself). It is the estimate of location that belongs to the signed-rank test
  (Hodges and Lehmann 1963). Its confidence interval holds the shifts that the test does not reject, and the
  confidence level that the interval reaches is returned with it.
* ``compare_candidate_with_baseline`` returns both of them for a candidate and a baseline as data that can be
  written to JSON, with the share of problems on which the candidate is lower. The mean difference and a
  bootstrap interval for it are added as a description only, under a key that says that the mean depends on
  the cap: a few failed problems can decide its sign, so it is kept apart from every p-value.

Several tests.

* ``intersection_union_p_value`` is the p-value of a claim that holds only when every one of several tests
  rejects, for example "the candidate is lower in every problem family" or "lower than every baseline". This
  is the intersection-union test: each part is tested by itself and the claim is accepted only if every part
  passes its test (Berger 1982). Each single test is made at the full level, because a false claim has a part
  whose null hypothesis is true, and the test of that part rejects with a probability of at most the level.
  The smallest level at which the claim is accepted is therefore the largest of the single p-values. The
  single tests have to be one-sided in the direction of the claim.
* ``holm_adjusted_p_values`` is Holm's step-down adjustment for a family of p-values. It keeps the probability
  of one or more false rejections at the level for any combination of true hypotheses (Holm 1979).

Several runs, with one value for each task seed as the unit.

* ``exact_sign_test`` is the exact binomial test on the signs of the values, with both one-sided p-values, the
  two-sided one and the numbers of negative, positive and zero values.
* ``median_with_order_statistic_interval`` is the median with the confidence interval between two order
  statistics (Thompson 1936), which needs no assumption about the shape of the distribution, and the
  confidence level that the interval reaches. A sample too small for the requested level gets no interval: at
  0.95 that is every sample of fewer than 6 values.

Old functions. ``paired_comparison``, ``wilcoxon_test``, ``wilcoxon_two_sided_p_value``,
``sign_test_two_sided_p_value`` and ``largest_p_value`` are kept unchanged until their callers have moved to
the functions above; then they are removed. Today ``evolve_update_rules.py`` imports ``paired_comparison``
and ``largest_p_value`` and ``scripts/summarize_update_rule_runs.py`` imports ``wilcoxon_test`` and
``sign_test_two_sided_p_value``; nothing imports ``wilcoxon_two_sided_p_value``. Their weaknesses are the
reason for the new functions. ``paired_comparison`` puts a mean difference next to a signed-rank p-value
although the two can point in opposite directions. ``wilcoxon_test`` uses the exact null distribution only for
at most ``LARGEST_SAMPLE_FOR_EXACT_WILCOXON`` pairs without zeros and ties. Otherwise it uses the normal
approximation of scipy without continuity correction, with mean and variance adjusted for the dropped ranks of
the zeros (Cureton 1967); with few nonzero differences that approximation gives p-values that are too small.
It also asks scipy for that approximation under the old name ``"approx"``. ``sign_test_two_sided_p_value``
has no one-sided p-value. ``largest_p_value`` ignores a NaN unless it comes first.

``holm_adjusted_p_values`` and ``bootstrap_mean_interval`` are imported by those callers too and stay, because
the new functions use them. ``holm_adjusted_p_values`` now refuses a NaN and a value outside the range from 0
to 1; its result for every other input is the same as before.

References

Berger, R. L. (1982). Multiparameter Hypothesis Testing and Acceptance Sampling. Technometrics 24(4), 295-300.

Cureton, E. E. (1967). The Normal Approximation to the Signed-Rank Sampling Distribution When Zero Differences
are Present. Journal of the American Statistical Association 62(319), 1068-1069.

Hodges, J. L. and Lehmann, E. L. (1963). Estimates of Location Based on Rank Tests. The Annals of Mathematical
Statistics 34(2), 598-611.

Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. Scandinavian Journal of Statistics
6(2), 65-70.

Pratt, J. W. (1959). Remarks on Zeros and Ties in the Wilcoxon Signed Rank Procedures. Journal of the American
Statistical Association 54(287), 655-667.

Thompson, W. R. (1936). On Confidence Ranges for the Median and Other Expectation Distributions for Populations
of Unknown Distribution Form. The Annals of Mathematical Statistics 7(3), 122-128.

Wilcoxon, F. (1945). Individual Comparisons by Ranking Methods. Biometrics Bulletin 1(6), first page 80.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest, wilcoxon

DEFAULT_CONFIDENCE = 0.95
BOOTSTRAP_RESAMPLE_COUNT = 10_000
BOOTSTRAP_CONFIDENCE = 0.95
# The exact null distribution of the signed-rank statistic is counted with integers: one count of up to n bits
# for each possible rank sum, and n differences have about n squared possible rank sums. Time and memory
# therefore grow about with the cube of n. For 1000 differences with ties the test takes about half a minute and
# 400 megabytes, so larger samples are refused. No approximation takes their place.
LARGEST_SAMPLE_SIZE_FOR_EXACT_DISTRIBUTION = 1000
# Only the old ``wilcoxon_test`` uses this limit.
LARGEST_SAMPLE_FOR_EXACT_WILCOXON = 50


# --------------------------------------------------------------------------------------------------
# Checks of the input
# --------------------------------------------------------------------------------------------------
def _finite_values(values: Sequence[float], description: str) -> np.ndarray:
    """``values`` as a one-dimensional array of floats; ValueError when one of them is NaN or infinite."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{description} must be one sequence of numbers, not an array of shape {array.shape}")
    is_finite = np.isfinite(array)
    if not is_finite.all():
        raise ValueError(f"{description} must be finite numbers: {int((~is_finite).sum())} of {array.size} are not")
    return array


def _checked_confidence(confidence: float) -> float:
    confidence = float(confidence)
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"the confidence level must lie between 0 and 1, not at {confidence}")
    return confidence


def _checked_p_values(p_values: Sequence[float]) -> List[float]:
    """The p-values as floats; ValueError when one of them is missing (NaN or None) or lies outside 0 to 1."""
    array = np.asarray(p_values, dtype=float)  # None becomes NaN
    if array.ndim != 1:
        raise ValueError(f"the p-values must be one sequence of numbers, not an array of shape {array.shape}")
    checked = array.tolist()
    for position, p_value in enumerate(checked):
        if not 0.0 <= p_value <= 1.0:  # false for NaN too
            raise ValueError(f"a p-value must lie between 0 and 1: found {p_value} at position {position}")
    return checked


def _refuse_sample_too_large_for_exact_distribution(sample_size: int) -> None:
    if sample_size > LARGEST_SAMPLE_SIZE_FOR_EXACT_DISTRIBUTION:
        raise ValueError(
            f"the exact null distribution of the signed-rank statistic is not computed for {sample_size} values:"
            " its time and memory grow about with the cube of the sample size and the largest sample allowed is"
            f" LARGEST_SAMPLE_SIZE_FOR_EXACT_DISTRIBUTION = {LARGEST_SAMPLE_SIZE_FOR_EXACT_DISTRIBUTION}"
        )


# --------------------------------------------------------------------------------------------------
# Counting equally likely outcomes
# --------------------------------------------------------------------------------------------------
def _doubled_mean_ranks(absolute_values: np.ndarray) -> np.ndarray:
    """Twice the rank of every value, as integers; equal values share the mean of the ranks they occupy."""
    _, group_of_value, group_sizes = np.unique(absolute_values, return_inverse=True, return_counts=True)
    smaller_values = np.cumsum(group_sizes) - group_sizes
    # a group of g equal values above s smaller ones occupies the ranks s + 1 to s + g, whose mean is s + (g + 1) / 2
    doubled_mean_rank_of_group = 2 * smaller_values + group_sizes + 1
    return doubled_mean_rank_of_group[group_of_value]


def _sign_assignment_counts_by_positive_sum(ranks: Iterable[int]) -> List[int]:
    """Entry ``s``: in how many ways the ranks can be given signs so that the positive ones add up to ``s``.

    The ranks are positive integers. One rank is added at a time: every assignment so far continues with a
    negative sign, which leaves the sum where it is, or with a positive sign, which moves the sum up by the rank.
    The counts are Python integers, so nothing is rounded.
    """
    counts = [1]
    for rank in sorted(ranks):
        padding = [0] * rank
        counts = [sum_stays + sum_moves for sum_stays, sum_moves in zip(counts + padding, padding + counts)]
    return counts


def _binomial_coefficients(trial_count: int) -> Iterator[int]:
    """The number of ways to have 0, 1, ..., ``trial_count`` successes in ``trial_count`` trials, in that order."""
    coefficient = 1
    for success_count in range(trial_count + 1):
        yield coefficient
        coefficient = coefficient * (trial_count - success_count) // (success_count + 1)


def _order_statistic_interval(
    sorted_points: np.ndarray, outcome_counts: Iterable[int], outcome_total: int, confidence: float
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Lower end, upper end and confidence level of the interval between two order statistics of the points.

    ``outcome_counts`` lists, for k = 0, 1, ..., the number of equally likely outcomes in which exactly k of the
    points lie below the quantity that the interval is meant to cover; ``outcome_total`` is the number of all
    outcomes. The distribution of k is symmetric. The interval from the c-th smallest to the c-th largest point
    misses the quantity when fewer than c points lie below it or fewer than c above it, which has twice the
    probability of fewer than c below. The function uses the largest c for which that probability is at most
    ``1 - confidence`` and returns one minus the probability as the confidence level that is reached. When
    even the interval over all points (c = 1) misses too often it returns three times None.
    """
    allowed_probability_below = (1 - Fraction(confidence)) / 2
    largest_allowed_outcome_count = (
        allowed_probability_below.numerator * outcome_total // allowed_probability_below.denominator
    )
    rank_from_each_end = 0
    outcomes_with_fewer_points_below = 0
    cumulative_outcome_count = 0
    for points_below, outcome_count in enumerate(outcome_counts):
        cumulative_outcome_count += outcome_count
        if cumulative_outcome_count > largest_allowed_outcome_count:
            break
        rank_from_each_end = points_below + 1
        outcomes_with_fewer_points_below = cumulative_outcome_count
    if rank_from_each_end == 0:
        return None, None, None
    achieved_confidence = (outcome_total - 2 * outcomes_with_fewer_points_below) / outcome_total
    return float(sorted_points[rank_from_each_end - 1]), float(sorted_points[-rank_from_each_end]), achieved_confidence


# --------------------------------------------------------------------------------------------------
# One comparison: signed-rank test and Hodges-Lehmann estimate
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SignedRankTest:
    """Result of ``exact_signed_rank_test``.

    ``negative_rank_sum`` and ``positive_rank_sum`` add the ranks of the negative and of the positive
    differences; the ranks of zero differences are in neither. ``one_sided_p_value_negative`` is small when the
    differences tend to be negative, ``one_sided_p_value_positive`` when they tend to be positive.
    """

    sample_size: int
    negative_count: int
    positive_count: int
    zero_count: int
    negative_rank_sum: float
    positive_rank_sum: float
    one_sided_p_value_negative: float
    one_sided_p_value_positive: float
    two_sided_p_value: float


def exact_signed_rank_test(differences: Sequence[float]) -> SignedRankTest:
    """Wilcoxon signed-rank test with Pratt's treatment of zeros and the exact conditional null distribution.

    Ranks. The absolute differences are ranked from 1, the zeros included. Differences whose absolute values
    are equal as floating-point numbers are tied and share the mean of the ranks they occupy. The ranks of the
    zero differences are then dropped: the negative rank sum adds the ranks of the negative differences and the
    positive rank sum those of the positive ones.

    Null hypothesis. Every difference is as likely to be ``-x`` as ``+x``, for every ``x`` and independently of
    the other differences. Given the absolute differences, every nonzero difference is then negative or
    positive with probability one half, so all assignments of signs to the retained ranks are equally likely.
    The p-values count these assignments with a dynamic program over the doubled ranks (a mean rank can end in
    one half, a doubled rank is an integer). The counts are integers, so the p-values are exact for every
    pattern of zeros and ties, up to the one rounding of the final division.

    p-values. ``one_sided_p_value_negative`` is the probability under the null hypothesis that the positive
    rank sum is at most the observed one. ``one_sided_p_value_positive`` is the probability that it is at least
    the observed one. ``two_sided_p_value`` is twice the smaller of the two and at most 1; the null
    distribution is symmetric, so this is the probability of a rank sum that is at least as far from its
    expectation as the observed one. The test is sensitive to a shift of the differences, not to their mean:
    a few large differences of one sign do not outweigh many small ones of the other sign.

    Degenerate samples. An empty sample and a sample of zeros only leave no rank to sum. The one possible
    outcome is the observed one and all three p-values are 1.0.

    Raises ValueError when a difference is NaN or infinite and when there are more than
    ``LARGEST_SAMPLE_SIZE_FOR_EXACT_DISTRIBUTION`` differences. Time and memory grow about with the cube of the
    sample size: about a millisecond for 40 differences, a tenth of a second for 200 and half a minute with 400
    megabytes for 1000 differences with ties.
    """
    difference = _finite_values(differences, "differences")
    _refuse_sample_too_large_for_exact_distribution(difference.size)
    doubled_ranks = _doubled_mean_ranks(np.abs(difference))
    is_negative = difference < 0.0
    is_positive = difference > 0.0
    doubled_negative_rank_sum = int(doubled_ranks[is_negative].sum())
    doubled_positive_rank_sum = int(doubled_ranks[is_positive].sum())
    retained_doubled_ranks = [int(doubled_rank) for doubled_rank in doubled_ranks[is_negative | is_positive]]
    # Dividing by a common divisor changes no count and shortens the table of sums: without ties every doubled
    # rank is even, and when all nonzero differences are tied the test becomes the sign test.
    common_divisor = math.gcd(*retained_doubled_ranks) or 1
    assignment_counts = _sign_assignment_counts_by_positive_sum(
        doubled_rank // common_divisor for doubled_rank in retained_doubled_ranks
    )
    observed_sum = doubled_positive_rank_sum // common_divisor
    assignment_total = 2 ** len(retained_doubled_ranks)
    one_sided_p_value_negative = sum(assignment_counts[: observed_sum + 1]) / assignment_total
    one_sided_p_value_positive = sum(assignment_counts[observed_sum:]) / assignment_total
    return SignedRankTest(
        sample_size=int(difference.size),
        negative_count=int(is_negative.sum()),
        positive_count=int(is_positive.sum()),
        zero_count=int(difference.size - is_negative.sum() - is_positive.sum()),
        negative_rank_sum=doubled_negative_rank_sum / 2.0,
        positive_rank_sum=doubled_positive_rank_sum / 2.0,
        one_sided_p_value_negative=one_sided_p_value_negative,
        one_sided_p_value_positive=one_sided_p_value_positive,
        two_sided_p_value=min(1.0, 2.0 * min(one_sided_p_value_negative, one_sided_p_value_positive)),
    )


@dataclass(frozen=True)
class EstimateWithInterval:
    """An estimate of location with a confidence interval and the confidence level that the interval reaches.

    ``estimate`` is None for an empty sample. ``interval_lower``, ``interval_upper`` and ``achieved_confidence``
    are None when the sample is too small for an interval at ``requested_confidence``.
    """

    sample_size: int
    estimate: Optional[float]
    interval_lower: Optional[float]
    interval_upper: Optional[float]
    achieved_confidence: Optional[float]
    requested_confidence: float


def _estimate_of_an_empty_sample(confidence: float) -> EstimateWithInterval:
    return EstimateWithInterval(
        sample_size=0,
        estimate=None,
        interval_lower=None,
        interval_upper=None,
        achieved_confidence=None,
        requested_confidence=confidence,
    )


def hodges_lehmann_estimate(
    differences: Sequence[float], confidence: float = DEFAULT_CONFIDENCE
) -> EstimateWithInterval:
    """Hodges-Lehmann estimate of the location of the differences and the interval that inverts the signed-rank test.

    Estimate. The median of the Walsh averages ``(d_i + d_j) / 2`` over all pairs with ``i <= j``. It estimates
    the median of the mean of two independent differences (the pseudo-median). For a symmetric distribution
    that is the centre of symmetry, and so the median and the mean when there is one.

    Interval. For differences without zeros and ties, the positive rank sum of the differences minus a shift
    equals the number of Walsh averages above the shift. The interval from the c-th smallest to the c-th
    largest Walsh average therefore holds the shifts for which that rank sum is neither among its c smallest
    nor among its c largest possible values: the shifts that the two-sided signed-rank test does not reject.
    c is the largest rank for which the exact null distribution without ties gives a rank sum below c a
    probability of at most ``(1 - confidence) / 2``, and ``achieved_confidence`` is one minus twice that
    probability. It is the exact probability that the interval covers the centre when the differences are
    independent draws from a continuous distribution that is symmetric about that centre. A sample too small
    for the requested confidence gets no interval: at 0.95 that is every sample of fewer than 6 differences.

    Zeros and ties. The interval always uses the null distribution without ties, and zero differences enter
    the Walsh averages like any other value. Zeros and ties arise when the distribution of the differences is
    not continuous. If that distribution is symmetric about its centre, the interval then covers the centre at
    least as often as ``achieved_confidence`` says: the interval includes its two ends, so a Walsh average that
    equals the centre counts as covering it. The level is then a lower bound. For a shift near an end of the
    interval, the interval and ``exact_signed_rank_test`` can disagree, because the test uses the null
    distribution given the observed zeros and ties.

    Without symmetry the level is not guaranteed.

    Raises ValueError when a difference is NaN or infinite, when ``confidence`` is not between 0 and 1 and when
    there are more than ``LARGEST_SAMPLE_SIZE_FOR_EXACT_DISTRIBUTION`` differences.
    """
    difference = _finite_values(differences, "differences")
    confidence = _checked_confidence(confidence)
    sample_size = int(difference.size)
    _refuse_sample_too_large_for_exact_distribution(sample_size)
    if sample_size == 0:
        return _estimate_of_an_empty_sample(confidence)
    first_of_pair, second_of_pair = np.triu_indices(sample_size)
    sorted_walsh_averages = np.sort((difference[first_of_pair] + difference[second_of_pair]) / 2.0)
    interval_lower, interval_upper, achieved_confidence = _order_statistic_interval(
        sorted_walsh_averages,
        _sign_assignment_counts_by_positive_sum(range(1, sample_size + 1)),
        2**sample_size,
        confidence,
    )
    return EstimateWithInterval(
        sample_size=sample_size,
        estimate=float(np.median(sorted_walsh_averages)),
        interval_lower=interval_lower,
        interval_upper=interval_upper,
        achieved_confidence=achieved_confidence,
        requested_confidence=confidence,
    )


def bootstrap_mean_interval(
    values: Sequence[float],
    confidence: float = BOOTSTRAP_CONFIDENCE,
    resample_count: int = BOOTSTRAP_RESAMPLE_COUNT,
    random_seed: int = 0,
) -> Tuple[float, float]:
    """Percentile bootstrap interval for the mean of ``values`` (the values are resampled with replacement).

    A description, not a test: with few values the interval covers the mean less often than ``confidence``
    says, and less often still when the distribution is skewed. In a simulation with 10 values and a nominal
    level of 0.95 it covered the mean of a normal distribution in about 0.90 of the samples and the mean of a
    lognormal distribution in about 0.80. The same values in another order give slightly different ends,
    because the resampling draws positions from a generator with a fixed seed. An empty sample and a sample
    with a NaN give NaN for both ends.
    """
    sample = np.asarray(values, dtype=float)
    if sample.size == 0:
        return float("nan"), float("nan")
    generator = np.random.default_rng(random_seed)
    resample_indices = generator.integers(0, sample.size, size=(resample_count, sample.size))
    resample_means = sample[resample_indices].mean(axis=1)
    lower_quantile = (1.0 - confidence) / 2.0
    return (
        float(np.quantile(resample_means, lower_quantile)),
        float(np.quantile(resample_means, 1.0 - lower_quantile)),
    )


def compare_candidate_with_baseline(
    candidate_values: Sequence[float], baseline_values: Sequence[float], confidence: float = DEFAULT_CONFIDENCE
) -> Dict:
    """Compare two rules on the same problems; lower values are better. The result can be written to JSON.

    The values are paired by position and the differences are candidate minus baseline. The result holds:

    ``problems``, ``candidate_lower_on_problems``, ``candidate_higher_on_problems``, ``candidate_equal_on_problems``
        the number of problems and how they divide;
    ``share_of_problems_candidate_lower``
        ``candidate_lower_on_problems`` divided by ``problems``, so equal problems count against the candidate;
    ``signed_rank_test``
        ``exact_signed_rank_test`` of the differences: ``rank_sum_candidate_lower`` (the ranks of the negative
        differences), ``rank_sum_candidate_higher``, ``one_sided_p_candidate_lower`` (small when the candidate
        tends to be lower), ``one_sided_p_candidate_higher`` and ``two_sided_p``;
    ``hodges_lehmann``
        ``hodges_lehmann_estimate`` of the differences: ``estimate`` (negative when the candidate tends to be
        lower), ``interval`` as lower and upper end, ``achieved_confidence`` and ``requested_confidence``;
    ``descriptive_mean_difference_depends_on_cap``
        ``mean``, ``bootstrap_interval`` and ``bootstrap_nominal_confidence``. These describe the sample and
        support no claim. The mean depends on the value that a failed problem is given (the cap), a few
        problems can decide its sign against the direction of most problems and the percentile interval can
        cover the mean less often than its nominal level. A table shows them in a column of their own, never
        in one cell with a p-value.

    The direction of a comparison is the direction of the ranks: the one-sided p-values, the estimate and the
    share. The result does not depend on the order of the problems.

    Values that do not exist are None: every estimate, interval and share of an empty sample and the interval
    of a sample too small for ``confidence``. All p-values of an empty sample are 1.0. Raises ValueError when
    the two sequences differ in length and when a value is NaN or infinite.
    """
    candidate = _finite_values(candidate_values, "candidate values")
    baseline = _finite_values(baseline_values, "baseline values")
    if candidate.size != baseline.size:
        raise ValueError(
            "a paired comparison needs both rules on the same problems:"
            f" {candidate.size} candidate values and {baseline.size} baseline values"
        )
    sorted_difference = np.sort(candidate - baseline)
    test = exact_signed_rank_test(sorted_difference)
    estimate = hodges_lehmann_estimate(sorted_difference, confidence)
    problem_count = test.sample_size
    has_interval = estimate.interval_lower is not None
    return {
        "problems": problem_count,
        "candidate_lower_on_problems": test.negative_count,
        "candidate_higher_on_problems": test.positive_count,
        "candidate_equal_on_problems": test.zero_count,
        "share_of_problems_candidate_lower": test.negative_count / problem_count if problem_count else None,
        "signed_rank_test": {
            "rank_sum_candidate_lower": test.negative_rank_sum,
            "rank_sum_candidate_higher": test.positive_rank_sum,
            "one_sided_p_candidate_lower": test.one_sided_p_value_negative,
            "one_sided_p_candidate_higher": test.one_sided_p_value_positive,
            "two_sided_p": test.two_sided_p_value,
        },
        "hodges_lehmann": {
            "estimate": estimate.estimate,
            "interval": [estimate.interval_lower, estimate.interval_upper] if has_interval else None,
            "achieved_confidence": estimate.achieved_confidence,
            "requested_confidence": estimate.requested_confidence,
        },
        "descriptive_mean_difference_depends_on_cap": {
            "mean": float(sorted_difference.mean()) if problem_count else None,
            "bootstrap_interval": (
                list(bootstrap_mean_interval(sorted_difference, estimate.requested_confidence))
                if problem_count
                else None
            ),
            "bootstrap_nominal_confidence": estimate.requested_confidence,
        },
    }


# --------------------------------------------------------------------------------------------------
# Several tests
# --------------------------------------------------------------------------------------------------
def intersection_union_p_value(p_values: Sequence[float]) -> float:
    """p-value of the claim that holds only when every one of the given tests rejects: the largest p-value.

    Use it for a claim such as "the candidate is lower in every family" with the one-sided p-values of the
    single tests in the direction of the claim. If the claim is false, one or more of the single null
    hypotheses are true, and the claim is accepted only when the test of such a hypothesis rejects too. That
    has a probability of at most the level, however the tests depend on each other, so the largest p-value
    needs no adjustment for the number of tests.

    Raises ValueError for an empty sequence, because a claim about no test is not a claim, and for a p-value
    that is missing (NaN or None) or outside the range from 0 to 1, because a missing test must not make the
    claim easier.
    """
    checked_p_values = _checked_p_values(p_values)
    if not checked_p_values:
        raise ValueError("an intersection-union claim needs the p-value of one test or more")
    return max(checked_p_values)


def holm_adjusted_p_values(p_values: Sequence[float]) -> List[float]:
    """Holm's step-down adjustment, returned in the order of ``p_values``.

    Rejecting the hypotheses whose adjusted p-value is at most the level keeps the probability of one or more
    false rejections at the level. The adjustment rests on Bonferroni's inequality alone, so it needs no
    assumption about how the tests depend on each other. An empty family gives an empty list.

    Raises ValueError for a p-value that is missing (NaN or None) or outside the range from 0 to 1.
    """
    checked_p_values = _checked_p_values(p_values)
    family_size = len(checked_p_values)
    order = sorted(range(family_size), key=lambda index: checked_p_values[index])
    adjusted = [0.0] * family_size
    running_maximum = 0.0
    for rank, index in enumerate(order):
        candidate_value = min(1.0, (family_size - rank) * checked_p_values[index])
        running_maximum = max(running_maximum, candidate_value)
        adjusted[index] = running_maximum
    return adjusted


# --------------------------------------------------------------------------------------------------
# Several runs: sign test and median
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SignTest:
    """Result of ``exact_sign_test``.

    ``one_sided_p_value_negative`` is small when most nonzero differences are negative,
    ``one_sided_p_value_positive`` when most are positive.
    """

    sample_size: int
    negative_count: int
    positive_count: int
    zero_count: int
    one_sided_p_value_negative: float
    one_sided_p_value_positive: float
    two_sided_p_value: float


def exact_sign_test(differences: Sequence[float]) -> SignTest:
    """Exact sign test of the null hypothesis that a difference is as likely to be negative as positive.

    Zero differences are counted and left out of the test. Under the null hypothesis and with independent
    differences, the number of positive ones among the nonzero differences is binomial with probability one
    half. ``one_sided_p_value_negative`` is the probability of at most the observed number of positive
    differences, ``one_sided_p_value_positive`` the probability of at most the observed number of negative
    ones and ``two_sided_p_value`` twice the smaller of the two, at most 1.

    An empty sample and a sample of zeros only give 1.0 for all three p-values. Raises ValueError when a
    difference is NaN or infinite.
    """
    difference = _finite_values(differences, "differences")
    negative_count = int((difference < 0.0).sum())
    positive_count = int((difference > 0.0).sum())
    nonzero_count = negative_count + positive_count
    outcome_total = 2**nonzero_count

    def probability_of_at_most(count_of_one_sign: int) -> float:
        outcome_count = sum(itertools.islice(_binomial_coefficients(nonzero_count), count_of_one_sign + 1))
        return outcome_count / outcome_total

    one_sided_p_value_negative = probability_of_at_most(positive_count)
    one_sided_p_value_positive = probability_of_at_most(negative_count)
    return SignTest(
        sample_size=int(difference.size),
        negative_count=negative_count,
        positive_count=positive_count,
        zero_count=int(difference.size) - nonzero_count,
        one_sided_p_value_negative=one_sided_p_value_negative,
        one_sided_p_value_positive=one_sided_p_value_positive,
        two_sided_p_value=min(1.0, 2.0 * min(one_sided_p_value_negative, one_sided_p_value_positive)),
    )


def median_with_order_statistic_interval(
    values: Sequence[float], confidence: float = DEFAULT_CONFIDENCE
) -> EstimateWithInterval:
    """Median of the values and the confidence interval between two order statistics.

    The interval runs from the k-th smallest to the k-th largest value. It misses the median of the
    distribution only when fewer than k values lie below it or fewer than k above it, and for independent draws
    from a continuous distribution the number of values below the median is binomial with probability one half
    whatever the shape of the distribution. k is the largest rank for which fewer than k values lie below the
    median with a probability of at most ``(1 - confidence) / 2``, and ``achieved_confidence`` is one minus
    twice that probability. For 10 values at 0.95 the interval runs from the second smallest to the second
    largest value and its level is 1 - 22/1024, about 0.979.

    A sample too small for the requested confidence gets no interval. At 0.95 that is every sample of fewer
    than 6 values: the range of 5 values covers the median with probability 0.9375 only. Tied values arise
    when the distribution is not continuous. The interval includes its two ends, so it then covers every
    median of the distribution at least as often as ``achieved_confidence`` says: the level is a lower bound.

    The estimate is None for an empty sample. Raises ValueError when a value is NaN or infinite and when
    ``confidence`` is not between 0 and 1.
    """
    value = _finite_values(values, "values")
    confidence = _checked_confidence(confidence)
    sample_size = int(value.size)
    if sample_size == 0:
        return _estimate_of_an_empty_sample(confidence)
    sorted_values = np.sort(value)
    interval_lower, interval_upper, achieved_confidence = _order_statistic_interval(
        sorted_values, _binomial_coefficients(sample_size), 2**sample_size, confidence
    )
    return EstimateWithInterval(
        sample_size=sample_size,
        estimate=float(np.median(sorted_values)),
        interval_lower=interval_lower,
        interval_upper=interval_upper,
        achieved_confidence=achieved_confidence,
        requested_confidence=confidence,
    )


# --------------------------------------------------------------------------------------------------
# Old functions, removed once evolve_update_rules.py and scripts/summarize_update_rule_runs.py have moved
# --------------------------------------------------------------------------------------------------
def wilcoxon_test(candidate_values: Sequence[float], baseline_values: Sequence[float]) -> Tuple[float, str]:
    """Old: two-sided Wilcoxon signed-rank p-value and the method's name; ``exact_signed_rank_test`` replaces it."""
    difference = np.asarray(candidate_values, dtype=float) - np.asarray(baseline_values, dtype=float)
    if difference.size == 0 or not np.any(difference != 0.0):
        return 1.0, "no nonzero difference"
    has_zero = bool(np.any(difference == 0.0))
    has_tie = np.unique(np.abs(difference)).size < difference.size
    if not has_zero and not has_tie and difference.size <= LARGEST_SAMPLE_FOR_EXACT_WILCOXON:
        return float(wilcoxon(difference, zero_method="wilcox", method="exact").pvalue), "exact"
    p_value = float(wilcoxon(difference, zero_method="pratt", correction=False, method="approx").pvalue)
    return p_value, "normal approximation, Pratt zeros"


def wilcoxon_two_sided_p_value(candidate_values: Sequence[float], baseline_values: Sequence[float]) -> float:
    """Old: two-sided p-value of ``wilcoxon_test``; 1.0 when no pair differs."""
    return wilcoxon_test(candidate_values, baseline_values)[0]


def sign_test_two_sided_p_value(differences: Sequence[float]) -> float:
    """Old: exact two-sided sign test; ``exact_sign_test`` replaces it and adds both one-sided p-values."""
    difference = np.asarray(differences, dtype=float)
    negative_count = int((difference < 0.0).sum())
    nonzero_count = int((difference != 0.0).sum())
    if nonzero_count == 0:
        return 1.0
    return float(binomtest(negative_count, nonzero_count, 0.5, alternative="two-sided").pvalue)


def paired_comparison(candidate_values: Sequence[float], baseline_values: Sequence[float]) -> Dict:
    """Old: compare two rules on the same problems; ``compare_candidate_with_baseline`` replaces it."""
    candidate = np.asarray(candidate_values, dtype=float)
    baseline = np.asarray(baseline_values, dtype=float)
    if candidate.shape != baseline.shape:
        raise ValueError("the two rules were not scored on the same problems")
    if np.isnan(candidate).any() or np.isnan(baseline).any():
        raise ValueError("a paired comparison needs a value for every problem")
    difference = candidate - baseline
    interval_lower, interval_upper = bootstrap_mean_interval(difference)
    p_value, method = wilcoxon_test(candidate, baseline)
    return {
        "mean_difference": float(difference.mean()) if difference.size else float("nan"),
        "median_difference": float(np.median(difference)) if difference.size else float("nan"),
        "bootstrap_95_interval": [interval_lower, interval_upper],
        "candidate_better_on_problems": int((difference < 0).sum()),
        "candidate_worse_on_problems": int((difference > 0).sum()),
        "problems": int(difference.size),
        "wilcoxon_two_sided_p": p_value,
        "wilcoxon_method": method,
    }


def largest_p_value(p_values: Sequence[float]) -> float:
    """Old: the largest of the p-values, NaN for an empty sequence; ``intersection_union_p_value`` replaces it."""
    return float(max(p_values)) if len(p_values) else float("nan")
