"""Tests of update_rule_statistics.py against enumeration of every outcome and against scipy.

References:

* every assignment of signs to the nonzero differences (the exact conditional null distribution of the
  signed-rank statistic) and every number of positive signs (the sign test), listed by the tests themselves;
* scipy where it computes the same quantity:
  ``scipy.stats.wilcoxon(d, zero_method="wilcox", alternative=..., method="exact")`` for samples without zeros
  and ties (tested up to 80 differences);
  ``scipy.stats.wilcoxon(d, zero_method="pratt", alternative=..., method=PermutationMethod())`` for samples
  with zeros and ties of up to 13 differences, where scipy lists all 2 ** n sign assignments because 2 ** 13 is
  below its default of 9999 resamples (tested from 2 to 10 differences and at 13);
  ``scipy.stats.binomtest`` for the sign test;
  ``scipy.stats.quantile_test(values, q=0.0, p=0.5).confidence_interval(0.95)`` for the interval of the median.
  Other calls of ``wilcoxon`` compute something else when zeros or ties are present: ``method="exact"`` then
  uses the null distribution without ties and rounds the statistic, ``method="asymptotic"`` is the normal
  approximation and ``method="auto"`` switches to it above 13 differences;
* the coverage of both confidence intervals, counted over every equally likely sample.
"""

import dataclasses
import inspect
import itertools
import json
import math
import re
from collections import Counter

import numpy as np
import pytest
from scipy.stats import PermutationMethod, binomtest, quantile_test, rankdata, wilcoxon

import update_rule_statistics
from update_rule_statistics import (
    LARGEST_SAMPLE_SIZE_FOR_EXACT_DISTRIBUTION,
    EstimateWithInterval,
    SignedRankTest,
    SignTest,
    UpperConfidenceBound,
    bootstrap_mean_interval,
    compare_candidate_with_baseline,
    exact_sign_test,
    exact_signed_rank_test,
    hodges_lehmann_estimate,
    hodges_lehmann_upper_bound,
    holm_adjusted_p_values,
    intersection_union_p_value,
    median_with_order_statistic_interval,
)

NOT_A_NUMBER = float("nan")
INFINITY = float("inf")
# scipy sums probabilities as floats; the functions under test count with integers and divide once
SCIPY_RELATIVE_TOLERANCE = 1e-12


# --------------------------------------------------------------------------------------------------
# References
# --------------------------------------------------------------------------------------------------
def all_sign_assignments(value_count):
    """One row for every way to give ``value_count`` values a sign: 0.0 for negative, 1.0 for positive."""
    return np.array(list(itertools.product((0.0, 1.0), repeat=value_count))).reshape(2**value_count, value_count)


def enumerated_signed_rank_p_values(differences):
    """One-sided negative, one-sided positive and two-sided p-value from the list of all sign assignments."""
    differences = np.asarray(differences, dtype=float)
    ranks = rankdata(np.abs(differences))  # mean ranks of all absolute differences, the zeros included
    retained_ranks = ranks[differences != 0.0]
    observed_positive_rank_sum = ranks[differences > 0.0].sum()
    positive_rank_sums = all_sign_assignments(retained_ranks.size) @ retained_ranks
    expected_rank_sum = retained_ranks.sum() / 2.0
    return (
        float(np.mean(positive_rank_sums <= observed_positive_rank_sum)),
        float(np.mean(positive_rank_sums >= observed_positive_rank_sum)),
        float(
            np.mean(
                np.abs(positive_rank_sums - expected_rank_sum) >= abs(observed_positive_rank_sum - expected_rank_sum)
            )
        ),
    )


def small_sample(kind, generator, sample_size):
    if kind == "continuous":
        return generator.standard_normal(sample_size)
    if kind == "rounded to integers":  # ties, ranks that end in one half and zeros
        return np.round(generator.standard_normal(sample_size) * 2.0)
    if kind == "many zeros":
        values = generator.standard_normal(sample_size)
        values[generator.random(sample_size) < 0.4] = 0.0
        return values
    if kind == "six levels":
        return generator.choice([-1.5, -0.5, 0.0, 0.5, 1.5, 2.5], size=sample_size)
    raise ValueError(kind)


SMALL_SAMPLE_KINDS = ("continuous", "rounded to integers", "many zeros", "six levels")


def walsh_averages(differences):
    """The mean of every pair of differences, each difference also paired with itself, in ascending order."""
    return sorted(
        (differences[first] + differences[second]) / 2.0
        for first in range(len(differences))
        for second in range(first, len(differences))
    )


def probability_of_each_multiset(support_size, probabilities, sample_size):
    """Every multiset of ``sample_size`` draws from a finite distribution, as indices, with its probability."""
    for indices in itertools.combinations_with_replacement(range(support_size), sample_size):
        arrangements = math.factorial(sample_size)
        probability = 1.0
        for index in range(support_size):
            multiplicity = indices.count(index)
            arrangements //= math.factorial(multiplicity)
            probability *= probabilities[index] ** multiplicity
        yield indices, arrangements * probability


def covers(estimate, value):
    return estimate.interval_lower <= value <= estimate.interval_upper


# --------------------------------------------------------------------------------------------------
# Exact signed-rank test
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", SMALL_SAMPLE_KINDS)
def test_exact_test_equals_the_enumeration_of_all_sign_assignments(kind):
    generator = np.random.default_rng(101)
    zero_or_tie_seen = False
    for sample_size in range(0, 11):
        for _ in range(8):
            differences = small_sample(kind, generator, sample_size)
            result = exact_signed_rank_test(differences)
            ranks = rankdata(np.abs(differences))
            assert (
                result.one_sided_p_value_negative,
                result.one_sided_p_value_positive,
                result.two_sided_p_value,
            ) == enumerated_signed_rank_p_values(differences)
            assert result.negative_rank_sum == ranks[differences < 0.0].sum()
            assert result.positive_rank_sum == ranks[differences > 0.0].sum()
            assert (result.negative_count, result.positive_count, result.zero_count) == (
                int((differences < 0.0).sum()),
                int((differences > 0.0).sum()),
                int((differences == 0.0).sum()),
            )
            assert result.sample_size == sample_size
            zero_or_tie_seen |= result.zero_count > 0 or np.unique(np.abs(differences)).size < sample_size
    assert zero_or_tie_seen == (kind != "continuous")


def test_exact_test_equals_the_exact_method_of_scipy_without_zeros_and_ties():
    generator = np.random.default_rng(102)
    for sample_size in list(range(1, 31)) + [40, 50, 51, 80]:  # the old code approximated above 50 differences
        differences = generator.standard_normal(sample_size) + generator.choice([-0.4, 0.0, 0.4])
        result = exact_signed_rank_test(differences)
        for alternative, p_value in (
            ("less", result.one_sided_p_value_negative),
            ("greater", result.one_sided_p_value_positive),
            ("two-sided", result.two_sided_p_value),
        ):
            reference = wilcoxon(differences, zero_method="wilcox", alternative=alternative, method="exact")
            assert p_value == pytest.approx(float(reference.pvalue), rel=SCIPY_RELATIVE_TOLERANCE, abs=0.0)
        # scipy returns the positive rank sum as the statistic of a one-sided test
        assert result.positive_rank_sum == float(wilcoxon(differences, alternative="less", method="exact").statistic)
        assert result.negative_rank_sum + result.positive_rank_sum == sample_size * (sample_size + 1) / 2


@pytest.mark.parametrize("kind", ("rounded to integers", "many zeros", "six levels"))
def test_exact_test_equals_the_permutation_method_of_scipy_with_pratt_zeros_and_ties(kind):
    generator = np.random.default_rng(103)
    zero_seen = False
    tie_among_nonzero_seen = False
    # scipy lists all 2 ** n sign assignments up to 13 differences; above 10 it takes seconds per call
    for sample_size in range(2, 11):
        differences = small_sample(kind, generator, sample_size)
        nonzero_absolute_values = np.abs(differences[differences != 0.0])
        zero_seen |= bool((differences == 0.0).any())
        tie_among_nonzero_seen |= np.unique(nonzero_absolute_values).size < nonzero_absolute_values.size
        result = exact_signed_rank_test(differences)
        for alternative, p_value in (
            ("less", result.one_sided_p_value_negative),
            ("greater", result.one_sided_p_value_positive),
            ("two-sided", result.two_sided_p_value),
        ):
            reference = wilcoxon(differences, zero_method="pratt", alternative=alternative, method=PermutationMethod())
            assert p_value == pytest.approx(float(reference.pvalue), rel=SCIPY_RELATIVE_TOLERANCE, abs=0.0)
    assert zero_seen
    assert tie_among_nonzero_seen == (kind != "many zeros")  # the nonzero values of "many zeros" are continuous


def test_exact_test_equals_the_permutation_method_of_scipy_at_13_differences_the_largest_size_it_enumerates():
    # mid-ranks of the absolute values: 0 and 0 share 1.5, 1 and 1 share 3.5, the three 2s 6, the two 3s 8.5,
    # the three 4s 11 and 5 has 13
    differences = np.array([0.0, 0.0, -1.0, 1.0, -2.0, -2.0, 2.0, -3.0, -3.0, -4.0, -4.0, -4.0, 5.0])
    result = exact_signed_rank_test(differences)
    assert result.zero_count == 2
    assert result.negative_rank_sum == 3.5 + 6.0 + 6.0 + 8.5 + 8.5 + 3 * 11.0
    assert result.positive_rank_sum == 3.5 + 6.0 + 13.0
    for alternative, p_value in (
        ("less", result.one_sided_p_value_negative),
        ("greater", result.one_sided_p_value_positive),
        ("two-sided", result.two_sided_p_value),
    ):
        reference = wilcoxon(differences, zero_method="pratt", alternative=alternative, method=PermutationMethod())
        assert p_value == pytest.approx(float(reference.pvalue), rel=SCIPY_RELATIVE_TOLERANCE, abs=0.0)


def normal_approximation_two_sided_p_value(differences):
    """What the old code reported with a zero or a tie: the normal approximation without continuity correction.

    Mean and variance of the positive rank sum are reduced for the dropped ranks of the zeros, and the variance
    for ties among the nonzero differences.
    """
    differences = np.asarray(differences, dtype=float)
    sample_size = differences.size
    zero_count = int((differences == 0.0).sum())
    ranks = rankdata(np.abs(differences))
    mean = (sample_size * (sample_size + 1) - zero_count * (zero_count + 1)) / 4.0
    variance = (
        sample_size * (sample_size + 1) * (2 * sample_size + 1) - zero_count * (zero_count + 1) * (2 * zero_count + 1)
    ) / 24.0
    tie_sizes = Counter(np.abs(differences[differences != 0.0])).values()
    variance -= sum(size**3 - size for size in tie_sizes) / 48.0
    standardized = (ranks[differences > 0.0].sum() - mean) / math.sqrt(variance)
    return math.erfc(abs(standardized) / math.sqrt(2.0))


def differences_with_few_nonzero(sample_size, nonzero_count, first_two_tied):
    """``nonzero_count`` negative differences among zeros, as in the verification of the old approximation."""
    differences = np.zeros(sample_size)
    differences[:nonzero_count] = -0.1 * np.arange(1, nonzero_count + 1)
    if first_two_tied:
        differences[1] = differences[0]
    return differences


# differences, two-sided p-value of the old normal approximation, exact conditional two-sided p-value
CASES_WHERE_THE_NORMAL_APPROXIMATION_WAS_TOO_SMALL = {
    "40 problems, 3 nonzero": (differences_with_few_nonzero(40, 3, False), 0.0833, 0.25),
    "40 problems, 4 nonzero": (differences_with_few_nonzero(40, 4, False), 0.0456, 0.125),
    "40 problems, 5 nonzero": (differences_with_few_nonzero(40, 5, False), 0.0254, 0.0625),
    "40 problems, 6 nonzero": (differences_with_few_nonzero(40, 6, False), 0.0144, 0.03125),
    "10 runs, 4 nonzero": (differences_with_few_nonzero(10, 4, False), 0.0474, 0.125),
    "10 runs, 5 lower and 5 zero": (differences_with_few_nonzero(10, 5, False), 0.0277, 0.0625),
    "6 values, one zero": (differences_with_few_nonzero(6, 5, False), 0.0350, 0.0625),
    "5 values, one tie, no zero": (differences_with_few_nonzero(5, 5, True), 0.0422, 0.0625),
    "2 tied values": (differences_with_few_nonzero(2, 2, True), 0.157, 0.5),
    "2 values, one zero": (differences_with_few_nonzero(2, 1, False), 0.317, 1.0),
    "primary differences of three small runs": (np.array([-0.601, -2.396, 0.0]), 0.1655, 0.5),
}


@pytest.mark.parametrize("case_name", list(CASES_WHERE_THE_NORMAL_APPROXIMATION_WAS_TOO_SMALL))
def test_exact_test_gives_the_conditional_p_value_where_the_normal_approximation_was_too_small(case_name):
    differences, listed_approximation, exact_two_sided_p_value = CASES_WHERE_THE_NORMAL_APPROXIMATION_WAS_TOO_SMALL[
        case_name
    ]
    approximation = normal_approximation_two_sided_p_value(differences)
    assert approximation == pytest.approx(listed_approximation, abs=5e-4)  # listed with three or four digits
    result = exact_signed_rank_test(differences)
    nonzero_count = int((differences != 0.0).sum())
    # every nonzero difference is negative: one of the 2 ** nonzero_count sign assignments is as extreme
    assert result.one_sided_p_value_negative == 0.5**nonzero_count
    assert result.two_sided_p_value == exact_two_sided_p_value == min(1.0, 2.0 * 0.5**nonzero_count)
    assert result.one_sided_p_value_positive == 1.0
    assert approximation < result.two_sided_p_value


def test_exact_test_cannot_reject_at_five_percent_with_four_nonzero_differences_among_forty():
    # the old code reported p = 0.046 here
    result = exact_signed_rank_test(differences_with_few_nonzero(40, 4, False))
    assert (result.negative_count, result.positive_count, result.zero_count) == (4, 0, 36)
    assert result.negative_rank_sum == 37 + 38 + 39 + 40 and result.positive_rank_sum == 0.0
    assert result.one_sided_p_value_negative == 1 / 16 > 0.05


def sign_assignment_counts_by_doubled_rank_sum(differences):
    """Reference written from the definition: a table from doubled positive rank sum to number of sign assignments."""
    differences = np.asarray(differences, dtype=float)
    ranks = rankdata(np.abs(differences))
    counts = Counter({0: 1})
    for rank in ranks[differences != 0.0]:
        doubled_rank = int(round(2 * rank))
        with_positive_sign = Counter({total + doubled_rank: count for total, count in counts.items()})
        counts = counts + with_positive_sign
    return counts, int(round(2 * ranks[differences > 0.0].sum()))


@pytest.mark.parametrize("sample_size", (60, 120))
def test_exact_test_stays_exact_for_large_samples_with_zeros_and_ties(sample_size):
    generator = np.random.default_rng(104)
    differences = np.round((generator.standard_normal(sample_size) - 0.5) * 4.0) / 4.0
    assert (differences == 0.0).any() and np.unique(np.abs(differences)).size < sample_size
    counts, observed = sign_assignment_counts_by_doubled_rank_sum(differences)
    assignment_total = sum(counts.values())
    assert assignment_total == 2 ** int((differences != 0.0).sum())
    result = exact_signed_rank_test(differences)
    assert result.one_sided_p_value_negative == (
        sum(count for total, count in counts.items() if total <= observed) / assignment_total
    )
    assert result.one_sided_p_value_positive == (
        sum(count for total, count in counts.items() if total >= observed) / assignment_total
    )
    assert 0.0 < result.one_sided_p_value_negative < 0.05  # the sample is shifted below zero


def test_one_sided_exact_test_keeps_its_level_under_a_symmetric_null():
    level = 0.05
    sample_count = 4000
    three_standard_errors = 3.0 * math.sqrt(level * (1.0 - level) / sample_count)

    # Twelve differences without ties: the size of the test is known from the list of all sign assignments.
    positive_rank_sums = all_sign_assignments(12) @ np.arange(1.0, 13.0)
    p_value_of_each_assignment = np.array([np.mean(positive_rank_sums <= rank_sum) for rank_sum in positive_rank_sums])
    exact_size = float(np.mean(p_value_of_each_assignment <= level))
    assert exact_size == 189 / 4096  # 0.0461: the test rejects up to a positive rank sum of 17

    generator = np.random.default_rng(105)
    heavy_tailed_samples = generator.standard_t(2, size=(sample_count, 12))
    results = [exact_signed_rank_test(sample) for sample in heavy_tailed_samples]
    for rejection_rate in (
        np.mean([result.one_sided_p_value_negative <= level for result in results]),
        np.mean([result.one_sided_p_value_positive <= level for result in results]),
    ):
        assert rejection_rate <= level + three_standard_errors
        assert abs(rejection_rate - exact_size) <= three_standard_errors

    # Zeros and ties: the test is exact given the absolute differences, so it stays at or below the level.
    discrete_samples = np.round(generator.standard_normal(size=(sample_count, 20)) * 1.5)
    results = [exact_signed_rank_test(sample) for sample in discrete_samples]
    assert any(result.zero_count > 0 for result in results)
    for rejection_rate in (
        np.mean([result.one_sided_p_value_negative <= level for result in results]),
        np.mean([result.one_sided_p_value_positive <= level for result in results]),
    ):
        assert 0.02 < rejection_rate <= level + three_standard_errors


@pytest.mark.parametrize(
    "absolute_differences",
    (
        [0.0, 0.0, 1.0, 1.0, 2.0, 3.0, 3.0, 3.0, 4.0, 5.0],
        [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 7.0, 7.5],
        [0.3, 0.7, 1.1, 1.9, 2.3, 3.1, 4.3, 5.9, 6.1],
    ),
)
def test_one_sided_exact_test_never_exceeds_its_level_given_the_absolute_differences(absolute_differences):
    absolute_differences = np.array(absolute_differences)
    nonzero_positions = np.flatnonzero(absolute_differences)
    p_values = []
    for signs in all_sign_assignments(nonzero_positions.size):
        differences = absolute_differences.copy()
        differences[nonzero_positions] *= 2.0 * signs - 1.0
        p_values.append(exact_signed_rank_test(differences).one_sided_p_value_negative)
    p_values = np.array(p_values)
    for level in (0.01, 0.025, 0.05, 0.1, 0.25):
        assert np.mean(p_values <= level) <= level
    assert np.mean(p_values <= 0.05) > 0.0  # the test can reject at five percent with these samples


def test_exact_test_follows_the_ranks_when_a_few_large_differences_turn_the_mean():
    # lower on 37 of 40 problems by a little, higher on 3 by much: the mean is positive
    differences = np.concatenate([-np.linspace(0.05, 0.4, 37), [20.0, 24.0, 28.0]])
    assert differences.mean() > 1.5
    result = exact_signed_rank_test(differences)
    assert (result.negative_rank_sum, result.positive_rank_sum) == (703.0, 38.0 + 39.0 + 40.0)
    assert result.one_sided_p_value_negative < 1e-4
    assert result.one_sided_p_value_positive > 0.9999
    assert result.two_sided_p_value == 2.0 * result.one_sided_p_value_negative


def test_exact_test_does_not_depend_on_order_or_scale_and_mirrors_under_a_change_of_sign():
    generator = np.random.default_rng(106)
    differences = np.round(generator.standard_normal(25) * 3.0) / 2.0
    result = exact_signed_rank_test(differences)
    assert exact_signed_rank_test(generator.permutation(differences)) == result
    assert exact_signed_rank_test(differences * 8.0) == result
    mirrored = exact_signed_rank_test(-differences)
    assert mirrored.one_sided_p_value_negative == result.one_sided_p_value_positive
    assert mirrored.one_sided_p_value_positive == result.one_sided_p_value_negative
    assert mirrored.two_sided_p_value == result.two_sided_p_value
    assert (mirrored.negative_rank_sum, mirrored.positive_rank_sum) == (
        result.positive_rank_sum,
        result.negative_rank_sum,
    )
    assert (mirrored.negative_count, mirrored.positive_count, mirrored.zero_count) == (
        result.positive_count,
        result.negative_count,
        result.zero_count,
    )


def test_exact_test_of_an_empty_sample_and_of_zeros_only_has_p_values_of_one():
    empty = exact_signed_rank_test([])
    assert empty == SignedRankTest(
        sample_size=0,
        negative_count=0,
        positive_count=0,
        zero_count=0,
        negative_rank_sum=0.0,
        positive_rank_sum=0.0,
        one_sided_p_value_negative=1.0,
        one_sided_p_value_positive=1.0,
        two_sided_p_value=1.0,
    )
    zeros_only = exact_signed_rank_test([0.0, -0.0, 0.0, 0.0])
    assert (zeros_only.sample_size, zeros_only.zero_count) == (4, 4)
    assert (zeros_only.negative_rank_sum, zeros_only.positive_rank_sum) == (0.0, 0.0)
    assert (
        zeros_only.one_sided_p_value_negative,
        zeros_only.one_sided_p_value_positive,
        zeros_only.two_sided_p_value,
    ) == (1.0, 1.0, 1.0)


def test_exact_test_of_one_nonzero_difference_cannot_reject():
    result = exact_signed_rank_test([0.0, -3.0, 0.0])
    assert (result.negative_rank_sum, result.positive_rank_sum) == (3.0, 0.0)
    assert (result.one_sided_p_value_negative, result.one_sided_p_value_positive) == (0.5, 1.0)
    assert result.two_sided_p_value == 1.0


def test_exact_test_with_all_nonzero_differences_tied_is_the_sign_test():
    differences = [-2.0, -2.0, 2.0, -2.0, 0.0, -2.0, -2.0, -2.0, 0.0]
    signed_rank = exact_signed_rank_test(differences)
    sign = exact_sign_test(differences)
    assert signed_rank.negative_rank_sum == 6 * 6.0 and signed_rank.positive_rank_sum == 6.0  # shared rank 6
    assert signed_rank.one_sided_p_value_negative == sign.one_sided_p_value_negative == 8 / 128
    assert signed_rank.one_sided_p_value_positive == sign.one_sided_p_value_positive
    assert signed_rank.two_sided_p_value == sign.two_sided_p_value == 16 / 128


def test_exact_test_refuses_a_sample_above_the_largest_size_instead_of_approximating():
    at_the_limit = np.zeros(LARGEST_SAMPLE_SIZE_FOR_EXACT_DISTRIBUTION)
    at_the_limit[:3] = [-1.0, -2.0, 3.0]
    assert exact_signed_rank_test(at_the_limit).one_sided_p_value_negative == 4 / 8
    with pytest.raises(ValueError, match="LARGEST_SAMPLE_SIZE_FOR_EXACT_DISTRIBUTION"):
        exact_signed_rank_test(np.zeros(LARGEST_SAMPLE_SIZE_FOR_EXACT_DISTRIBUTION + 1))
    with pytest.raises(ValueError, match="LARGEST_SAMPLE_SIZE_FOR_EXACT_DISTRIBUTION"):
        hodges_lehmann_estimate(np.zeros(LARGEST_SAMPLE_SIZE_FOR_EXACT_DISTRIBUTION + 1))


def test_results_are_frozen_dataclasses_of_plain_numbers():
    results = (
        exact_signed_rank_test([-1.0, 2.5, 0.0, -2.5]),
        exact_sign_test([-1.0, 2.5, 0.0, -2.5]),
        hodges_lehmann_estimate([-1.0, 2.5, 0.0, -2.5]),
        median_with_order_statistic_interval(np.arange(7.0)),
        hodges_lehmann_upper_bound([-1.0, 2.5, 0.0, -2.5, 0.5]),
    )
    assert [type(result) for result in results] == [
        SignedRankTest,
        SignTest,
        EstimateWithInterval,
        EstimateWithInterval,
        UpperConfidenceBound,
    ]
    for result in results:
        with pytest.raises(dataclasses.FrozenInstanceError):
            result.sample_size = 99
        fields = dataclasses.asdict(result)
        assert all(value is None or type(value) in (int, float) for value in fields.values()), fields
        assert json.loads(json.dumps(fields, allow_nan=False)) == fields


# --------------------------------------------------------------------------------------------------
# Hodges-Lehmann estimate and its interval
# --------------------------------------------------------------------------------------------------
def test_hodges_lehmann_estimate_is_the_median_of_the_walsh_averages():
    # Walsh averages of 1, 2 and 4: 1, 1.5, 2, 2.5, 3, 4
    assert hodges_lehmann_estimate([4.0, 1.0, 2.0]).estimate == 2.25
    generator = np.random.default_rng(201)
    for sample_size in (1, 2, 7, 8, 30):
        differences = np.round(generator.standard_normal(sample_size) * 3.0) / 3.0
        averages = walsh_averages(list(differences))
        assert len(averages) == sample_size * (sample_size + 1) // 2
        assert hodges_lehmann_estimate(differences).estimate == pytest.approx(float(np.median(averages)), abs=1e-15)


def test_walsh_average_interval_for_ten_differences_runs_from_the_9th_to_the_47th_average():
    generator = np.random.default_rng(202)
    differences = generator.standard_normal(10)
    averages = walsh_averages(list(differences))
    assert len(averages) == 55
    estimate = hodges_lehmann_estimate(differences)
    assert estimate.interval_lower == pytest.approx(averages[9 - 1], abs=1e-15)
    assert estimate.interval_upper == pytest.approx(averages[47 - 1], abs=1e-15)
    # 25 of the 1024 sign assignments of the ranks 1 to 10 have a positive rank sum of at most 8
    positive_rank_sums = all_sign_assignments(10) @ np.arange(1.0, 11.0)
    assert int((positive_rank_sums <= 8).sum()) == 25 and int((positive_rank_sums <= 9).sum()) == 33
    assert estimate.achieved_confidence == 1 - 2 * 25 / 1024 == 0.951171875
    assert estimate.requested_confidence == 0.95 and estimate.sample_size == 10


def test_walsh_average_interval_covers_the_centre_in_974_of_the_1024_sign_assignments_of_ten_differences():
    # Given the absolute values, every assignment of signs is equally likely under symmetry about zero.
    absolute_differences = np.random.default_rng(203).uniform(0.1, 3.0, size=10)
    covering = 0
    for signs in all_sign_assignments(10):
        estimate = hodges_lehmann_estimate(absolute_differences * (2.0 * signs - 1.0))
        covering += covers(estimate, 0.0)
        assert estimate.achieved_confidence == 974 / 1024
    assert covering == 974  # coverage 0.9512


def test_positive_rank_sum_of_shifted_differences_is_the_number_of_walsh_averages_above_the_shift():
    generator = np.random.default_rng(204)
    differences = generator.standard_normal(9)
    averages = np.array(walsh_averages(list(differences)))
    shifts = np.concatenate([[averages[0] - 1.0], (averages[:-1] + averages[1:]) / 2.0, [averages[-1] + 1.0]])
    for shift in shifts:
        assert exact_signed_rank_test(differences - shift).positive_rank_sum == int((averages > shift).sum())


def test_walsh_average_interval_holds_the_shifts_that_the_two_sided_exact_test_does_not_reject():
    generator = np.random.default_rng(205)
    for sample_size in (7, 10, 13):
        differences = generator.standard_normal(sample_size)
        averages = np.array(walsh_averages(list(differences)))
        estimate = hodges_lehmann_estimate(differences)
        level = 1.0 - estimate.achieved_confidence
        inside_count = 0
        for shift in (averages[:-1] + averages[1:]) / 2.0:  # between neighbouring averages, so never on an end
            is_inside = estimate.interval_lower < shift < estimate.interval_upper
            assert is_inside == (exact_signed_rank_test(differences - shift).two_sided_p_value > level)
            inside_count += is_inside
        assert 0 < inside_count < averages.size - 1


@pytest.mark.parametrize("sample_size", range(1, 14))
def test_walsh_average_interval_uses_the_largest_rank_that_the_enumerated_null_distribution_allows(sample_size):
    differences = np.random.default_rng(206).standard_normal(sample_size)
    averages = walsh_averages(list(differences))
    positive_rank_sums = all_sign_assignments(sample_size) @ np.arange(1.0, sample_size + 1.0)
    allowed_ranks = [
        rank for rank in range(1, len(averages) + 1) if np.mean(positive_rank_sums <= rank - 1) <= (1.0 - 0.95) / 2.0
    ]
    estimate = hodges_lehmann_estimate(differences, confidence=0.95)
    if not allowed_ranks:
        assert sample_size < 6
        assert (estimate.interval_lower, estimate.interval_upper, estimate.achieved_confidence) == (None, None, None)
        assert estimate.estimate == pytest.approx(float(np.median(averages)), abs=1e-15)
        return
    assert sample_size >= 6
    rank = max(allowed_ranks)
    assert estimate.interval_lower == pytest.approx(averages[rank - 1], abs=1e-15)
    assert estimate.interval_upper == pytest.approx(averages[-rank], abs=1e-15)
    assert estimate.achieved_confidence == 1.0 - 2.0 * float(np.mean(positive_rank_sums <= rank - 1)) >= 0.95


def test_walsh_average_interval_of_six_differences_is_their_range_with_level_0_96875():
    differences = [0.3, -1.2, 0.8, 2.0, -0.1, 0.5]
    estimate = hodges_lehmann_estimate(differences)
    assert (estimate.interval_lower, estimate.interval_upper) == (-1.2, 2.0)
    assert estimate.achieved_confidence == 1 - 2 / 64
    # five differences: the range covers with probability 1 - 2 / 32 = 0.9375, which is below 0.95 and above 0.9
    assert hodges_lehmann_estimate(differences[:5]).interval_lower is None
    wider = hodges_lehmann_estimate(differences[:5], confidence=0.9)
    assert (wider.interval_lower, wider.interval_upper, wider.achieved_confidence) == (-1.2, 2.0, 0.9375)


@pytest.mark.parametrize("sample_size", (6, 8, 10))
def test_walsh_average_interval_covers_at_least_at_its_level_when_the_distribution_has_zeros_and_ties(sample_size):
    support = [-2.0, -1.0, 0.0, 1.0, 2.0]  # symmetric about zero, with a probability of 0.4 for a zero difference
    probabilities = [0.1, 0.2, 0.4, 0.2, 0.1]
    coverage = 0.0
    total_probability = 0.0
    achieved_confidence = None
    for indices, probability in probability_of_each_multiset(len(support), probabilities, sample_size):
        estimate = hodges_lehmann_estimate([support[index] for index in indices])
        achieved_confidence = estimate.achieved_confidence
        total_probability += probability
        coverage += probability * covers(estimate, 0.0)
    assert total_probability == pytest.approx(1.0, abs=1e-12)
    assert coverage > achieved_confidence + 0.02 and achieved_confidence >= 0.95


@pytest.mark.parametrize("sample_size", range(1, 14))
def test_upper_bound_uses_the_largest_rank_that_the_enumerated_null_distribution_allows_on_one_side(sample_size):
    differences = np.random.default_rng(208).standard_normal(sample_size)
    averages = walsh_averages(list(differences))
    positive_rank_sums = all_sign_assignments(sample_size) @ np.arange(1.0, sample_size + 1.0)
    allowed_ranks = [
        rank for rank in range(1, len(averages) + 1) if np.mean(positive_rank_sums <= rank - 1) <= 1.0 - 0.95
    ]
    upper_bound = hodges_lehmann_upper_bound(differences, confidence=0.95)
    assert upper_bound.sample_size == sample_size and upper_bound.requested_confidence == 0.95
    if not allowed_ranks:
        assert sample_size < 5
        assert (upper_bound.bound, upper_bound.achieved_confidence) == (None, None)
        return
    assert sample_size >= 5
    rank = max(allowed_ranks)
    assert upper_bound.bound == pytest.approx(averages[-rank], abs=1e-15)
    assert upper_bound.achieved_confidence == 1.0 - float(np.mean(positive_rank_sums <= rank - 1)) >= 0.95
    # the upper end of the two-sided interval at the level 2 * 0.95 - 1
    two_sided = hodges_lehmann_estimate(differences, confidence=0.9)
    assert two_sided.interval_upper == upper_bound.bound
    assert upper_bound.achieved_confidence == pytest.approx((1.0 + two_sided.achieved_confidence) / 2.0, abs=1e-15)


def test_upper_bound_holds_the_shifts_that_the_one_sided_exact_test_of_scipy_does_not_reject():
    generator = np.random.default_rng(209)
    for sample_size in (6, 10, 13):
        differences = generator.standard_normal(sample_size)
        averages = np.array(walsh_averages(list(differences)))
        upper_bound = hodges_lehmann_upper_bound(differences)
        level = 1.0 - upper_bound.achieved_confidence
        below_count = 0
        for shift in (averages[:-1] + averages[1:]) / 2.0:  # between neighbouring averages: no zeros, no ties
            p_value = wilcoxon(differences - shift, alternative="less", method="exact").pvalue
            is_below = shift < upper_bound.bound
            assert is_below == (p_value > level * (1.0 + 1e-9)), (sample_size, shift, p_value, level)
            below_count += is_below
        assert 0 < below_count < averages.size - 1


def test_upper_bound_covers_the_centre_in_981_of_the_1024_sign_assignments_of_ten_differences():
    absolute_differences = np.random.default_rng(210).uniform(0.1, 3.0, size=10)
    covering = 0
    for signs in all_sign_assignments(10):
        upper_bound = hodges_lehmann_upper_bound(absolute_differences * (2.0 * signs - 1.0))
        covering += upper_bound.bound >= 0.0
        assert upper_bound.achieved_confidence == 981 / 1024
    # 43 of the 1024 sign assignments have a positive rank sum of at most 10 and 54 of at most 11; 0.05 of 1024
    # is 51.2, so the bound is the 11th largest Walsh average
    positive_rank_sums = all_sign_assignments(10) @ np.arange(1.0, 11.0)
    assert int((positive_rank_sums <= 10).sum()) == 43 and int((positive_rank_sums <= 11).sum()) == 54
    assert covering == 981


def test_upper_bound_is_below_zero_exactly_when_the_one_sided_test_rejects_while_the_interval_can_reach_zero():
    generator = np.random.default_rng(211)
    rejections = rejections_with_a_two_sided_interval_reaching_zero = 0
    for _ in range(300):
        differences = generator.standard_normal(40) - 0.3
        one_sided_p_value = exact_signed_rank_test(differences).one_sided_p_value_negative
        rejects = one_sided_p_value <= 1.0 - 0.95
        assert (hodges_lehmann_upper_bound(differences).bound < 0.0) == rejects
        rejections += rejects
        rejections_with_a_two_sided_interval_reaching_zero += rejects and (
            hodges_lehmann_estimate(differences).interval_upper >= 0.0
        )
    # the two-sided interval goes with two one-sided tests at 0.025, so it reaches zero after some rejections
    assert 0 < rejections_with_a_two_sided_interval_reaching_zero < rejections


def test_upper_bound_of_degenerate_samples_and_refused_input():
    assert hodges_lehmann_upper_bound([]) == UpperConfidenceBound(0, None, None, 0.95)
    assert hodges_lehmann_upper_bound([-1.0, -2.0, -3.0, -4.0]).bound is None
    # five differences: the largest Walsh average, at 1 - 1 / 32
    assert hodges_lehmann_upper_bound([-1.0, -2.0, -3.0, -4.0, -0.5]) == UpperConfidenceBound(5, -0.5, 1 - 1 / 32, 0.95)
    assert hodges_lehmann_upper_bound(np.zeros(8)).bound == 0.0
    with pytest.raises(ValueError):
        hodges_lehmann_upper_bound([0.0, float("nan")])
    with pytest.raises(ValueError):
        hodges_lehmann_upper_bound([0.0, 1.0], confidence=1.0)
    with pytest.raises(ValueError, match="LARGEST_SAMPLE_SIZE_FOR_EXACT_DISTRIBUTION"):
        hodges_lehmann_upper_bound(np.zeros(LARGEST_SAMPLE_SIZE_FOR_EXACT_DISTRIBUTION + 1))


def test_hodges_lehmann_estimate_shifts_and_scales_with_the_differences():
    generator = np.random.default_rng(207)
    differences = generator.standard_normal(12)
    estimate = hodges_lehmann_estimate(differences)
    moved = hodges_lehmann_estimate(3.0 * differences - 2.0)
    for original, transformed in (
        (estimate.estimate, moved.estimate),
        (estimate.interval_lower, moved.interval_lower),
        (estimate.interval_upper, moved.interval_upper),
    ):
        assert transformed == pytest.approx(3.0 * original - 2.0, abs=1e-12)
    mirrored = hodges_lehmann_estimate(-differences)
    assert (mirrored.estimate, mirrored.interval_lower, mirrored.interval_upper) == pytest.approx(
        (-estimate.estimate, -estimate.interval_upper, -estimate.interval_lower), abs=1e-15
    )
    assert moved.achieved_confidence == mirrored.achieved_confidence == estimate.achieved_confidence
    assert hodges_lehmann_estimate(generator.permutation(differences)) == estimate


def test_hodges_lehmann_estimate_of_degenerate_samples():
    empty = hodges_lehmann_estimate([])
    assert empty == EstimateWithInterval(
        sample_size=0,
        estimate=None,
        interval_lower=None,
        interval_upper=None,
        achieved_confidence=None,
        requested_confidence=0.95,
    )
    single = hodges_lehmann_estimate([-0.7])
    assert (single.estimate, single.interval_lower, single.interval_upper, single.achieved_confidence) == (
        -0.7,
        None,
        None,
        None,
    )
    zeros_only = hodges_lehmann_estimate([0.0] * 8)
    assert (zeros_only.estimate, zeros_only.interval_lower, zeros_only.interval_upper) == (0.0, 0.0, 0.0)
    assert zeros_only.achieved_confidence == 1 - 2 * 5 / 256  # positive rank sums 0 to 3 of 8 ranks: 1 + 1 + 1 + 2
    all_equal = hodges_lehmann_estimate([-1.5] * 6)
    assert (all_equal.estimate, all_equal.interval_lower, all_equal.interval_upper) == (-1.5, -1.5, -1.5)


@pytest.mark.parametrize("confidence", (0.0, 1.0, -0.5, 1.5, NOT_A_NUMBER))
def test_intervals_refuse_a_confidence_level_that_is_not_between_zero_and_one(confidence):
    with pytest.raises(ValueError, match="confidence"):
        hodges_lehmann_estimate([1.0, 2.0, 3.0], confidence=confidence)
    with pytest.raises(ValueError, match="confidence"):
        median_with_order_statistic_interval([1.0, 2.0, 3.0], confidence=confidence)
    with pytest.raises(ValueError, match="confidence"):
        compare_candidate_with_baseline([1.0, 2.0, 3.0], [0.0, 0.0, 0.0], confidence=confidence)


# --------------------------------------------------------------------------------------------------
# Comparison of a candidate with a baseline
# --------------------------------------------------------------------------------------------------
def test_comparison_reports_the_direction_of_the_ranks_when_the_mean_points_the_other_way():
    # Candidate lower on 59 of 80 problems; on 4 problems its loss rose where the baseline's fell.
    differences = np.concatenate([-np.linspace(0.05, 0.6, 59), np.linspace(0.05, 0.4, 17), [20.2, 23.0, 26.1, 28.5]])
    baseline_values = np.linspace(-3.0, 1.0, 80)
    comparison = compare_candidate_with_baseline(baseline_values + differences, baseline_values)
    assert comparison["descriptive_mean_difference_depends_on_cap"]["mean"] > 1.0
    assert comparison["problems"] == 80
    assert comparison["candidate_lower_on_problems"] == 59 and comparison["candidate_higher_on_problems"] == 21
    assert comparison["share_of_problems_candidate_lower"] == 59 / 80
    assert comparison["signed_rank_test"]["one_sided_p_candidate_lower"] < 0.01
    assert comparison["signed_rank_test"]["one_sided_p_candidate_higher"] > 0.99
    assert (
        comparison["signed_rank_test"]["rank_sum_candidate_lower"]
        > comparison["signed_rank_test"]["rank_sum_candidate_higher"]
    )
    assert comparison["hodges_lehmann"]["estimate"] < 0.0
    assert comparison["hodges_lehmann"]["interval"][1] < 0.0

    # The mirror: candidate higher on 37 of 40 problems; the baseline diverged on the other 3 and sits at a cap.
    candidate_values = np.concatenate([np.linspace(-2.0, -1.0, 37) + np.linspace(0.05, 0.15, 37), [-0.6, -0.5, -0.4]])
    baseline_values = np.concatenate([np.linspace(-2.0, -1.0, 37), [6.9, 6.9, 6.9]])
    comparison = compare_candidate_with_baseline(candidate_values, baseline_values)
    assert comparison["descriptive_mean_difference_depends_on_cap"]["mean"] < -0.4
    assert comparison["descriptive_mean_difference_depends_on_cap"]["bootstrap_interval"][0] < -1.0
    assert comparison["candidate_lower_on_problems"] == 3 and comparison["candidate_higher_on_problems"] == 37
    assert comparison["share_of_problems_candidate_lower"] == 3 / 40
    assert comparison["signed_rank_test"]["one_sided_p_candidate_lower"] > 0.9999
    assert comparison["signed_rank_test"]["one_sided_p_candidate_higher"] < 1e-4
    assert comparison["hodges_lehmann"]["estimate"] > 0.0
    assert comparison["hodges_lehmann"]["interval"][0] > 0.0


def test_comparison_holds_the_test_the_estimate_the_share_and_the_descriptive_mean_of_the_differences():
    generator = np.random.default_rng(301)
    baseline_values = generator.standard_normal(30)
    candidate_values = baseline_values + np.round(generator.standard_normal(30) * 2.0 - 0.5) / 2.0
    differences = candidate_values - baseline_values
    comparison = compare_candidate_with_baseline(candidate_values, baseline_values)
    test = exact_signed_rank_test(differences)
    estimate = hodges_lehmann_estimate(differences)
    upper_bound = hodges_lehmann_upper_bound(differences)
    assert test.zero_count > 0
    assert comparison == {
        "problems": 30,
        "candidate_lower_on_problems": test.negative_count,
        "candidate_higher_on_problems": test.positive_count,
        "candidate_equal_on_problems": test.zero_count,
        "share_of_problems_candidate_lower": test.negative_count / 30,  # equal problems are in the denominator
        "signed_rank_test": {
            "rank_sum_candidate_lower": test.negative_rank_sum,
            "rank_sum_candidate_higher": test.positive_rank_sum,
            "one_sided_p_candidate_lower": test.one_sided_p_value_negative,
            "one_sided_p_candidate_higher": test.one_sided_p_value_positive,
            "two_sided_p": test.two_sided_p_value,
        },
        "hodges_lehmann": {
            "estimate": estimate.estimate,
            "interval": [estimate.interval_lower, estimate.interval_upper],
            "achieved_confidence": estimate.achieved_confidence,
            "requested_confidence": 0.95,
            "one_sided_upper_bound": upper_bound.bound,
            "one_sided_upper_bound_achieved_confidence": upper_bound.achieved_confidence,
        },
        "descriptive_mean_difference_depends_on_cap": {
            "mean": float(np.sort(differences).mean()),
            "bootstrap_interval": list(bootstrap_mean_interval(np.sort(differences))),
            "bootstrap_nominal_confidence": 0.95,
        },
    }
    lower, upper = comparison["descriptive_mean_difference_depends_on_cap"]["bootstrap_interval"]
    assert lower < comparison["descriptive_mean_difference_depends_on_cap"]["mean"] < upper


def test_comparison_is_json_data_and_keeps_the_mean_in_a_section_of_its_own_that_names_the_cap():
    comparison = compare_candidate_with_baseline(
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.9, 0.1], [0.2, 0.4, 0.3, 0.9, 0.7, 0.1, 0.4]
    )
    assert json.loads(json.dumps(comparison, allow_nan=False)) == comparison
    sections_with_a_mean = [
        name for name, section in comparison.items() if isinstance(section, dict) and "mean" in section
    ]
    assert sections_with_a_mean == ["descriptive_mean_difference_depends_on_cap"]
    assert set(comparison["descriptive_mean_difference_depends_on_cap"]) == {
        "mean",
        "bootstrap_interval",
        "bootstrap_nominal_confidence",
    }
    sections_with_a_p_value = [
        name
        for name, section in comparison.items()
        if isinstance(section, dict) and any("_p" in key for key in section)
    ]
    assert sections_with_a_p_value == ["signed_rank_test"]
    assert not any("mean" in key for key in comparison["signed_rank_test"])
    assert not any("mean" in key for key in comparison if key != "descriptive_mean_difference_depends_on_cap")


def test_comparison_does_not_depend_on_the_order_of_the_problems():
    generator = np.random.default_rng(302)
    baseline_values = generator.standard_normal(40)
    candidate_values = baseline_values + generator.standard_t(2, size=40) - 0.3
    comparison = compare_candidate_with_baseline(candidate_values, baseline_values)
    for _ in range(3):
        order = generator.permutation(40)
        assert compare_candidate_with_baseline(candidate_values[order], baseline_values[order]) == comparison


def test_comparison_uses_one_confidence_level_for_both_intervals():
    generator = np.random.default_rng(303)
    differences = generator.standard_normal(20)
    comparison = compare_candidate_with_baseline(differences, np.zeros(20), confidence=0.8)
    estimate = hodges_lehmann_estimate(differences, confidence=0.8)
    assert comparison["hodges_lehmann"]["requested_confidence"] == 0.8
    assert 0.8 <= comparison["hodges_lehmann"]["achieved_confidence"] == estimate.achieved_confidence < 0.95
    assert comparison["hodges_lehmann"]["interval"] == [estimate.interval_lower, estimate.interval_upper]
    upper_bound = hodges_lehmann_upper_bound(differences, confidence=0.8)
    assert comparison["hodges_lehmann"]["one_sided_upper_bound"] == upper_bound.bound
    assert 0.8 <= comparison["hodges_lehmann"]["one_sided_upper_bound_achieved_confidence"] < 0.95
    assert comparison["descriptive_mean_difference_depends_on_cap"]["bootstrap_nominal_confidence"] == 0.8
    assert comparison["descriptive_mean_difference_depends_on_cap"]["bootstrap_interval"] == list(
        bootstrap_mean_interval(np.sort(differences), confidence=0.8)
    )


def test_comparison_of_identical_rules_of_few_problems_and_of_no_problems():
    values = [0.5, -1.0, 2.0, 0.25, 0.0, 3.0, -2.0]
    identical = compare_candidate_with_baseline(values, values)
    assert identical["candidate_equal_on_problems"] == identical["problems"] == 7
    assert identical["share_of_problems_candidate_lower"] == 0.0
    assert identical["signed_rank_test"] == {
        "rank_sum_candidate_lower": 0.0,
        "rank_sum_candidate_higher": 0.0,
        "one_sided_p_candidate_lower": 1.0,
        "one_sided_p_candidate_higher": 1.0,
        "two_sided_p": 1.0,
    }
    assert identical["hodges_lehmann"]["estimate"] == 0.0 and identical["hodges_lehmann"]["interval"] == [0.0, 0.0]
    assert identical["descriptive_mean_difference_depends_on_cap"]["mean"] == 0.0
    assert identical["descriptive_mean_difference_depends_on_cap"]["bootstrap_interval"] == [0.0, 0.0]

    # differences -1, -0.5 and -0.5 with the Walsh averages -1, -0.75, -0.75, -0.5, -0.5 and -0.5
    few = compare_candidate_with_baseline([1.0, 2.0, 3.0], [2.0, 2.5, 3.5])
    assert few["hodges_lehmann"] == {
        "estimate": -0.625,
        "interval": None,
        "achieved_confidence": None,
        "requested_confidence": 0.95,
        "one_sided_upper_bound": None,
        "one_sided_upper_bound_achieved_confidence": None,
    }
    assert few["signed_rank_test"]["one_sided_p_candidate_lower"] == 1 / 8

    empty = compare_candidate_with_baseline([], [])
    assert json.loads(json.dumps(empty, allow_nan=False)) == empty
    assert empty["problems"] == 0 and empty["share_of_problems_candidate_lower"] is None
    assert empty["signed_rank_test"]["one_sided_p_candidate_lower"] == 1.0
    assert empty["signed_rank_test"]["one_sided_p_candidate_higher"] == 1.0
    assert empty["signed_rank_test"]["two_sided_p"] == 1.0
    assert empty["hodges_lehmann"]["estimate"] is None and empty["hodges_lehmann"]["interval"] is None
    assert empty["descriptive_mean_difference_depends_on_cap"]["mean"] is None
    assert empty["descriptive_mean_difference_depends_on_cap"]["bootstrap_interval"] is None


def test_comparison_refuses_values_that_are_not_paired():
    with pytest.raises(ValueError, match="same problems"):
        compare_candidate_with_baseline([0.0, 1.0], [0.0])
    with pytest.raises(ValueError, match="one sequence"):
        compare_candidate_with_baseline([[0.0, 1.0], [2.0, 3.0]], [[0.0, 1.0], [2.0, 3.0]])


# --------------------------------------------------------------------------------------------------
# Missing and infinite values
# --------------------------------------------------------------------------------------------------
FUNCTIONS_OF_ONE_SAMPLE = (
    exact_signed_rank_test,
    hodges_lehmann_estimate,
    exact_sign_test,
    median_with_order_statistic_interval,
)


@pytest.mark.parametrize("function", FUNCTIONS_OF_ONE_SAMPLE, ids=lambda function: function.__name__)
@pytest.mark.parametrize("bad_value", (NOT_A_NUMBER, INFINITY, -INFINITY, None))
@pytest.mark.parametrize("position", (0, 3, 6))
def test_functions_of_one_sample_refuse_a_nan_or_an_infinite_value_in_any_position(function, bad_value, position):
    values = [0.4, -1.0, 0.0, 2.5, -0.3, 0.9, 1.7]
    function(values)
    values[position] = bad_value
    with pytest.raises(ValueError, match="finite"):
        function(values)


@pytest.mark.parametrize("bad_value", (NOT_A_NUMBER, INFINITY, -INFINITY, None))
@pytest.mark.parametrize("position", (0, 2, 4))
def test_comparison_refuses_a_nan_or_an_infinite_value_of_either_rule_in_any_position(bad_value, position):
    good_values = [0.4, -1.0, 0.0, 2.5, -0.3]
    bad_values = list(good_values)
    bad_values[position] = bad_value
    with pytest.raises(ValueError, match="candidate values must be finite"):
        compare_candidate_with_baseline(bad_values, good_values)
    with pytest.raises(ValueError, match="baseline values must be finite"):
        compare_candidate_with_baseline(good_values, bad_values)


@pytest.mark.parametrize("function", (intersection_union_p_value, holm_adjusted_p_values))
@pytest.mark.parametrize("bad_value", (NOT_A_NUMBER, None, INFINITY, -0.01, 1.01))
@pytest.mark.parametrize("position", (0, 1, 2))
def test_functions_of_p_values_refuse_a_missing_value_and_a_value_outside_zero_to_one_in_any_position(
    function, bad_value, position
):
    p_values = [0.01, 0.2, 0.02]
    function(p_values)
    p_values[position] = bad_value
    with pytest.raises(ValueError, match="p-value"):
        function(p_values)


def test_bootstrap_interval_of_a_sample_with_a_nan_is_nan_at_both_ends():
    # the comparison refuses such a sample before it reaches the bootstrap
    assert all(math.isnan(end) for end in bootstrap_mean_interval([0.1, NOT_A_NUMBER, 0.3]))


# --------------------------------------------------------------------------------------------------
# Several tests: intersection-union claim and Holm's adjustment
# --------------------------------------------------------------------------------------------------
def test_intersection_union_p_value_is_the_largest_p_value():
    assert intersection_union_p_value([0.001, 0.2, 0.03]) == 0.2
    assert intersection_union_p_value((0.04,)) == 0.04
    assert intersection_union_p_value(np.array([0.0, 1.0, 0.5])) == 1.0
    assert type(intersection_union_p_value(np.array([0.25, 0.125]))) is float


def test_intersection_union_p_value_refuses_an_empty_list():
    with pytest.raises(ValueError, match="one test or more"):
        intersection_union_p_value([])


def test_intersection_union_claim_keeps_its_level_when_the_candidate_is_no_better_in_one_family():
    level = 0.05
    sample_count = 2000
    generator = np.random.default_rng(401)
    accepted_with_one_null_family = 0
    accepted_with_one_worse_family = 0
    for _ in range(sample_count):
        clearly_lower = [generator.standard_normal(15) - 1.5 for _ in range(2)]
        no_difference = generator.standard_t(2, size=15)
        p_values = [exact_signed_rank_test(family).one_sided_p_value_negative for family in clearly_lower]
        null_p_value = exact_signed_rank_test(no_difference).one_sided_p_value_negative
        worse_p_value = exact_signed_rank_test(no_difference + 1.5).one_sided_p_value_negative
        accepted_with_one_null_family += intersection_union_p_value(p_values + [null_p_value]) <= level
        accepted_with_one_worse_family += intersection_union_p_value(p_values + [worse_p_value]) <= level
    three_standard_errors = 3.0 * math.sqrt(level * (1.0 - level) / sample_count)
    assert 0.03 < accepted_with_one_null_family / sample_count <= level + three_standard_errors
    assert accepted_with_one_worse_family == 0


def holm_adjustment_from_the_definition(p_values):
    """Adjusted p-value of a hypothesis: the largest of min(1, (m - j + 1) p_(j)) over the j up to its own rank.

    m is the number of hypotheses and p_(j) the j-th smallest p-value.
    """
    family_size = len(p_values)
    ascending = sorted(p_values)
    return [
        max(
            min(1.0, (family_size - position) * ascending[position])
            for position in range(family_size)
            if ascending[position] <= p_value
        )
        for p_value in p_values
    ]


def test_holm_adjustment_equals_the_step_down_definition_on_random_families():
    generator = np.random.default_rng(402)
    for _ in range(300):
        family_size = int(generator.integers(1, 12))
        kind = int(generator.integers(0, 3))
        if kind == 0:
            p_values = generator.random(family_size)
        elif kind == 1:
            p_values = np.round(generator.random(family_size), 1)  # ties, zeros and ones
        else:
            p_values = generator.random(family_size) ** 6  # small p-values
        adjusted = holm_adjusted_p_values(p_values)
        assert adjusted == pytest.approx(holm_adjustment_from_the_definition(list(p_values)), rel=1e-12, abs=0.0)
        assert all(raw <= value <= 1.0 for raw, value in zip(p_values, adjusted))
        ranked = np.argsort(p_values, kind="stable")
        assert all(adjusted[first] <= adjusted[second] for first, second in zip(ranked[:-1], ranked[1:]))


def test_holm_adjustment_of_small_families():
    assert holm_adjusted_p_values([]) == []
    assert holm_adjusted_p_values([0.03]) == [0.03]
    assert holm_adjusted_p_values([0.01, 0.01, 0.01]) == pytest.approx([0.03, 0.03, 0.03])
    assert holm_adjusted_p_values([1.0, 0.02, 1.0]) == pytest.approx([1.0, 0.06, 1.0])
    assert holm_adjusted_p_values(np.array([0.2, 0.01])) == pytest.approx([0.2, 0.02])


def test_two_claims_at_p_0_04_both_hold_as_one_joint_claim_and_neither_holds_after_holm_adjustment():
    # the two functions answer different questions: "all of these" and "which of these"
    assert intersection_union_p_value([0.04, 0.04]) == 0.04
    assert holm_adjusted_p_values([0.04, 0.04]) == pytest.approx([0.08, 0.08])


# --------------------------------------------------------------------------------------------------
# Several runs: sign test
# --------------------------------------------------------------------------------------------------
def test_sign_test_equals_the_binomial_test_of_scipy_in_both_directions():
    generator = np.random.default_rng(501)
    for _ in range(200):
        sample_size = int(generator.integers(1, 60))
        differences = np.round(generator.standard_normal(sample_size) * 1.5 + generator.choice([-0.6, 0.0, 0.6]))
        result = exact_sign_test(differences)
        nonzero_count = result.negative_count + result.positive_count
        assert result.zero_count == int((differences == 0.0).sum())
        assert result.sample_size == sample_size == nonzero_count + result.zero_count
        if nonzero_count == 0:
            continue
        for p_value, reference in (
            (result.one_sided_p_value_negative, binomtest(result.negative_count, nonzero_count, alternative="greater")),
            (result.one_sided_p_value_positive, binomtest(result.positive_count, nonzero_count, alternative="greater")),
            (result.two_sided_p_value, binomtest(result.negative_count, nonzero_count, alternative="two-sided")),
        ):
            assert p_value == pytest.approx(float(reference.pvalue), rel=SCIPY_RELATIVE_TOLERANCE, abs=0.0)


@pytest.mark.parametrize("nonzero_count", range(0, 11))
def test_sign_test_equals_the_enumeration_of_all_sign_assignments(nonzero_count):
    positive_counts = all_sign_assignments(nonzero_count).sum(axis=1)
    for observed_positive_count in range(nonzero_count + 1):
        differences = [1.0] * observed_positive_count + [-2.0] * (nonzero_count - observed_positive_count) + [0.0, 0.0]
        result = exact_sign_test(differences)
        assert result.one_sided_p_value_negative == float(np.mean(positive_counts <= observed_positive_count))
        assert result.one_sided_p_value_positive == float(np.mean(positive_counts >= observed_positive_count))
        assert result.two_sided_p_value == float(
            np.mean(np.abs(positive_counts - nonzero_count / 2) >= abs(observed_positive_count - nonzero_count / 2))
        )


def test_sign_test_counts_zeros_and_leaves_them_out_of_the_p_values():
    result = exact_sign_test([-1.0] * 9 + [0.5, 0.0, 0.0])
    assert result == SignTest(
        sample_size=12,
        negative_count=9,
        positive_count=1,
        zero_count=2,
        one_sided_p_value_negative=11 / 1024,  # at most 1 positive of 10
        one_sided_p_value_positive=1023 / 1024,  # at most 9 negative of 10
        two_sided_p_value=22 / 1024,
    )
    without_zeros = exact_sign_test([-1.0] * 9 + [0.5])
    assert without_zeros.one_sided_p_value_negative == result.one_sided_p_value_negative
    assert without_zeros.two_sided_p_value == result.two_sided_p_value


def test_sign_test_of_an_empty_sample_and_of_zeros_only_has_p_values_of_one():
    for differences, zero_count in (([], 0), ([0.0, 0.0, -0.0], 3)):
        result = exact_sign_test(differences)
        assert (result.negative_count, result.positive_count, result.zero_count) == (0, 0, zero_count)
        assert (
            result.one_sided_p_value_negative,
            result.one_sided_p_value_positive,
            result.two_sided_p_value,
        ) == (1.0, 1.0, 1.0)


@pytest.mark.parametrize("nonzero_count", range(1, 41))
def test_one_sided_sign_test_never_exceeds_its_level(nonzero_count):
    probability_of_positive_count = [
        math.comb(nonzero_count, count) / 2**nonzero_count for count in range(nonzero_count + 1)
    ]
    p_value_of_positive_count = [
        exact_sign_test([1.0] * count + [-1.0] * (nonzero_count - count)).one_sided_p_value_negative
        for count in range(nonzero_count + 1)
    ]
    for level in (0.01, 0.05, 0.1):
        size = sum(
            probability
            for probability, p_value in zip(probability_of_positive_count, p_value_of_positive_count)
            if p_value <= level
        )
        assert size <= level
    # five negative values of five are the first sample that rejects at five percent
    assert (p_value_of_positive_count[0] <= 0.05) == (nonzero_count >= 5)


def test_sign_test_with_ten_thousand_differences_is_still_exact():
    result = exact_sign_test([-1.0] * 5100 + [1.0] * 4900)
    reference = binomtest(5100, 10000, alternative="greater")
    assert result.one_sided_p_value_negative == pytest.approx(float(reference.pvalue), rel=1e-9, abs=0.0)
    assert 0.02 < result.one_sided_p_value_negative < 0.03


# --------------------------------------------------------------------------------------------------
# Several runs: median and its interval
# --------------------------------------------------------------------------------------------------
def test_median_interval_for_ten_values_runs_from_the_2nd_to_the_9th_value_with_level_0_9785():
    values = [0.9, -1.4, 0.2, 3.1, -0.6, 1.2, 0.4, -2.2, 0.7, 5.0]
    estimate = median_with_order_statistic_interval(values)
    assert estimate.estimate == 0.55
    assert (estimate.interval_lower, estimate.interval_upper) == (-1.4, 3.1)
    assert estimate.achieved_confidence == 1 - 22 / 1024 == 0.978515625
    assert (estimate.sample_size, estimate.requested_confidence) == (10, 0.95)


def test_median_interval_covers_the_median_in_1002_of_the_1024_sign_assignments_of_ten_values():
    # A value lies below or above the median of a continuous distribution with probability one half each.
    distances_from_the_median = np.random.default_rng(601).uniform(0.1, 3.0, size=10)
    covering = 0
    for signs in all_sign_assignments(10):
        covering += covers(median_with_order_statistic_interval(distances_from_the_median * (2.0 * signs - 1.0)), 0.0)
    assert covering == 1002  # coverage 0.9785


def test_median_interval_equals_the_quantile_interval_of_scipy():
    generator = np.random.default_rng(602)
    for sample_size in range(1, 61):
        values = generator.standard_normal(sample_size)
        estimate = median_with_order_statistic_interval(values, confidence=0.95)
        reference = quantile_test(values, q=0.0, p=0.5).confidence_interval(confidence_level=0.95)
        assert estimate.estimate == pytest.approx(float(np.median(values)), abs=1e-15)
        if sample_size < 6:
            assert (estimate.interval_lower, estimate.interval_upper, estimate.achieved_confidence) == (
                None,
                None,
                None,
            )
            assert math.isnan(reference.low) and math.isnan(reference.high)
        else:
            assert (estimate.interval_lower, estimate.interval_upper) == (reference.low, reference.high)
            assert 0.95 <= estimate.achieved_confidence < 1.0


@pytest.mark.parametrize("sample_size", range(6, 31))
def test_achieved_confidence_of_the_median_interval_is_one_minus_twice_the_binomial_tail(sample_size):
    values = np.arange(1.0, sample_size + 1.0)  # the value at rank r is r
    estimate = median_with_order_statistic_interval(values)
    rank = int(estimate.interval_lower)
    assert estimate.interval_upper == sample_size + 1 - rank

    def probability_of_fewer_values_below_the_median_than(count):
        return sum(math.comb(sample_size, below) for below in range(count)) / 2**sample_size

    assert estimate.achieved_confidence == 1.0 - 2.0 * probability_of_fewer_values_below_the_median_than(rank)
    assert probability_of_fewer_values_below_the_median_than(rank) <= 0.025
    assert probability_of_fewer_values_below_the_median_than(rank + 1) > 0.025  # the next rank misses too often


def test_no_median_interval_below_six_values_at_95_percent():
    values = [0.3, -1.2, 0.8, 2.0, -0.1, 0.5]
    for sample_size in range(1, 6):
        estimate = median_with_order_statistic_interval(values[:sample_size])
        assert estimate.estimate == float(np.median(values[:sample_size]))
        assert (estimate.interval_lower, estimate.interval_upper, estimate.achieved_confidence) == (None, None, None)
    six = median_with_order_statistic_interval(values)
    assert (six.interval_lower, six.interval_upper, six.achieved_confidence) == (-1.2, 2.0, 1 - 2 / 64)
    # the range of five values covers with probability 0.9375: enough for 0.9, not for 0.95
    five_at_ninety_percent = median_with_order_statistic_interval(values[:5], confidence=0.9)
    assert (five_at_ninety_percent.interval_lower, five_at_ninety_percent.interval_upper) == (-1.2, 2.0)
    assert five_at_ninety_percent.achieved_confidence == 0.9375


@pytest.mark.parametrize(
    "support, probabilities, medians",
    (
        ([0.0, 1.0, 2.0], [0.3, 0.4, 0.3], [1.0]),
        ([0.0, 1.0, 5.0], [0.5, 0.2, 0.3], [0.0, 0.5, 1.0]),  # every value from 0 to 1 is a median
        ([-1.0, 0.0, 3.0, 4.0], [0.1, 0.7, 0.1, 0.1], [0.0]),
    ),
)
def test_median_interval_covers_at_least_at_its_level_when_values_are_tied(support, probabilities, medians):
    for sample_size in (6, 9, 10):
        coverage = {median: 0.0 for median in medians}
        achieved_confidence = None
        for indices, probability in probability_of_each_multiset(len(support), probabilities, sample_size):
            estimate = median_with_order_statistic_interval([support[index] for index in indices])
            achieved_confidence = estimate.achieved_confidence
            for median in medians:
                coverage[median] += probability * covers(estimate, median)
        assert achieved_confidence >= 0.95
        # the sum of the probabilities is rounded; a median with half of the probability on each side is
        # covered exactly at the level
        assert all(value >= achieved_confidence - 1e-12 for value in coverage.values()), (sample_size, coverage)


def test_median_of_degenerate_samples():
    empty = median_with_order_statistic_interval([])
    assert (empty.sample_size, empty.estimate, empty.interval_lower, empty.achieved_confidence) == (0, None, None, None)
    single = median_with_order_statistic_interval([2.5])
    assert (single.estimate, single.interval_lower, single.interval_upper, single.achieved_confidence) == (
        2.5,
        None,
        None,
        None,
    )
    all_equal = median_with_order_statistic_interval([-0.25] * 7)
    assert (all_equal.estimate, all_equal.interval_lower, all_equal.interval_upper) == (-0.25, -0.25, -0.25)
    assert all_equal.achieved_confidence == 1 - 2 / 128
    assert median_with_order_statistic_interval([3.0, 1.0, 2.0, 5.0]).estimate == 2.5


def test_median_and_sign_test_do_not_depend_on_the_order_of_the_values():
    generator = np.random.default_rng(603)
    values = np.round(generator.standard_normal(11) * 2.0) / 2.0
    shuffled = generator.permutation(values)
    assert median_with_order_statistic_interval(shuffled) == median_with_order_statistic_interval(values)
    assert exact_sign_test(shuffled) == exact_sign_test(values)


# --------------------------------------------------------------------------------------------------
# Documentation
# --------------------------------------------------------------------------------------------------
def test_module_docstring_cites_berger_under_the_title_of_the_article():
    documentation = " ".join(update_rule_statistics.__doc__.split())
    assert "Berger, R. L. (1982). Multiparameter Hypothesis Testing and Acceptance Sampling." in documentation
    assert "Multiple parameter hypothesis testing" not in documentation


def test_module_docstring_names_exactly_the_functions_that_are_marked_as_old():
    # Holds before and after the old functions are removed; fails when the docstring and the module disagree.
    documentation = " ".join(update_rule_statistics.__doc__.split())
    paragraph_on_old_functions = documentation.partition("Old functions.")[2]
    sentence_that_lists_the_old_functions = paragraph_on_old_functions.partition(" are kept unchanged until")[0]
    names_in_the_sentence = sorted(re.findall(r"``(\w+)``", sentence_that_lists_the_old_functions))
    functions_marked_as_old = sorted(
        name
        for name, member in vars(update_rule_statistics).items()
        if inspect.isfunction(member)
        and member.__module__ == update_rule_statistics.__name__
        and (member.__doc__ or "").startswith("Old:")
    )
    assert names_in_the_sentence == functions_marked_as_old
