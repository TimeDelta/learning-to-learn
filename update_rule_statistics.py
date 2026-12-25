"""Statistics for comparing one update rule with several baselines on the same problems.

Every comparison is paired: both rules ran on the same problems from the same initial parameters, and the
quantity compared is the per-problem difference of log loss ratios (candidate minus baseline; negative
means the candidate is better).

* ``paired_comparison`` gives the mean and median difference, a percentile bootstrap interval for the mean
  (problems are resampled with replacement), the two-sided Wilcoxon signed-rank p-value and the number of
  problems on which the candidate is better.
* ``wilcoxon_test`` names the method it used. Without zero or tied differences and with at most
  ``LARGEST_SAMPLE_FOR_EXACT_WILCOXON`` pairs it uses the exact null distribution. Otherwise it uses the
  normal approximation with Pratt's treatment of zeros: zero differences take part in the ranking and
  their ranks are then left out of the statistic (Pratt 1959, "Remarks on zeros and ties in the Wilcoxon
  signed rank procedures", Journal of the American Statistical Association 54(287)). Zero differences
  occur here when two rules both reach the floor or both diverge on a problem.
* ``holm_adjusted_p_values`` applies Holm's step-down correction to a family of p-values. It controls the
  probability of one or more false rejections in the family without assuming independence (Holm 1979,
  "A simple sequentially rejective multiple test procedure", Scandinavian Journal of Statistics 6(2)).
* ``largest_p_value`` is the p-value of the claim "the candidate differs from EVERY baseline": that claim
  is an intersection-union test, which rejects only when each single test rejects, and its p-value is the
  largest of the single p-values with no further correction (Berger 1982, "Multiple parameter hypothesis
  testing and acceptance sampling", Technometrics 24(4)).
* ``sign_test_two_sided_p_value`` is the exact binomial test on the signs of differences. It is meant for
  independent runs as the unit of analysis, where the number of runs is small.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest, wilcoxon

BOOTSTRAP_RESAMPLE_COUNT = 10_000
BOOTSTRAP_CONFIDENCE = 0.95
LARGEST_SAMPLE_FOR_EXACT_WILCOXON = 50


def bootstrap_mean_interval(
    values: Sequence[float],
    confidence: float = BOOTSTRAP_CONFIDENCE,
    resample_count: int = BOOTSTRAP_RESAMPLE_COUNT,
    random_seed: int = 0,
) -> Tuple[float, float]:
    """Percentile bootstrap interval for the mean of ``values``."""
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


def wilcoxon_test(candidate_values: Sequence[float], baseline_values: Sequence[float]) -> Tuple[float, str]:
    """Two-sided Wilcoxon signed-rank p-value and the name of the method that produced it."""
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
    """Two-sided Wilcoxon signed-rank p-value; 1.0 when no pair differs."""
    return wilcoxon_test(candidate_values, baseline_values)[0]


def sign_test_two_sided_p_value(differences: Sequence[float]) -> float:
    """Exact two-sided binomial test that negative and positive differences are equally likely."""
    difference = np.asarray(differences, dtype=float)
    negative_count = int((difference < 0.0).sum())
    nonzero_count = int((difference != 0.0).sum())
    if nonzero_count == 0:
        return 1.0
    return float(binomtest(negative_count, nonzero_count, 0.5, alternative="two-sided").pvalue)


def paired_comparison(candidate_values: Sequence[float], baseline_values: Sequence[float]) -> Dict:
    """Compare two rules on the same problems; values are log ratios, lower is better."""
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


def holm_adjusted_p_values(p_values: Sequence[float]) -> List[float]:
    """Holm's step-down adjustment, returned in the order of ``p_values``."""
    family_size = len(p_values)
    order = sorted(range(family_size), key=lambda index: p_values[index])
    adjusted = [0.0] * family_size
    running_maximum = 0.0
    for rank, index in enumerate(order):
        candidate_value = min(1.0, (family_size - rank) * float(p_values[index]))
        running_maximum = max(running_maximum, candidate_value)
        adjusted[index] = running_maximum
    return adjusted


def largest_p_value(p_values: Sequence[float]) -> float:
    """p-value of the claim that every one of the tested differences is real (intersection-union test)."""
    return float(max(p_values)) if len(p_values) else float("nan")
