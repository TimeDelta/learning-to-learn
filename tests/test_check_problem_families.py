"""Tests of scripts/check_problem_families.py, the benchmark gate of the problem families: the three criterion
functions on constructed values with their boundaries, the thresholds and defaults of the brief, the eligibility of
families over task seeds, the arguments that the script refuses or accepts, check_problem_families with check_family
replaced, check_family on the tiny least-squares problems with parts replaced and one run on a tiny configuration
(every family, 3 problems, 5 and 8 steps, one task seed; about 15 s on a busy machine)."""

from __future__ import annotations

import contextlib
import dataclasses
import io
import itertools
import json
import logging
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest
from conftest import load_script

import evolve_update_rules
from update_rule_evaluation import (
    INVALID_SCORE,
    LOG_RATIO_CAP,
    TENSOR_FUNCTION_SETS,
    RuleEvaluator,
    RuleScore,
    score_rule,
)
from update_rule_graph import SEED_RULES, build_seed_genomes, scale_learning_rate
from update_rule_problems import PROBLEM_FAMILIES, STREAMING_POOL_STEPS
from update_rule_statistics import exact_signed_rank_test

gate = load_script("check_problem_families")

TINY_TASK_SEED = 40
TINY_PROBLEMS = 3
TINY_STEPS = 5
TINY_LONG_HORIZON_STEPS = 8
TINY_GATE_ARGUMENTS = ["--task-seeds", str(TINY_TASK_SEED), "--workers", "1"]
TINY_GATE_ARGUMENTS += ["--meta-training-problems", str(TINY_PROBLEMS), "--held-out-problems", str(TINY_PROBLEMS)]
TINY_GATE_ARGUMENTS += ["--steps", str(TINY_STEPS), "--long-horizon-steps", str(TINY_LONG_HORIZON_STEPS)]
STEPS_BY_HORIZON = {"steps": TINY_STEPS, "long_horizon_steps": TINY_LONG_HORIZON_STEPS}


def problem_digests_of(problems) -> List[str]:
    return [evolve_update_rules.problem_digest(problem) for problem in problems]


# --------------------------------------------------------------------------------------------------
# Criterion 1: ranking
# --------------------------------------------------------------------------------------------------
def values_with_ranks(ranks, scale=1.0):
    """Values whose ranks are ``ranks``: a monotone transformation of them, so that only the ranks are equal."""
    return [scale * (rank**3) - 7.0 for rank in ranks]


def test_a_rank_correlation_of_exactly_the_threshold_passes():
    # 1 - 6 * (0 + 4 + 0 + 4 + 0) / (5 * 24) = 0.6
    result = gate.ranking_criterion(values_with_ranks([1, 2, 3, 4, 5]), values_with_ranks([1, 4, 3, 2, 5], 0.01))
    assert result["reference_rule_count"] == 5
    assert result["spearman_rank_correlation"] == pytest.approx(0.6, abs=1e-12)
    assert result["passes"] is True


@pytest.mark.parametrize(
    "held_out_ranks, correlation, passes",
    [
        # squared rank differences add up to 66: 1 - 6 * 66 / (10 * 99) = 0.6
        ([4, 2, 5, 1, 9, 6, 3, 10, 7, 8], 0.6, True),
        # squared rank differences add up to 68: 1 - 6 * 68 / (10 * 99) = 0.5879
        ([5, 4, 1, 2, 9, 3, 6, 10, 8, 7], 1.0 - 6.0 * 68.0 / 990.0, False),
    ],
)
def test_the_ranking_boundary_with_ten_rules(held_out_ranks, correlation, passes):
    result = gate.ranking_criterion(values_with_ranks(range(1, 11)), values_with_ranks(held_out_ranks, 0.001))
    assert result["spearman_rank_correlation"] == pytest.approx(correlation, abs=1e-12)
    assert result["passes"] is passes


def test_a_rank_correlation_just_below_the_threshold_fails():
    # 100 rules. Swapping the ranks at positions i and j adds 2 * (j - i)^2 to the sum of squared rank differences;
    # these disjoint swaps add 66662, so the correlation is 1 - 6 * 66662 / (100 * 9999) = 0.599988
    held_out_ranks = list(range(1, 101))
    for first_position, second_position in [(0, 99), (1, 98), (2, 97), (3, 74), (75, 82), (83, 85), (86, 87), (88, 89)]:
        held_out_ranks[first_position], held_out_ranks[second_position] = (
            held_out_ranks[second_position],
            held_out_ranks[first_position],
        )
    result = gate.ranking_criterion(values_with_ranks(range(1, 101)), values_with_ranks(held_out_ranks, 0.001))
    assert result["spearman_rank_correlation"] == pytest.approx(1.0 - 6.0 * 66662.0 / 999900.0, abs=1e-12)
    assert result["spearman_rank_correlation"] < 0.6
    assert result["passes"] is False


def test_tied_values_share_their_mean_rank():
    # The mean ranks are (4, 6, 1.5, 1.5, 4, 4) and (5, 3, 1.5, 1.5, 5, 5): their deviations from the mean rank 3.5
    # give a covariance sum of 9 and variance sums of 15 and 15, so Pearson's correlation of the ranks is 9 / 15.
    result = gate.ranking_criterion([2.0, 3.0, 0.0, 0.0, 2.0, 2.0], [3.0, 2.0, 0.0, 0.0, 3.0, 3.0])
    assert result["spearman_rank_correlation"] == pytest.approx(0.6, abs=1e-12)
    assert result["passes"] is True


@pytest.mark.parametrize(
    "meta_training_means, held_out_means",
    [([], []), ([-1.0], [-2.0]), ([-1.0, -2.0, -3.0], [-0.5, -0.5, -0.5]), ([-1.0, -1.0], [-0.2, -0.5])],
)
def test_without_a_rank_correlation_the_ranking_fails(meta_training_means, held_out_means):
    result = gate.ranking_criterion(meta_training_means, held_out_means)
    assert math.isnan(result["spearman_rank_correlation"])
    assert result["passes"] is False


def test_the_regret_is_the_held_out_mean_of_the_rule_ranked_first_minus_the_lowest():
    # rules 1 and 3 tie on meta-training: the first of them is ranked first
    result = gate.ranking_criterion([0.1, -0.5, 0.3, -0.5], [-0.2, -0.1, -0.4, -0.3])
    assert result["index_ranked_first_on_meta_training"] == 1
    assert result["index_lowest_on_held_out"] == 2
    assert result["regret"] == pytest.approx(-0.1 - -0.4)
    best_rule_also_lowest = gate.ranking_criterion([0.1, -0.5, 0.3], [-0.2, -0.6, -0.4])
    assert best_rule_also_lowest["regret"] == 0.0
    without_rules = gate.ranking_criterion([], [])
    assert without_rules["index_ranked_first_on_meta_training"] is None and math.isnan(without_rules["regret"])


# --------------------------------------------------------------------------------------------------
# Criterion 2: separation
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("separated_pair_count, passes", [(9, False), (10, True), (11, True)])
def test_separation_needs_ten_of_the_forty_five_pairs_below_the_level(separated_pair_count, passes):
    p_values = [0.01] * separated_pair_count + [0.5] * (45 - separated_pair_count)
    assert gate.separation_criterion(p_values) == {
        "pair_count": 45,
        "separated_pair_count": separated_pair_count,
        "passes": passes,
    }


def test_a_p_value_of_exactly_the_level_does_not_separate_a_pair():
    result = gate.separation_criterion([0.01] * 9 + [0.05] + [0.5] * 35)
    assert result["separated_pair_count"] == 9
    assert result["passes"] is False


def test_a_p_value_just_below_the_level_separates_a_pair():
    assert gate.separation_criterion([0.0499] * 10 + [0.5] * 35) == {
        "pair_count": 45,
        "separated_pair_count": 10,
        "passes": True,
    }


def test_the_pairwise_p_values_are_two_sided_signed_rank_tests_of_every_pair():
    first = [-1.0, -2.0, -0.5, -1.5, -3.0, -0.2, -0.7, -1.1]
    values_by_rule = {
        "first": first,
        # higher on every problem: the two-sided p-value is 2 / 2^8, the smallest one with 8 problems
        "second": [value + 1.0 for value in first],
        "third": [value + shift for value, shift in zip(first, [0.3, -0.1, 0.2, -0.4, 0.5, 0.1, -0.2, 0.6])],
    }
    entries = gate.pairwise_two_sided_p_values(values_by_rule)
    assert [entry["rules"] for entry in entries] == [["first", "second"], ["first", "third"], ["second", "third"]]
    assert entries[0]["two_sided_p_value"] == 2.0 / 2**8
    for entry in entries:
        first_rule, second_rule = entry["rules"]
        differences = np.subtract(values_by_rule[first_rule], values_by_rule[second_rule])
        assert entry["two_sided_p_value"] == exact_signed_rank_test(differences).two_sided_p_value
    assert 0.05 < entries[1]["two_sided_p_value"] < 1.0


# --------------------------------------------------------------------------------------------------
# Criterion 3: rise of the validation loss
# --------------------------------------------------------------------------------------------------
def test_a_rise_of_exactly_one_percent_is_not_a_rise():
    # the log ratios share the initial loss, so a difference of log(1.01) is a loss 1.01 times higher
    assert gate.is_rise(0.0, math.log(1.01), False, False) is False
    assert gate.is_rise(0.0, math.log(1.0101), False, False) is True
    assert gate.is_rise(-3.0, -3.0 + math.log(1.01) - 1e-9, False, False) is False
    assert gate.is_rise(-3.0, -3.0 + math.log(1.01) + 1e-9, False, False) is True
    assert gate.is_rise(-1.0, -2.0, False, False) is False


@pytest.mark.parametrize(
    "log_ratio_at_steps, log_ratio_at_long_horizon, diverged_at_steps, diverged_at_long_horizon",
    [
        # diverged before --steps: the cap at both horizons
        (LOG_RATIO_CAP, LOG_RATIO_CAP, True, True),
        # validation loss above the cap at --steps, below it at the long horizon
        (LOG_RATIO_CAP, -2.0, True, False),
        # diverged after --steps from a loss within 1 percent of the cap
        (LOG_RATIO_CAP - 0.001, LOG_RATIO_CAP, False, True),
        # whatever the values: divergence decides
        (-1.0, -2.0, False, True),
    ],
)
def test_a_run_that_diverged_at_either_horizon_counts_as_a_rise(
    log_ratio_at_steps, log_ratio_at_long_horizon, diverged_at_steps, diverged_at_long_horizon
):
    assert gate.is_rise(log_ratio_at_steps, log_ratio_at_long_horizon, False, False) is False
    assert gate.is_rise(log_ratio_at_steps, log_ratio_at_long_horizon, diverged_at_steps, diverged_at_long_horizon)


@pytest.mark.parametrize(
    "rise_count, run_count, passes",
    [(3, 10, True), (4, 10, False), (12, 40, True), (13, 40, False), (120, 400, True), (121, 400, False)],
)
def test_a_rise_share_of_exactly_thirty_percent_passes(rise_count, run_count, passes):
    rises = [True] * rise_count + [False] * (run_count - rise_count)
    log_ratios_at_long_horizon = [-0.5 if rise else -1.5 for rise in rises]
    no_divergence = [False] * run_count
    result = gate.rise_criterion([-1.0] * run_count, log_ratios_at_long_horizon, no_divergence, no_divergence)
    assert result == {
        "run_count": run_count,
        "rise_count": rise_count,
        "rise_share": rise_count / run_count,
        "passes": passes,
    }


def test_the_rise_share_counts_diverged_runs_as_rises():
    # 2 runs diverged at --steps only, 1 at the long horizon only and 1 at both; the values of none of them rise
    diverged_at_steps = [True, True, False, True] + [False] * 6
    diverged_at_long_horizon = [False, False, True, True] + [False] * 6
    result = gate.rise_criterion([-1.0] * 10, [-2.0] * 10, diverged_at_steps, diverged_at_long_horizon)
    assert result["rise_count"] == 4
    assert result["passes"] is False


def test_without_runs_the_rise_criterion_fails():
    result = gate.rise_criterion([], [], [], [])
    assert result["run_count"] == 0 and math.isnan(result["rise_share"])
    assert result["passes"] is False
    with pytest.raises(ValueError, match="whether it diverged at both horizons"):
        gate.rise_criterion([-1.0], [-1.0], [False], [])


@pytest.mark.parametrize(
    "family_mean_by_factor, grid_end",
    [
        ({"0.1": -1.0, "1.0": -2.0, "10.0": -1.5}, None),
        ({"0.1": -3.0, "1.0": -2.0, "10.0": -1.5}, "smallest"),
        ({"0.1": -1.0, "1.0": -2.0, "10.0": -2.5}, "largest"),
        # the factors are compared as numbers: 3e-05 is the smallest one, 100.0 the largest one
        ({"0.0001": -1.0, "10.0": -2.0, "100.0": -1.5, "3e-05": -3.0}, "smallest"),
        ({"0.0001": -1.0, "10.0": -2.0, "100.0": -2.5, "3e-05": -1.5}, "largest"),
        # of equal means the smallest factor counts, as in tune_seeds
        ({"0.1": -2.0, "1.0": -2.0, "10.0": -1.5}, "smallest"),
        ({"0.1": -1.0, "1.0": -2.0, "10.0": -2.0}, None),
    ],
)
def test_the_grid_end_holding_the_family_optimum_is_read_from_the_tuning_record(family_mean_by_factor, grid_end):
    tuning_record = {"family_mean_by_factor": {"least_squares": family_mean_by_factor, "other_family": {"0.1": 0.0}}}
    assert gate.grid_end_holding_the_family_optimum(tuning_record, "least_squares") == grid_end


@pytest.mark.parametrize(
    "factors, tuned_factor, grid_end",
    [
        (["0.1", "1.0", "10.0"], 1.0, None),
        (["0.1", "1.0", "10.0"], 0.1, "smallest"),
        (["0.1", "1.0", "10.0"], 10.0, "largest"),
        # the factors are compared as numbers: 3e-05 is the smallest one, 100.0 the largest one
        (["0.0001", "10.0", "100.0", "3e-05"], 3e-05, "smallest"),
        (["0.0001", "10.0", "100.0", "3e-05"], 100.0, "largest"),
        (["0.0001", "10.0", "100.0", "3e-05"], 0.0001, None),
    ],
)
def test_the_grid_end_holding_the_tuned_factor_is_read_from_the_tuning_record(factors, tuned_factor, grid_end):
    tuning_record = {"best_factor": tuned_factor, "selection_value_by_factor": dict.fromkeys(factors, 0.0)}
    assert gate.grid_end_holding_the_tuned_factor(tuning_record) == grid_end


def test_an_end_can_hold_the_tuned_factor_while_the_family_optimum_lies_inside_the_grid():
    # lion on noisy_regression_full_batch at task seed 40 in a review run (3 meta-training problems, 10 steps): the
    # lowest family mean is at 100.0, which is not valid, so the tuned factor is 300.0, the largest factor scored
    family_mean_by_factor = {"0.01": -0.0001, "0.03": -0.0003, "0.1": -0.0010, "0.3": -0.0029, "1.0": -0.0094}
    family_mean_by_factor.update({"3.0": -0.0271, "10.0": -0.0759, "30.0": -0.1447, "100.0": -0.1930, "300.0": -0.1929})
    tuning_record = {
        "best_factor": 300.0,
        "selection_value_by_factor": dict.fromkeys(family_mean_by_factor, 0.0),
        "family_mean_by_factor": {"noisy_regression_full_batch": family_mean_by_factor},
    }
    assert gate.grid_end_holding_the_family_optimum(tuning_record, "noisy_regression_full_batch") is None
    assert gate.grid_end_holding_the_tuned_factor(tuning_record) == "largest"


def score_with_per_problem_values(per_problem_final_validation_log_ratio, per_problem_diverged):
    """A score of one rule that holds the two per-problem lists that criterion 3 reads."""
    return RuleScore(
        valid=not any(per_problem_diverged),
        final_validation_log_ratio=float(np.mean(per_problem_final_validation_log_ratio)),
        training_area_log_ratio=0.0,
        per_problem_final_validation_log_ratio=list(per_problem_final_validation_log_ratio),
        per_problem_training_area_log_ratio=[0.0] * len(per_problem_final_validation_log_ratio),
        per_problem_diverged=list(per_problem_diverged),
    )


def test_the_rise_criterion_of_scores_reads_values_and_divergence_at_both_horizons():
    # two rules on two problems; every run but the first one rises for a different reason
    scores_at_steps = [
        score_with_per_problem_values([-1.0, -1.0], [False, False]),
        score_with_per_problem_values([LOG_RATIO_CAP, LOG_RATIO_CAP - 0.001], [True, False]),
    ]
    scores_at_long_horizon = [
        # the loss of the first run falls; the one of the second run rises by 2 percent
        score_with_per_problem_values([-1.5, -1.0 + math.log(1.02)], [False, False]),
        # the third run diverged at --steps only; the fourth one at the long horizon only and by less than 1 percent
        score_with_per_problem_values([-3.0, LOG_RATIO_CAP], [False, True]),
    ]
    result = gate.rise_criterion_of_scores(scores_at_steps, scores_at_long_horizon)
    assert (result["run_count"], result["rise_count"]) == (4, 3)
    assert result["passes"] is False


# --------------------------------------------------------------------------------------------------
# Eligibility over task seeds
# --------------------------------------------------------------------------------------------------
def criteria_with_verdicts(ranking: bool, separation: bool, rise: bool) -> Dict[str, Dict]:
    return {
        "ranking": {"passes": ranking},
        "separation": {"passes": separation},
        "rise_of_validation_loss": {"passes": rise},
    }


def test_a_family_is_eligible_when_it_passes_the_criteria_of_its_role_at_every_task_seed():
    criteria_by_task_seed_and_family = {
        40: {
            "passes_everything": criteria_with_verdicts(True, True, True),
            "fails_ranking_at_one_seed": criteria_with_verdicts(False, True, True),
            "fails_ranking_at_every_seed": criteria_with_verdicts(False, True, True),
            "fails_separation_at_one_seed": criteria_with_verdicts(True, False, True),
            "fails_rise_at_one_seed": criteria_with_verdicts(True, True, True),
        },
        41: {
            "passes_everything": criteria_with_verdicts(True, True, True),
            "fails_ranking_at_one_seed": criteria_with_verdicts(True, True, True),
            "fails_ranking_at_every_seed": criteria_with_verdicts(False, True, True),
            "fails_separation_at_one_seed": criteria_with_verdicts(True, True, True),
            "fails_rise_at_one_seed": criteria_with_verdicts(True, True, False),
        },
    }
    assert gate.eligible_families(criteria_by_task_seed_and_family, gate.TRAINING_FAMILY_CRITERIA) == [
        "passes_everything"
    ]
    assert gate.eligible_families(criteria_by_task_seed_and_family, gate.HELD_OUT_FAMILY_CRITERIA) == [
        "passes_everything",
        "fails_ranking_at_one_seed",
        "fails_ranking_at_every_seed",
    ]


# --------------------------------------------------------------------------------------------------
# The thresholds and defaults of the brief
# --------------------------------------------------------------------------------------------------
def test_the_thresholds_are_those_of_the_brief():
    # the brief fixes these values; they may not change after the first full run of the gate
    assert gate.LOWEST_RANK_CORRELATION == 0.6
    assert gate.SEPARATION_LEVEL == 0.05
    assert gate.SMALLEST_SEPARATED_PAIR_COUNT == 10
    assert gate.LARGEST_RISE_FRACTION == 0.01
    assert gate.LARGEST_RISE_SHARE == 0.30


def test_the_defaults_are_those_of_the_brief():
    assert vars(gate.build_argument_parser().parse_args(["--output", "gate.json"])) == {
        "task_seeds": [40, 41],
        "families": list(PROBLEM_FAMILIES),
        "meta_training_problems": 8,
        "held_out_problems": 40,
        "steps": 30,
        "long_horizon_steps": 150,
        "workers": 1,
        "output": "gate.json",
    }


# --------------------------------------------------------------------------------------------------
# Arguments and the scores of the tuning
# --------------------------------------------------------------------------------------------------
@pytest.fixture
def scoring_refused(monkeypatch):
    """Make scoring an error, so that a test of a refused argument fails at once instead of starting a long run."""

    def refuse_scoring(*arguments, **keyword_arguments):
        raise AssertionError("a rule was scored")

    monkeypatch.setattr(gate, "RuleEvaluator", refuse_scoring)


class RuleScoringReached(Exception):
    """Raised in place of scoring: a test of an accepted argument stops the run where the first rule would be
    scored."""


@pytest.fixture
def scoring_reached(monkeypatch):
    """Make scoring raise RuleScoringReached."""

    def reach_scoring(*arguments, **keyword_arguments):
        raise RuleScoringReached()

    monkeypatch.setattr(gate, "RuleEvaluator", reach_scoring)


def test_horizons_that_use_a_streaming_sample_twice_are_refused_before_any_rule_is_scored(
    tmp_path, capsys, scoring_refused
):
    output_path = tmp_path / "gate.json"
    arguments = ["--task-seeds", "40", "--families", "least_squares", "teacher_student_streaming"]
    arguments += ["--meta-training-problems", "1", "--held-out-problems", "1", "--steps", "5"]
    arguments += ["--long-horizon-steps", str(STREAMING_POOL_STEPS + 1), "--output", str(output_path)]
    with pytest.raises(SystemExit) as raised:
        gate.main(arguments)
    assert raised.value.code == 2
    assert f"--long-horizon-steps {STREAMING_POOL_STEPS + 1} would use training samples" in capsys.readouterr().err
    assert not output_path.exists()


def test_a_horizon_of_exactly_the_pool_length_is_accepted(tmp_path, scoring_reached):
    arguments = ["--task-seeds", "40", "--families", "least_squares", "teacher_student_streaming"]
    arguments += ["--meta-training-problems", "1", "--held-out-problems", "1", "--steps", "5"]
    arguments += ["--long-horizon-steps", str(STREAMING_POOL_STEPS), "--output", str(tmp_path / "gate.json")]
    with pytest.raises(RuleScoringReached):
        gate.main(arguments)


@pytest.mark.parametrize("held_out_problems, warned", [(5, True), (6, False)])
def test_fewer_than_six_held_out_problems_give_a_warning_that_criterion_2_fails(
    held_out_problems, warned, tmp_path, caplog, scoring_reached
):
    # with n problems the smallest two-sided p-value is 2^(1 - n): 0.0625 for 5 and 0.03125 for 6 problems
    arguments = ["--task-seeds", "40", "--families", "least_squares", "--meta-training-problems", "1"]
    arguments += ["--held-out-problems", str(held_out_problems), "--steps", "5", "--long-horizon-steps", "8"]
    with caplog.at_level(logging.WARNING), pytest.raises(RuleScoringReached):
        gate.main(arguments + ["--output", str(tmp_path / "gate.json")])
    assert ("so criterion 2 fails for every family" in caplog.text) is warned


@pytest.mark.parametrize(
    "arguments, message",
    [
        (["--long-horizon-steps", "30"], "--long-horizon-steps (30) must be more than --steps (30)"),
        (["--families", "least_squares", "least_squares"], "--families names ['least_squares'] more than once"),
        (["--task-seeds", "40", "41", "40"], "--task-seeds names [40] more than once"),
        (["--task-seeds", str(evolve_update_rules.LARGEST_TASK_SEED + 1)], "--task-seeds must lie between 0 and"),
        (["--task-seeds", "-1"], "--task-seeds must lie between 0 and"),
        (["--held-out-problems", "1001"], "--held-out-problems must be at most 1000"),
        (["--steps", "0"], "--steps must be at least 1, not 0"),
        (["--meta-training-problems", "0"], "--meta-training-problems must be at least 1, not 0"),
        (["--workers", "0"], "--workers must be at least 1, not 0"),
    ],
)
def test_bad_arguments_are_refused(arguments, message, tmp_path, capsys, scoring_refused):
    with pytest.raises(SystemExit) as raised:
        gate.main(arguments + ["--output", str(tmp_path / "gate.json")])
    assert raised.value.code == 2
    assert message in capsys.readouterr().err


def test_an_existing_output_file_is_refused(tmp_path, capsys, scoring_refused):
    output_path = tmp_path / "gate.json"
    output_path.write_text("{}")
    with pytest.raises(SystemExit):
        gate.main(["--output", str(output_path)])
    assert "exists; choose another path or remove the file" in capsys.readouterr().err
    assert output_path.read_text() == "{}"


def test_the_scores_of_the_tuning_are_read_back_without_running_a_rule_again():
    problems = evolve_update_rules.draw_problem_sets(["least_squares"], [], 1, 0, 1, 0, 7)["meta_training"].problems
    genome_config = evolve_update_rules.load_neat_config().genome_config
    with RuleEvaluator(problems, 2) as evaluator:
        seed_tuning = evolve_update_rules.tune_seeds(genome_config, evaluator, "final_validation")
        rules_run_by_the_tuning = evaluator.rules_run
        scored_factors = gate.factors_scored_by_the_tuning(genome_config, seed_tuning, evaluator)
        assert evaluator.rules_run == rules_run_by_the_tuning
        assert [(scored.seed_rule, scored.learning_rate_factor) for scored in scored_factors] == [
            (seed_rule, factor)
            for seed_rule, record in seed_tuning.tuning_record_by_seed_rule.items()
            for factor in sorted(float(factor) for factor in record["selection_value_by_factor"])
        ]
        for scored in scored_factors:
            record = seed_tuning.tuning_record_by_seed_rule[scored.seed_rule]
            assert scored.meta_training_score.final_validation_log_ratio == pytest.approx(
                record["family_mean_by_factor"]["least_squares"][str(scored.learning_rate_factor)]
            )
        # a factor that the tuning did not score is an error, not a silent extra run
        seed_tuning.tuning_record_by_seed_rule["sgd"]["selection_value_by_factor"]["0.5"] = 0.0
        with pytest.raises(RuntimeError, match="were not scored by the tuning"):
            gate.factors_scored_by_the_tuning(genome_config, seed_tuning, evaluator)


# --------------------------------------------------------------------------------------------------
# check_problem_families with check_family replaced: problems, eligibility and the output file
# --------------------------------------------------------------------------------------------------
REPLACED_RUN_TASK_SEEDS = (40, 41)
# Different counts in the two sets, so that counts passed the wrong way round give other problems.
REPLACED_RUN_META_TRAINING_PROBLEMS = 2
REPLACED_RUN_HELD_OUT_PROBLEMS = 3
# (ranking, separation, rise) by task seed and family: least_squares passes everything, teacher_student_streaming
# fails ranking at task seed 41 only, noisy_regression_full_batch fails separation at task seed 40 only and
# mixture_classification_streaming fails rise at task seed 41 only.
REPLACED_RUN_VERDICTS = {
    40: {
        "least_squares": (True, True, True),
        "teacher_student_streaming": (True, True, True),
        "noisy_regression_full_batch": (True, False, True),
        "mixture_classification_streaming": (True, True, True),
    },
    41: {
        "least_squares": (True, True, True),
        "teacher_student_streaming": (False, True, True),
        "noisy_regression_full_batch": (True, True, True),
        "mixture_classification_streaming": (True, True, False),
    },
}
REPLACED_RUN_FAMILIES = list(REPLACED_RUN_VERDICTS[40])


def replaced_family_result(ranking_passes: bool, separation_passes: bool, rise_passes: bool) -> Dict:
    """The part of a family result that check_problem_families reads, with the given verdicts. A family that fails
    ranking has no rank correlation and one that fails rise has no runs, so that the output holds missing numbers."""
    ranking = {
        "reference_rule_count": 3,
        "spearman_rank_correlation": 1.0 if ranking_passes else float("nan"),
        "rule_ranked_first_on_meta_training": None,
        "rule_lowest_on_held_out": None,
        "regret": 0.0,
        "passes": ranking_passes,
    }
    separation = gate.separation_criterion([0.01 if separation_passes else 0.5] * 45)
    if rise_passes:
        rise = gate.rise_criterion([-1.0] * 10, [-2.0] * 10, [False] * 10, [False] * 10)
    else:
        rise = gate.rise_criterion([], [], [], [])
    return {
        "criteria": {"ranking": ranking, "separation": separation, "rise_of_validation_loss": rise},
        "seconds": {"total": 0.0},
    }


@dataclasses.dataclass
class ReplacedGateRun:
    returned: Dict
    written_text: str
    printed: str
    # for every call of check_family, in order: its family and the (task seed, family) of the direct draw that gives
    # the problems it received (None when no direct draw gives them)
    calls: List[Tuple[str, Optional[Tuple[int, str]]]]
    # by task seed, the records of the meta-training and held-out problems of a direct draw
    direct_problem_set_records: Dict[int, Dict]


def run_with_check_family_replaced(patch: pytest.MonkeyPatch, output_path) -> ReplacedGateRun:
    """Run main on two task seeds and the families of REPLACED_RUN_VERDICTS with check_family replaced by a function
    that scores no rule and returns the verdicts of the (task seed, family) whose direct draw gives its problems."""
    task_seed_and_family_by_problem_digests = {}
    direct_problem_set_records = {}
    for task_seed in REPLACED_RUN_TASK_SEEDS:
        problem_sets = evolve_update_rules.draw_problem_sets(
            REPLACED_RUN_FAMILIES,
            [],
            REPLACED_RUN_META_TRAINING_PROBLEMS,
            0,
            REPLACED_RUN_HELD_OUT_PROBLEMS,
            0,
            task_seed,
        )
        direct_problem_set_records[task_seed] = {
            set_name: problem_sets[set_name].record() for set_name in ("meta_training", "held_out")
        }
        for family in REPLACED_RUN_FAMILIES:
            problem_digests = (
                tuple(problem_digests_of(problem_sets["meta_training"].problems_of_family(family))),
                tuple(problem_digests_of(problem_sets["held_out"].problems_of_family(family))),
            )
            task_seed_and_family_by_problem_digests[problem_digests] = (task_seed, family)
    calls = []

    def replaced_check_family(family, meta_training_problems, held_out_problems, args, genome_config):
        problem_digests = (
            tuple(problem_digests_of(meta_training_problems)),
            tuple(problem_digests_of(held_out_problems)),
        )
        drawn_task_seed_and_family = task_seed_and_family_by_problem_digests.get(problem_digests)
        calls.append((family, drawn_task_seed_and_family))
        if drawn_task_seed_and_family is None:
            return replaced_family_result(True, True, True)
        return replaced_family_result(*REPLACED_RUN_VERDICTS[drawn_task_seed_and_family[0]][family])

    patch.setattr(gate, "check_family", replaced_check_family)
    arguments = ["--task-seeds", *map(str, REPLACED_RUN_TASK_SEEDS), "--families", *REPLACED_RUN_FAMILIES]
    arguments += ["--meta-training-problems", str(REPLACED_RUN_META_TRAINING_PROBLEMS)]
    arguments += ["--held-out-problems", str(REPLACED_RUN_HELD_OUT_PROBLEMS)]
    arguments += ["--steps", "5", "--long-horizon-steps", "8", "--output", str(output_path)]
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        returned = gate.main(arguments)
    return ReplacedGateRun(returned, output_path.read_text(), printed.getvalue(), calls, direct_problem_set_records)


@pytest.fixture(scope="module")
def replaced_gate_run(tmp_path_factory) -> ReplacedGateRun:
    with pytest.MonkeyPatch.context() as patch:
        return run_with_check_family_replaced(patch, tmp_path_factory.mktemp("replaced_gate") / "gate.json")


def test_every_task_seed_draws_its_own_problems_with_the_count_of_each_set(replaced_gate_run):
    assert replaced_gate_run.calls == [
        (family, (task_seed, family)) for task_seed in REPLACED_RUN_TASK_SEEDS for family in REPLACED_RUN_FAMILIES
    ]
    written = json.loads(replaced_gate_run.written_text)
    assert written["problem_sets"] == evolve_update_rules.json_ready(replaced_gate_run.direct_problem_set_records)


def test_eligibility_is_decided_over_every_task_seed_of_the_run(replaced_gate_run):
    written = json.loads(replaced_gate_run.written_text)
    assert written["eligible_training_families"] == ["least_squares"]
    assert written["eligible_held_out_families"] == ["least_squares", "teacher_student_streaming"]
    lines = replaced_gate_run.printed.splitlines()
    assert lines[-2:] == [
        "eligible training families: least_squares",
        "eligible held-out families: least_squares, teacher_student_streaming",
    ]


def test_the_output_records_the_thresholds_of_the_brief(replaced_gate_run):
    assert json.loads(replaced_gate_run.written_text)["thresholds"] == {
        "lowest_rank_correlation": 0.6,
        "separation_level": 0.05,
        "smallest_separated_pair_count": 10,
        "largest_rise_fraction": 0.01,
        "largest_rise_share": 0.3,
    }


def test_missing_numbers_are_written_as_null_and_printed_as_none(replaced_gate_run):
    # at task seed 41 teacher_student_streaming has no rank correlation and mixture_classification_streaming no runs
    returned_results = replaced_gate_run.returned["results"][41]
    assert math.isnan(returned_results["teacher_student_streaming"]["criteria"]["ranking"]["spearman_rank_correlation"])
    assert "NaN" not in replaced_gate_run.written_text
    written_results = json.loads(replaced_gate_run.written_text)["results"]["41"]
    assert written_results["teacher_student_streaming"]["criteria"]["ranking"]["spearman_rank_correlation"] is None
    assert (
        written_results["mixture_classification_streaming"]["criteria"]["rise_of_validation_loss"]["rise_share"] is None
    )
    lines = replaced_gate_run.printed.splitlines()
    (ranking_line,) = [line for line in lines if line.split()[2:5] == ["41", "teacher_student_streaming", "ranking"]]
    assert "Spearman none over 3 reference rules" in ranking_line
    (rise_line,) = [line for line in lines if line.split()[2:5] == ["41", "mixture_classification_streaming", "rise"]]
    assert "0 of 0 runs rise, a share of none" in rise_line


def test_the_printed_numbers_have_three_decimals_and_missing_ones_read_none():
    assert gate._three_decimals_or_none(0.59998) == "0.600"
    assert gate._three_decimals_or_none(-0.0921) == "-0.092"
    assert gate._three_decimals_or_none(None) == "none"
    assert gate._three_decimals_or_none(float("nan")) == "none"


def test_a_change_of_the_code_during_the_run_is_recorded(tmp_path, monkeypatch):
    real_code_state = evolve_update_rules.code_state
    code_states = []

    def code_state_with_the_script_changed_at_the_end(config_file, source_files):
        state = real_code_state(config_file, source_files)
        if code_states:
            state = {**state, "source_file_sha256": {**state["source_file_sha256"], gate.SCRIPT_PATH: "changed"}}
        code_states.append(state)
        return state

    monkeypatch.setattr(evolve_update_rules, "code_state", code_state_with_the_script_changed_at_the_end)
    written = json.loads(run_with_check_family_replaced(monkeypatch, tmp_path / "gate.json").written_text)
    assert len(code_states) == 2
    assert written["code"]["source_file_sha256"][gate.SCRIPT_PATH] != "changed"
    assert written["code_at_end"]["source_file_sha256"][gate.SCRIPT_PATH] == "changed"
    assert written["code_changed_during_run"] is True
    assert written["code_differences"] == [f"source_file_sha256: {gate.SCRIPT_PATH}"]


# --------------------------------------------------------------------------------------------------
# One run on a tiny configuration
# --------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class TinyGateRun:
    returned: Dict
    written: Dict
    printed: str
    # (steps, digests of the problems) of every evaluator the run made, in order
    evaluators: List[Tuple[int, List[str]]]


@pytest.fixture(scope="module")
def tiny_gate_run(tmp_path_factory) -> TinyGateRun:
    output_path = tmp_path_factory.mktemp("tiny_gate") / "gate.json"
    evaluators: List[Tuple[int, List[str]]] = []

    class RecordingRuleEvaluator(RuleEvaluator):
        def __init__(self, problems, steps, worker_count=1):
            super().__init__(problems, steps, worker_count)
            evaluators.append((steps, [evolve_update_rules.problem_digest(problem) for problem in problems]))

    printed = io.StringIO()
    with pytest.MonkeyPatch.context() as patch, contextlib.redirect_stdout(printed):
        patch.setattr(gate, "RuleEvaluator", RecordingRuleEvaluator)
        returned = gate.main(TINY_GATE_ARGUMENTS + ["--output", str(output_path)])
    return TinyGateRun(returned, json.loads(output_path.read_text()), printed.getvalue(), evaluators)


@pytest.fixture(scope="module")
def tiny_problem_sets():
    """The problem sets that a run with the tiny gate's task seed and every family as training family draws."""
    return evolve_update_rules.draw_problem_sets(
        list(PROBLEM_FAMILIES), [], TINY_PROBLEMS, 0, TINY_PROBLEMS, 0, TINY_TASK_SEED
    )


def family_results(tiny_gate_run) -> Dict[str, Dict]:
    return tiny_gate_run.written["results"][str(TINY_TASK_SEED)]


def test_the_tiny_run_writes_a_json_file_with_every_key(tiny_gate_run):
    written = tiny_gate_run.written
    assert tuple(written) == gate.OUTPUT_KEYS
    # the file holds what main returned; test_missing_numbers_are_written_as_null_and_printed_as_none checks that a
    # missing number is written as null
    assert written == json.loads(json.dumps(evolve_update_rules.json_ready(tiny_gate_run.returned)))
    assert written["arguments"] == {
        "task_seeds": [TINY_TASK_SEED],
        "families": list(PROBLEM_FAMILIES),
        "meta_training_problems": TINY_PROBLEMS,
        "held_out_problems": TINY_PROBLEMS,
        "steps": TINY_STEPS,
        "long_horizon_steps": TINY_LONG_HORIZON_STEPS,
        "workers": 1,
        "output": written["arguments"]["output"],
    }
    assert set(written["code"]) == {
        "git_commit",
        "git_changed_tracked_files",
        "git_untracked_files",
        "source_file_sha256",
        "config_file_sha256",
        "config_text",
    }
    for source_file in ("scripts/check_problem_families.py", "evolve_update_rules.py", "update_rule_evaluation.py"):
        assert written["code"]["source_file_sha256"][source_file] is not None
    assert set(written["code_at_end"]) == set(written["code"])
    assert written["code_changed_during_run"] is False and written["code_differences"] == []
    assert set(written["thresholds"]) == {
        "lowest_rank_correlation",
        "separation_level",
        "smallest_separated_pair_count",
        "largest_rise_fraction",
        "largest_rise_share",
    }
    assert list(written["problem_sets"]) == [str(TINY_TASK_SEED)]
    assert list(written["results"]) == [str(TINY_TASK_SEED)]
    assert list(family_results(tiny_gate_run)) == list(PROBLEM_FAMILIES)
    for family_result in family_results(tiny_gate_run).values():
        assert tuple(family_result) == gate.FAMILY_RESULT_KEYS
        for key in (
            "tuned_factors",
            "grid_end_holding_the_family_optimum",
            "grid_end_holding_the_tuned_factor",
            "seed_rule_tuning",
            "tuned_seed_rules",
        ):
            assert list(family_result[key]) == list(SEED_RULES)
        assert family_result["reference_set"]
        for entry in family_result["reference_set"]:
            assert tuple(entry) == gate.REFERENCE_RULE_KEYS
            assert tuple(entry["held_out_family_mean"]) == gate.HORIZON_NAMES
            assert tuple(entry["held_out_diverged_problem_count"]) == gate.HORIZON_NAMES
        for record in family_result["tuned_seed_rules"].values():
            assert tuple(record) == gate.TUNED_SEED_RULE_KEYS
            for key in ("per_problem_final_validation_log_ratio", "per_problem_diverged"):
                assert {horizon: len(values) for horizon, values in record[key].items()} == {
                    "steps": TINY_PROBLEMS,
                    "long_horizon_steps": TINY_PROBLEMS,
                }
        for counts in family_result["divergence_counts"].values():
            assert list(counts["tuned_seed_rules"]) == list(SEED_RULES)
        assert tuple(family_result["divergence_counts"]) == gate.HORIZON_NAMES
        assert len(family_result["pairwise_two_sided_p_values"]) == 45
        criteria = family_result["criteria"]
        assert set(criteria["ranking"]) == {
            "reference_rule_count",
            "spearman_rank_correlation",
            "passes",
            "regret",
            "rule_ranked_first_on_meta_training",
            "rule_lowest_on_held_out",
        }
        assert set(criteria["separation"]) == {"pair_count", "separated_pair_count", "passes"}
        assert set(criteria["rise_of_validation_loss"]) == {"run_count", "rise_count", "rise_share", "passes"}
        assert set(family_result["seconds"]) == {
            "tuning",
            "held_out_scoring_at_steps",
            "held_out_scoring_at_long_horizon_steps",
            "total",
        }
    assert isinstance(written["eligible_training_families"], list)
    assert isinstance(written["eligible_held_out_families"], list)


def test_the_tiny_run_tunes_and_scores_on_the_problems_that_a_run_would_draw(tiny_gate_run, tiny_problem_sets):
    expected_evaluators = []
    for family in PROBLEM_FAMILIES:
        meta_training_digests = problem_digests_of(tiny_problem_sets["meta_training"].problems_of_family(family))
        held_out_digests = problem_digests_of(tiny_problem_sets["held_out"].problems_of_family(family))
        assert len(meta_training_digests) == len(held_out_digests) == TINY_PROBLEMS
        expected_evaluators += [
            (TINY_STEPS, meta_training_digests),
            (TINY_STEPS, held_out_digests),
            (TINY_LONG_HORIZON_STEPS, held_out_digests),
        ]
    assert tiny_gate_run.evaluators == expected_evaluators
    assert tiny_gate_run.written["problem_sets"][str(TINY_TASK_SEED)] == evolve_update_rules.json_ready(
        {set_name: tiny_problem_sets[set_name].record() for set_name in ("meta_training", "held_out")}
    )


@pytest.mark.parametrize("family", ["least_squares", "teacher_student_streaming"])
def test_the_reference_set_is_every_factor_of_the_tuning_that_is_valid_on_meta_training(
    tiny_gate_run, tiny_problem_sets, family
):
    problems = tiny_problem_sets["meta_training"].problems_of_family(family)
    genome_config = evolve_update_rules.load_neat_config().genome_config
    with RuleEvaluator(problems, TINY_STEPS) as evaluator:
        seed_tuning = evolve_update_rules.tune_seeds(genome_config, evaluator, "final_validation")
    family_result = family_results(tiny_gate_run)[family]
    assert family_result["tuned_factors"] == {
        seed_rule: record["best_factor"] for seed_rule, record in seed_tuning.tuning_record_by_seed_rule.items()
    }
    seed_genomes = build_seed_genomes(genome_config)
    expected_reference_set, expected_rules_not_valid = [], []
    for seed_rule, record in seed_tuning.tuning_record_by_seed_rule.items():
        score_by_factor = {}
        for factor in sorted(float(factor) for factor in record["selection_value_by_factor"]):
            genome = scale_learning_rate(seed_genomes[seed_rule], factor)
            score = score_by_factor[factor] = score_rule(genome, TENSOR_FUNCTION_SETS, problems, TINY_STEPS)
            rule = {"seed_rule": seed_rule, "learning_rate_factor": factor}
            if score.valid:
                expected_reference_set.append({**rule, "meta_training_family_mean": score.final_validation_log_ratio})
            else:
                expected_rules_not_valid.append(rule)
        # the test by which tune_seeds extends the grid, on the scores of every factor
        grid_ends = evolve_update_rules._grid_ends_holding_a_family_optimum(
            score_by_factor, [family], "final_validation_log_ratio"
        )
        assert family_result["grid_end_holding_the_family_optimum"][seed_rule] == (
            "smallest" if "smallest" in grid_ends else "largest" if "largest" in grid_ends else None
        )
        # the end of the scored factors that the tuned factor is, if any
        expected_tuned_factor_end = {min(score_by_factor): "smallest", max(score_by_factor): "largest"}.get(
            record["best_factor"]
        )
        assert family_result["grid_end_holding_the_tuned_factor"][seed_rule] == expected_tuned_factor_end
        assert (expected_tuned_factor_end is not None) == record["best_factor_is_at_grid_edge"]
    assert expected_reference_set and expected_rules_not_valid
    assert [
        {key: entry[key] for key in ("seed_rule", "learning_rate_factor", "meta_training_family_mean")}
        for entry in family_result["reference_set"]
    ] == expected_reference_set
    assert family_result["rules_not_valid_on_meta_training_problems"] == expected_rules_not_valid


def test_the_tuned_seed_rules_carry_their_scores_on_the_held_out_problems(tiny_gate_run, tiny_problem_sets):
    seed_genomes = build_seed_genomes(evolve_update_rules.load_neat_config().genome_config)
    for family, family_result in family_results(tiny_gate_run).items():
        problems = tiny_problem_sets["held_out"].problems_of_family(family)
        for seed_rule, record in family_result["tuned_seed_rules"].items():
            assert record["learning_rate_factor"] == family_result["tuned_factors"][seed_rule]
            genome = scale_learning_rate(seed_genomes[seed_rule], record["learning_rate_factor"])
            for horizon_name, steps in STEPS_BY_HORIZON.items():
                score = score_rule(genome, TENSOR_FUNCTION_SETS, problems, steps)
                assert record["per_problem_final_validation_log_ratio"][horizon_name] == (
                    score.per_problem_final_validation_log_ratio
                )
                assert record["per_problem_diverged"][horizon_name] == score.per_problem_diverged
                assert family_result["divergence_counts"][horizon_name]["tuned_seed_rules"][seed_rule] == (
                    score.diverged_problem_count
                )


def test_the_criteria_of_the_tiny_run_follow_from_its_recorded_values(tiny_gate_run):
    horizons_tell_the_separation_apart = False
    for family, family_result in family_results(tiny_gate_run).items():
        reference_set = family_result["reference_set"]
        tuned_seed_rules = family_result["tuned_seed_rules"]
        criteria = family_result["criteria"]
        ranking = gate.ranking_criterion(
            [entry["meta_training_family_mean"] for entry in reference_set],
            [entry["held_out_family_mean"]["steps"] for entry in reference_set],
        )
        for key in ("reference_rule_count", "spearman_rank_correlation", "passes", "regret"):
            assert criteria["ranking"][key] == ranking[key], (family, key)
        for key, index_key in (
            ("rule_ranked_first_on_meta_training", "index_ranked_first_on_meta_training"),
            ("rule_lowest_on_held_out", "index_lowest_on_held_out"),
        ):
            chosen_entry = reference_set[ranking[index_key]]
            assert criteria["ranking"][key] == {
                "seed_rule": chosen_entry["seed_rule"],
                "learning_rate_factor": chosen_entry["learning_rate_factor"],
            }

        def per_problem(horizon_name, key="per_problem_final_validation_log_ratio"):
            return {seed_rule: record[key][horizon_name] for seed_rule, record in tuned_seed_rules.items()}

        pairwise_p_values = gate.pairwise_two_sided_p_values(per_problem("steps"))
        assert family_result["pairwise_two_sided_p_values"] == pairwise_p_values
        if pairwise_p_values != gate.pairwise_two_sided_p_values(per_problem("long_horizon_steps")):
            horizons_tell_the_separation_apart = True
        assert criteria["separation"] == gate.separation_criterion(
            [entry["two_sided_p_value"] for entry in pairwise_p_values]
        )

        def values_of_every_run(horizon_name, key="per_problem_final_validation_log_ratio"):
            return [value for values in per_problem(horizon_name, key).values() for value in values]

        rise = gate.rise_criterion(
            values_of_every_run("steps"),
            values_of_every_run("long_horizon_steps"),
            values_of_every_run("steps", "per_problem_diverged"),
            values_of_every_run("long_horizon_steps", "per_problem_diverged"),
        )
        assert criteria["rise_of_validation_loss"] == rise
        assert family_result["passes_as_training_family"] == all(
            criteria[name]["passes"] for name in ("ranking", "separation", "rise_of_validation_loss")
        )
        assert family_result["passes_as_held_out_family"] == all(
            criteria[name]["passes"] for name in ("separation", "rise_of_validation_loss")
        )
        # the reference entry of a tuned seed rule holds the mean of its per-problem values
        for seed_rule, record in tuned_seed_rules.items():
            matching_entries = [
                entry
                for entry in reference_set
                if (entry["seed_rule"], entry["learning_rate_factor"]) == (seed_rule, record["learning_rate_factor"])
            ]
            assert len(matching_entries) == int(record["in_reference_set"])
            assert record["in_reference_set"] == record["valid_on_meta_training_problems"]
            for entry in matching_entries:
                for horizon_name in gate.HORIZON_NAMES:
                    assert entry["held_out_family_mean"][horizon_name] == pytest.approx(
                        np.mean(record["per_problem_final_validation_log_ratio"][horizon_name])
                    )
                    assert entry["held_out_diverged_problem_count"][horizon_name] == sum(
                        record["per_problem_diverged"][horizon_name]
                    )
        for horizon_name in gate.HORIZON_NAMES:
            assert family_result["divergence_counts"][horizon_name]["reference_set"] == sum(
                entry["held_out_diverged_problem_count"][horizon_name] for entry in reference_set
            )
    # with 3 problems the p-values are coarse; the check above can tell the two horizons apart all the same
    assert horizons_tell_the_separation_apart
    results = family_results(tiny_gate_run)
    assert tiny_gate_run.written["eligible_training_families"] == [
        family for family, family_result in results.items() if family_result["passes_as_training_family"]
    ]
    assert tiny_gate_run.written["eligible_held_out_families"] == [
        family for family, family_result in results.items() if family_result["passes_as_held_out_family"]
    ]


def test_the_tiny_run_prints_one_line_per_task_seed_family_and_criterion_and_the_two_lists(tiny_gate_run):
    lines = tiny_gate_run.printed.splitlines()
    assert lines[:-2] == gate.verdict_lines(tiny_gate_run.returned["results"])
    assert len(lines) == 3 * len(PROBLEM_FAMILIES) + 2
    for family_index, family in enumerate(PROBLEM_FAMILIES):
        family_result = family_results(tiny_gate_run)[family]
        for criterion_index, (criterion_name, label) in enumerate(
            (("ranking", "ranking"), ("separation", "separation"), ("rise_of_validation_loss", "rise"))
        ):
            words = lines[3 * family_index + criterion_index].split()
            verdict = "PASS" if family_result["criteria"][criterion_name]["passes"] else "FAIL"
            assert words[:6] == ["task", "seed", str(TINY_TASK_SEED), family, label, verdict]
    written = tiny_gate_run.written
    assert lines[-2] == "eligible training families: " + (", ".join(written["eligible_training_families"]) or "none")
    assert lines[-1] == "eligible held-out families: " + (", ".join(written["eligible_held_out_families"]) or "none")


# --------------------------------------------------------------------------------------------------
# check_family on the tiny least-squares problems with parts replaced
# --------------------------------------------------------------------------------------------------
def check_family_on_the_tiny_least_squares_problems(tiny_problem_sets) -> Dict:
    """check_family on the least-squares problems of the tiny configuration at 5 and 8 steps."""
    args = gate.build_argument_parser().parse_args(TINY_GATE_ARGUMENTS + ["--output", "unused.json"])
    return gate.check_family(
        "least_squares",
        tiny_problem_sets["meta_training"].problems_of_family("least_squares"),
        tiny_problem_sets["held_out"].problems_of_family("least_squares"),
        args,
        evolve_update_rules.load_neat_config().genome_config,
    )


@pytest.mark.parametrize(
    "ranking_passes, rise_passes, passes_as_training_family, passes_as_held_out_family",
    [(False, True, False, True), (True, False, False, False), (True, True, True, True)],
)
def test_check_family_counts_the_p_values_it_stores_and_judges_each_role_by_its_criteria(
    tiny_problem_sets,
    monkeypatch,
    ranking_passes,
    rise_passes,
    passes_as_training_family,
    passes_as_held_out_family,
):
    # with 3 problems no two-sided p-value is below 0.25, so the p-values are constructed: 10 of the 45 pairs below
    # the level; the verdicts of ranking and rise are set, those of separation and of the two roles are computed
    def constructed_p_values(per_problem_values_by_rule):
        return [
            {"rules": [first_rule, second_rule], "two_sided_p_value": 0.01 if pair_index < 10 else 0.5}
            for pair_index, (first_rule, second_rule) in enumerate(
                itertools.combinations(per_problem_values_by_rule, 2)
            )
        ]

    real_ranking_criterion, real_rise_criterion_of_scores = gate.ranking_criterion, gate.rise_criterion_of_scores
    monkeypatch.setattr(gate, "pairwise_two_sided_p_values", constructed_p_values)
    monkeypatch.setattr(
        gate, "ranking_criterion", lambda *means: {**real_ranking_criterion(*means), "passes": ranking_passes}
    )
    monkeypatch.setattr(
        gate,
        "rise_criterion_of_scores",
        lambda *scores: {**real_rise_criterion_of_scores(*scores), "passes": rise_passes},
    )
    record = check_family_on_the_tiny_least_squares_problems(tiny_problem_sets)
    assert record["pairwise_two_sided_p_values"] == constructed_p_values(SEED_RULES)
    assert record["criteria"]["separation"] == {"pair_count": 45, "separated_pair_count": 10, "passes": True}
    assert record["passes_as_training_family"] is passes_as_training_family
    assert record["passes_as_held_out_family"] is passes_as_held_out_family


def test_a_tuned_seed_rule_that_is_not_valid_on_meta_training_is_left_out_of_the_reference_set(
    tiny_problem_sets, monkeypatch
):
    real_factors_scored_by_the_tuning = gate.factors_scored_by_the_tuning

    def factors_with_the_tuned_sgd_not_valid(genome_config, seed_tuning, evaluator):
        tuned_sgd_factor = seed_tuning.tuning_record_by_seed_rule["sgd"]["best_factor"]
        return [
            (
                scored._replace(meta_training_score=dataclasses.replace(scored.meta_training_score, valid=False))
                if (scored.seed_rule, scored.learning_rate_factor) == ("sgd", tuned_sgd_factor)
                else scored
            )
            for scored in real_factors_scored_by_the_tuning(genome_config, seed_tuning, evaluator)
        ]

    monkeypatch.setattr(gate, "factors_scored_by_the_tuning", factors_with_the_tuned_sgd_not_valid)
    record = check_family_on_the_tiny_least_squares_problems(tiny_problem_sets)
    tuned_sgd = {"seed_rule": "sgd", "learning_rate_factor": record["tuned_factors"]["sgd"]}
    assert record["tuned_seed_rules"]["sgd"]["valid_on_meta_training_problems"] is False
    assert record["tuned_seed_rules"]["sgd"]["in_reference_set"] is False
    assert tuned_sgd in record["rules_not_valid_on_meta_training_problems"]
    reference_rules = [
        {key: entry[key] for key in ("seed_rule", "learning_rate_factor")} for entry in record["reference_set"]
    ]
    assert tuned_sgd not in reference_rules
    for seed_rule, tuned_seed_rule_record in record["tuned_seed_rules"].items():
        tuned_rule = {"seed_rule": seed_rule, "learning_rate_factor": tuned_seed_rule_record["learning_rate_factor"]}
        assert tuned_seed_rule_record["in_reference_set"] is (tuned_rule in reference_rules)


def test_check_family_records_the_grid_end_of_the_tuned_factor_apart_from_that_of_the_family_optimum(
    tiny_problem_sets, monkeypatch
):
    # The factors inside the base grid of lion are made not valid on the meta-training problems, with a family mean
    # below those of both ends: the lowest family mean then lies inside the grid, so tune_seeds does not extend it,
    # while an end holds the tuned factor, which is the best valid factor.
    seed_rule = "lion"
    base_grid = evolve_update_rules.LEARNING_RATE_FACTORS
    family_mean_inside_the_grid = -10.0
    meta_training_problems = tiny_problem_sets["meta_training"].problems_of_family("least_squares")

    def is_inside_the_base_grid_of_the_seed_rule(genome) -> bool:
        if getattr(genome, "seed_name", None) != seed_rule:
            return False
        learning_rate_factor = genome.hyperparameters["learning_rate"] / SEED_RULES[seed_rule][1]
        return base_grid[0] * 1.001 < learning_rate_factor < base_grid[-1] / 1.001

    class EvaluatorWithTheFactorsInsideTheGridNotValid(RuleEvaluator):
        def score_many(self, genomes):
            scores = super().score_many(genomes)
            if self.problems[0] is not meta_training_problems[0]:
                return scores
            return [
                (
                    dataclasses.replace(
                        score,
                        valid=False,
                        family_means={
                            "least_squares": {
                                **score.family_means["least_squares"],
                                gate.SCORE_FIELD: family_mean_inside_the_grid,
                            }
                        },
                    )
                    if is_inside_the_base_grid_of_the_seed_rule(genome)
                    else score
                )
                for genome, score in zip(genomes, scores)
            ]

    monkeypatch.setattr(gate, "RuleEvaluator", EvaluatorWithTheFactorsInsideTheGridNotValid)
    record = check_family_on_the_tiny_least_squares_problems(tiny_problem_sets)
    tuning_record = record["seed_rule_tuning"][seed_rule]
    assert sorted(float(factor) for factor in tuning_record["selection_value_by_factor"]) == list(base_grid)
    not_valid_factors = sorted(
        entry["learning_rate_factor"]
        for entry in record["rules_not_valid_on_meta_training_problems"]
        if entry["seed_rule"] == seed_rule
    )
    assert not_valid_factors == list(base_grid[1:-1])
    assert record["grid_end_holding_the_family_optimum"][seed_rule] is None
    tuned_factor = record["tuned_factors"][seed_rule]
    assert tuned_factor in (base_grid[0], base_grid[-1])
    assert tuning_record["best_factor_is_at_grid_edge"] is True
    expected_grid_end = {base_grid[0]: "smallest", base_grid[-1]: "largest"}[tuned_factor]
    assert record["grid_end_holding_the_tuned_factor"][seed_rule] == expected_grid_end


def test_the_divergence_records_are_taken_at_their_own_horizon(tiny_problem_sets, monkeypatch):
    # the last rule scored on the held-out problems is the last tuned seed rule; its run on the first problem is made
    # to diverge at the long horizon only
    class EvaluatorWithOneRunDivergedAtTheLongHorizonOnly(RuleEvaluator):
        def score_many(self, genomes):
            scores = super().score_many(genomes)
            if self.steps != TINY_LONG_HORIZON_STEPS:
                return scores
            last_score = scores[-1]
            diverged_last_score = dataclasses.replace(
                last_score,
                per_problem_final_validation_log_ratio=[LOG_RATIO_CAP]
                + last_score.per_problem_final_validation_log_ratio[1:],
                per_problem_diverged=[True] + last_score.per_problem_diverged[1:],
            )
            return scores[:-1] + [diverged_last_score]

    monkeypatch.setattr(gate, "RuleEvaluator", EvaluatorWithOneRunDivergedAtTheLongHorizonOnly)
    record = check_family_on_the_tiny_least_squares_problems(tiny_problem_sets)
    last_seed_rule = list(SEED_RULES)[-1]
    diverged_by_horizon = record["tuned_seed_rules"][last_seed_rule]["per_problem_diverged"]
    assert diverged_by_horizon["steps"] == [False] * TINY_PROBLEMS
    assert diverged_by_horizon["long_horizon_steps"][0] is True
    for horizon_name in gate.HORIZON_NAMES:
        assert record["divergence_counts"][horizon_name]["tuned_seed_rules"][last_seed_rule] == sum(
            diverged_by_horizon[horizon_name]
        )
    log_ratios_by_horizon = record["tuned_seed_rules"][last_seed_rule]["per_problem_final_validation_log_ratio"]
    assert log_ratios_by_horizon["long_horizon_steps"][0] == LOG_RATIO_CAP


@pytest.mark.parametrize("horizon_name", gate.HORIZON_NAMES)
def test_a_tuned_seed_rule_that_could_not_be_run_on_the_held_out_problems_ends_the_check(
    tiny_problem_sets, monkeypatch, horizon_name
):
    # score_rule gives a rule that could not be run a score without per-problem values (INVALID_SCORE)
    held_out_problems = tiny_problem_sets["held_out"].problems_of_family("least_squares")

    class EvaluatorThatCannotRunTheLastTunedSeedRule(RuleEvaluator):
        def score_many(self, genomes):
            scores = super().score_many(genomes)
            if self.problems[0] is held_out_problems[0] and self.steps == STEPS_BY_HORIZON[horizon_name]:
                return scores[:-1] + [INVALID_SCORE]
            return scores

    monkeypatch.setattr(gate, "RuleEvaluator", EvaluatorThatCannotRunTheLastTunedSeedRule)
    option_name = "--" + horizon_name.replace("_", "-")
    with pytest.raises(
        RuntimeError,
        match=f"the tuned seed rule {list(SEED_RULES)[-1]} could not be run on the {TINY_PROBLEMS} held-out problems"
        f" of least_squares at {option_name}: its score holds 0 final validation log ratios and 0 divergence flags",
    ):
        check_family_on_the_tiny_least_squares_problems(tiny_problem_sets)
