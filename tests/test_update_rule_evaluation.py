import copy
import gzip
import json
import math
import random
import sys
import types
import warnings

import neat
import numpy as np
import pytest
import torch
from torch.func import functional_call
from update_rule_test_helpers import connect, empty_rule, set_node

import evolve_update_rules
import update_rule_evaluation
from evolve_update_rules import (
    LARGER_LEARNING_RATE_FACTORS,
    LEARNING_RATE_FACTORS,
    SEARCH_MODES,
    SMALLER_LEARNING_RATE_FACTORS,
    STANDARDIZED_GROUP,
    UPDATE_SCALE_FACTORS,
    EvolutionResult,
    ValidationLossArea,
    add_holm_adjustment,
    apply_search_mode,
    assign_pareto_fitness,
    compare_on_held_out,
    evolve,
    json_ready,
    retune_update_scales,
    select_on_problems,
    selection_value,
    structure_signature,
    tune_seed_hyperparameters,
    tune_seed_learning_rates,
    tune_seeds,
)
from update_rule_evaluation import (
    LOG_RATIO_CAP,
    LOG_RATIO_FLOOR,
    SCORE_FIELDS,
    FamilyStandardization,
    ProblemOutcome,
    RuleEvaluator,
    RuleScore,
    capped_log_ratio,
    diverged_outcome,
    one_intra_op_thread,
    rule_content_key,
    run_rule_on_problem,
    score_rule,
    validation_checkpoint_steps,
)
from update_rule_graph import (
    SEED_RULES,
    UpdateRuleGenome,
    UpdateRuleOptimizer,
    build_seed_genomes,
    scale_learning_rate,
    scale_update,
    update_scale_of,
)
from update_rule_problems import (
    FAMILY_SEED_OFFSETS,
    PROBLEM_FAMILIES,
    STREAMING_BATCH_SIZE,
    STREAMING_POOL_STEPS,
    STREAMING_VALIDATION_SAMPLES,
    make_problem_suite,
    make_problems,
    problem_indices_by_family,
)
from update_rule_statistics import (
    bootstrap_mean_interval,
    holm_adjusted_p_values,
    largest_p_value,
    paired_comparison,
    sign_test_two_sided_p_value,
    wilcoxon_test,
)
from utility import repository_file

TRAINING_FAMILIES = ["teacher_student_streaming", "least_squares"]


def _load_neat_config():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return neat.Config(
            UpdateRuleGenome,
            neat.DefaultReproduction,
            neat.DefaultSpeciesSet,
            neat.DefaultStagnation,
            repository_file("neat-config-update-rules"),
        )


@pytest.fixture(scope="module")
def neat_config():
    return _load_neat_config()


@pytest.fixture()
def seeds(neat_config):
    return build_seed_genomes(neat_config.genome_config)


def _scores_are_equal(first: RuleScore, second: RuleScore) -> bool:
    """Field-by-field equality in which NaN equals NaN (a streaming problem has no final training loss)."""
    if first.valid != second.valid or first.per_problem_diverged != second.per_problem_diverged:
        return False
    for field_name in SCORE_FIELDS:
        if not np.array_equal(getattr(first, field_name), getattr(second, field_name), equal_nan=True):
            return False
        if not np.array_equal(
            getattr(first, f"per_problem_{field_name}"), getattr(second, f"per_problem_{field_name}"), equal_nan=True
        ):
            return False
    if set(first.family_means) != set(second.family_means):
        return False
    return all(
        np.array_equal(
            [first.family_means[family][field_name] for field_name in SCORE_FIELDS],
            [second.family_means[family][field_name] for field_name in SCORE_FIELDS],
            equal_nan=True,
        )
        for family in first.family_means
    )


class PreparedScoreEvaluator:
    """Stands in for a RuleEvaluator: returns the score a function assigns to each genome."""

    def __init__(self, problems, score_of_genome):
        self.problems = list(problems)
        self.score_of_genome = score_of_genome
        self.rules_run = 0
        self.scored_genomes = []

    def score_many(self, genomes):
        self.rules_run += len(genomes)
        self.scored_genomes.extend(genomes)
        return [self.score_of_genome(genome) for genome in genomes]


def _score_with_family_means(family_means, valid=True, diverged_problems=0):
    """A RuleScore whose four fields have the given mean in each family (one problem per family)."""
    families = list(family_means)
    per_problem = [family_means[family] for family in families]
    overall_mean = float(np.mean(per_problem))
    return RuleScore(
        valid,
        overall_mean,
        overall_mean,
        list(per_problem),
        list(per_problem),
        overall_mean,
        overall_mean,
        list(per_problem),
        list(per_problem),
        [index < diverged_problems for index in range(len(families))],
        {family: {field_name: family_means[family] for field_name in SCORE_FIELDS} for family in families},
    )


# --------------------------------------------------------------------------------------------------
# Running a rule on a problem
# --------------------------------------------------------------------------------------------------
# Checkpoints after which the validation loss enters the validation area, written out by hand.
CHECKPOINT_STEPS_BY_STEP_COUNT = {
    3: [1, 2, 3],
    12: [1, 2, 4, 5, 6, 7, 8, 10, 11, 12],
    30: [3, 6, 9, 12, 15, 18, 21, 24, 27, 30],
}


def _per_tensor_reference(genome, genome_config, problem, steps):
    """Train with one rule application per parameter tensor and a batch loop written here: step t of a
    streaming problem uses samples [64 t, 64 (t + 1)) of the pool. Returns the four log ratios."""
    optimizer = UpdateRuleOptimizer(genome, genome_config)
    parameters = {name: value.clone().requires_grad_(True) for name, value in problem.initial_parameters.items()}
    loss_function = {
        "mean_squared_error": torch.nn.functional.mse_loss,
        "cross_entropy": torch.nn.functional.cross_entropy,
    }[problem.loss_name]

    def loss_on(current_parameters, inputs, targets):
        return loss_function(functional_call(problem.model, current_parameters, (inputs,)), targets)

    def validation_loss(current_parameters):
        with torch.no_grad():
            return float(loss_on(current_parameters, problem.validation_inputs, problem.validation_targets))

    def full_training_loss(current_parameters):
        with torch.no_grad():
            return float(loss_on(current_parameters, problem.train_inputs, problem.train_targets))

    initial_validation_loss = validation_loss(parameters)
    initial_training_loss = full_training_loss(parameters)
    previous_loss = torch.zeros(())
    batch_losses, validation_losses_after_step = [], []
    for step_index in range(steps):
        if problem.is_streaming:
            first_sample = step_index * STREAMING_BATCH_SIZE
            batch = slice(first_sample, first_sample + STREAMING_BATCH_SIZE)
            inputs, targets = problem.train_inputs[batch], problem.train_targets[batch]
        else:
            inputs, targets = problem.train_inputs, problem.train_targets
        loss = loss_on(parameters, inputs, targets)
        batch_losses.append(float(loss.detach()))
        names = list(parameters)
        gradients = torch.autograd.grad(loss, [parameters[name] for name in names], allow_unused=True)
        new_values = optimizer.step(
            loss.detach(), previous_loss, [(name, parameters[name].detach()) for name in names], gradients
        )
        parameters = {name: new_values[name].detach().requires_grad_(True) for name in names}
        previous_loss = loss.detach()
        validation_losses_after_step.append(validation_loss(parameters))
    checkpoint_losses = [validation_losses_after_step[step - 1] for step in CHECKPOINT_STEPS_BY_STEP_COUNT[steps]]
    return {
        "final_validation_log_ratio": math.log(validation_losses_after_step[-1] / initial_validation_loss),
        "training_area_log_ratio": math.log(float(np.mean(batch_losses)) / batch_losses[0]),
        "validation_area_log_ratio": math.log(float(np.mean(checkpoint_losses)) / initial_validation_loss),
        "final_training_log_ratio": (
            float("nan") if problem.is_streaming else math.log(full_training_loss(parameters) / initial_training_loss)
        ),
    }


def _rule_that_reads_both_losses():
    """parameter_update = -0.01 * gradient - 0.01 * gradient * loss - 0.01 * gradient * previous_loss."""
    rule = empty_rule()
    for node_key, loss_input in ((910, "loss"), (911, "previous_loss")):
        set_node(rule, node_key, aggregation="product")
        connect(rule, "gradient", node_key, 1.0)
        connect(rule, loss_input, node_key, 1.0)
        connect(rule, node_key, "parameter_update", -0.01)
    connect(rule, "gradient", "parameter_update", -0.01)
    return rule


@pytest.mark.parametrize("steps", [12, 30])
@pytest.mark.parametrize("family", sorted(PROBLEM_FAMILIES))
def test_flat_evaluation_matches_one_rule_application_per_tensor(family, steps, seeds, neat_config):
    problems = make_problems(2, random_seed=11, family=family)
    rules = {name: seeds[name] for name in ("sgd", "momentum", "adam", "lion")}
    rules["reads_both_losses"] = _rule_that_reads_both_losses()
    for rule_name, rule in rules.items():
        optimizer = UpdateRuleOptimizer(rule, neat_config.genome_config)
        for problem in problems:
            expected = _per_tensor_reference(rule, neat_config.genome_config, problem, steps)
            outcome = run_rule_on_problem(optimizer, problem, steps)
            assert not outcome.diverged, (rule_name, family)
            for field_name in SCORE_FIELDS:
                expected_value, actual_value = expected[field_name], getattr(outcome, field_name)
                if math.isnan(expected_value):
                    assert math.isnan(actual_value), (rule_name, family, field_name)
                else:
                    assert actual_value == pytest.approx(expected_value, abs=1e-5), (rule_name, family, field_name)


def test_validation_checkpoints_are_the_steps_written_out_by_hand():
    for steps, checkpoint_steps in CHECKPOINT_STEPS_BY_STEP_COUNT.items():
        assert validation_checkpoint_steps(steps) == checkpoint_steps


def test_validation_checkpoints_end_at_the_last_step_and_are_at_most_ten():
    for steps in (1, 3, 10, 30, 150, 1000):
        checkpoints = validation_checkpoint_steps(steps)
        assert checkpoints[-1] == steps
        assert checkpoints == sorted(set(checkpoints))
        assert 1 <= len(checkpoints) <= 10
        assert checkpoints[0] >= 1


def test_capped_log_ratio_has_a_cap_for_divergence_and_a_lower_floor_for_tiny_losses():
    assert capped_log_ratio(float("nan"), 1.0) == LOG_RATIO_CAP
    assert capped_log_ratio(float("inf"), 1.0) == LOG_RATIO_CAP
    assert capped_log_ratio(1e9, 1.0) == LOG_RATIO_CAP
    assert capped_log_ratio(0.0, 1.0) == LOG_RATIO_FLOOR
    assert capped_log_ratio(1e-30, 1.0) == LOG_RATIO_FLOOR
    assert capped_log_ratio(0.5, 1.0) == pytest.approx(math.log(0.5))
    assert capped_log_ratio(1e-8, 1.0) == pytest.approx(math.log(1e-8))  # above the floor: reported unchanged
    assert LOG_RATIO_FLOOR < -LOG_RATIO_CAP


def test_a_diverging_rule_gets_the_cap_on_every_quantity_and_is_counted(seeds, neat_config):
    problems = make_problems(1, random_seed=5)
    diverging = scale_learning_rate(seeds["sgd"], 1.0e12)
    score = score_rule(diverging, neat_config.genome_config, problems, steps=10)
    assert not score.valid
    for field_name in SCORE_FIELDS:
        assert getattr(score, field_name) == LOG_RATIO_CAP
    assert score.per_problem_diverged == [True]
    assert score.diverged_problem_count == 1


def test_a_rule_that_diverges_on_one_problem_is_invalid_even_when_its_mean_improves(monkeypatch, seeds, neat_config):
    problems = make_problems(4, random_seed=5, family="least_squares")
    good_outcome = ProblemOutcome(-5.0, -5.0, -5.0, -5.0)
    outcome_by_problem = {id(problem): good_outcome for problem in problems}
    monkeypatch.setattr(
        update_rule_evaluation, "run_rule_on_problem", lambda optimizer, problem, steps: outcome_by_problem[id(problem)]
    )
    assert score_rule(seeds["sgd"], neat_config.genome_config, problems, steps=3).valid
    outcome_by_problem[id(problems[2])] = diverged_outcome(problems[2])
    score = score_rule(seeds["sgd"], neat_config.genome_config, problems, steps=3)
    assert score.final_validation_log_ratio == pytest.approx((3 * -5.0 + LOG_RATIO_CAP) / 4)
    assert score.final_validation_log_ratio < 0.0
    assert score.diverged_problem_count == 1 and not score.valid


def test_a_rule_must_lower_validation_loss_in_every_family(monkeypatch, seeds, neat_config):
    problems = make_problem_suite(["least_squares", "mixture_classification_streaming"], 1, random_seed=5)
    outcome_by_family = {
        "least_squares": ProblemOutcome(-9.0, -9.0, -9.0, -9.0),
        "mixture_classification_streaming": ProblemOutcome(0.2, -0.1, 0.1, float("nan")),
    }
    monkeypatch.setattr(
        update_rule_evaluation,
        "run_rule_on_problem",
        lambda optimizer, problem, steps: outcome_by_family[problem.family],
    )
    score = score_rule(seeds["sgd"], neat_config.genome_config, problems, steps=3)
    assert score.final_validation_log_ratio == pytest.approx(-4.4)  # the mean over both families improves
    assert not score.valid
    assert score.family_means["least_squares"]["final_validation_log_ratio"] == -9.0
    assert score.final_training_log_ratio == -9.0  # the mean skips the streaming problem, which has none
    assert math.isnan(score.family_means["mixture_classification_streaming"]["final_training_log_ratio"])
    outcome_by_family["mixture_classification_streaming"] = ProblemOutcome(-0.2, -0.1, -0.1, float("nan"))
    assert score_rule(seeds["sgd"], neat_config.genome_config, problems, steps=3).valid


def test_validation_area_lies_between_the_best_and_worst_checkpoint(seeds, neat_config):
    problem = make_problems(1, random_seed=7)[0]
    optimizer = UpdateRuleOptimizer(seeds["sgd"], neat_config.genome_config)
    checkpoint_log_ratios = [
        run_rule_on_problem(optimizer, problem, steps=checkpoint_step).final_validation_log_ratio
        for checkpoint_step in validation_checkpoint_steps(20)
    ]
    outcome = run_rule_on_problem(optimizer, problem, steps=20)
    assert min(checkpoint_log_ratios) - 1e-9 <= outcome.validation_area_log_ratio <= max(checkpoint_log_ratios) + 1e-9
    assert outcome.final_validation_log_ratio == pytest.approx(checkpoint_log_ratios[-1], abs=1e-9)


def test_a_streaming_problem_has_no_final_training_loss_and_a_full_batch_problem_has_one(seeds, neat_config):
    optimizer = UpdateRuleOptimizer(seeds["sgd"], neat_config.genome_config)
    streaming_problem = make_problems(1, random_seed=8, family="teacher_student_streaming")[0]
    full_batch_problem = make_problems(1, random_seed=8, family="least_squares")[0]
    assert math.isnan(run_rule_on_problem(optimizer, streaming_problem, steps=4).final_training_log_ratio)
    assert math.isfinite(run_rule_on_problem(optimizer, full_batch_problem, steps=4).final_training_log_ratio)


def test_scoring_runs_with_one_thread_and_restores_the_setting():
    previous_thread_count = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        with one_intra_op_thread():
            assert torch.get_num_threads() == 1
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(previous_thread_count)


# --------------------------------------------------------------------------------------------------
# The evaluator
# --------------------------------------------------------------------------------------------------
def test_rule_evaluator_agrees_with_score_rule_and_runs_each_rule_once(seeds, neat_config):
    problems = make_problem_suite(TRAINING_FAMILIES, 1, random_seed=3)
    genomes = [seeds["sgd"], seeds["adam"], copy.deepcopy(seeds["sgd"])]
    genomes[2].key = 12345  # same rule under another genome key
    with RuleEvaluator(problems, steps=8) as evaluator:
        scores = evaluator.score_many(genomes)
        assert evaluator.rules_run == 2
        evaluator.score_many(genomes)
        assert evaluator.rules_run == 2
    for genome, score in zip(genomes, scores):
        assert _scores_are_equal(score, score_rule(genome, neat_config.genome_config, problems, steps=8))
    assert scores[0] is scores[2]
    assert set(scores[0].family_means) == set(TRAINING_FAMILIES)


def test_rule_content_key_separates_rules_that_differ_in_one_constant_or_in_update_scale(seeds):
    changed = scale_learning_rate(seeds["adam"], 1.5)
    assert rule_content_key(seeds["adam"]) != rule_content_key(changed)
    assert rule_content_key(seeds["adam"]) == rule_content_key(copy.deepcopy(seeds["adam"]))
    assert rule_content_key(seeds["adam"]) != rule_content_key(scale_update(seeds["adam"], 1.5))
    assert rule_content_key(scale_update(seeds["adam"], 1.0)) == rule_content_key(seeds["adam"])


def test_worker_processes_give_the_scores_of_a_single_process(seeds):
    problems = make_problem_suite(TRAINING_FAMILIES, 1, random_seed=4)
    genomes = [seeds[name] for name in ("sgd", "momentum", "rmsprop", "adam")]
    with RuleEvaluator(problems, steps=5) as single_process_evaluator:
        expected = single_process_evaluator.score_many(genomes)
    with RuleEvaluator(problems, steps=5, worker_count=2) as worker_evaluator:
        actual = worker_evaluator.score_many(genomes)
    for expected_score, actual_score in zip(expected, actual):
        assert _scores_are_equal(expected_score, actual_score)


# --------------------------------------------------------------------------------------------------
# Problems
# --------------------------------------------------------------------------------------------------
def test_make_problems_is_deterministic_and_restores_the_random_state():
    random.seed(99)
    np.random.seed(99)
    torch.manual_seed(99)
    expected_draws = (random.random(), float(np.random.rand()), float(torch.rand(())))
    random.seed(99)
    np.random.seed(99)
    torch.manual_seed(99)
    for family in PROBLEM_FAMILIES:
        first = make_problems(2, random_seed=21, family=family)
        second = make_problems(2, random_seed=21, family=family)
        other = make_problems(2, random_seed=22, family=family)
        for first_problem, second_problem in zip(first, second):
            assert torch.equal(first_problem.train_inputs, second_problem.train_inputs)
            assert torch.equal(first_problem.train_targets, second_problem.train_targets)
            assert torch.equal(first_problem.validation_targets, second_problem.validation_targets)
            assert torch.equal(first_problem.initial_flat_parameters, second_problem.initial_flat_parameters)
            assert first_problem.family == family
        assert not all(
            first_problem.train_inputs.shape == other_problem.train_inputs.shape
            and torch.equal(first_problem.train_inputs, other_problem.train_inputs)
            for first_problem, other_problem in zip(first, other)
        )
    assert (random.random(), float(np.random.rand()), float(torch.rand(()))) == expected_draws


def test_make_problems_rejects_an_unknown_family():
    with pytest.raises(ValueError):
        make_problems(1, random_seed=0, family="no_such_family")
    with pytest.raises(ValueError):
        make_problem_suite(["least_squares", "no_such_family"], 1, random_seed=0)


@pytest.mark.parametrize(
    "family", ["noisy_regression_streaming", "teacher_student_streaming", "mixture_classification_streaming"]
)
def test_a_streaming_problem_uses_each_sample_once_until_its_pool_is_exhausted(family):
    problem = make_problems(1, random_seed=8, family=family)[0]
    assert problem.is_streaming and problem.batch_size == STREAMING_BATCH_SIZE
    assert problem.train_inputs.shape[0] == STREAMING_BATCH_SIZE * STREAMING_POOL_STEPS
    assert problem.validation_inputs.shape[0] == STREAMING_VALIDATION_SAMPLES
    assert problem.steps_without_sample_reuse() == STREAMING_POOL_STEPS
    first_inputs, first_targets = problem.training_batch(0)
    second_inputs, _ = problem.training_batch(1)
    assert first_inputs.shape[0] == STREAMING_BATCH_SIZE and first_targets.shape[0] == STREAMING_BATCH_SIZE
    assert torch.equal(first_inputs, problem.train_inputs[:STREAMING_BATCH_SIZE])
    assert torch.equal(second_inputs, problem.train_inputs[STREAMING_BATCH_SIZE : 2 * STREAMING_BATCH_SIZE])
    last_inputs, _ = problem.training_batch(STREAMING_POOL_STEPS - 1)
    assert torch.equal(last_inputs, problem.train_inputs[-STREAMING_BATCH_SIZE:])
    wrapped_inputs, _ = problem.training_batch(STREAMING_POOL_STEPS)
    assert torch.equal(wrapped_inputs, first_inputs)


@pytest.mark.parametrize("family", ["noisy_regression_full_batch", "least_squares"])
def test_a_full_batch_problem_returns_every_training_sample_at_every_step(family):
    problem = make_problems(1, random_seed=8, family=family)[0]
    inputs, targets = problem.training_batch(17)
    assert inputs is problem.train_inputs and targets is problem.train_targets
    assert not problem.is_streaming and problem.steps_without_sample_reuse() is None


def test_unflatten_returns_the_initial_parameters():
    for family in PROBLEM_FAMILIES:
        problem = make_problems(1, random_seed=2, family=family)[0]
        rebuilt = problem.unflatten(problem.initial_flat_parameters)
        assert list(rebuilt) == list(problem.initial_parameters)
        for name, value in problem.initial_parameters.items():
            assert torch.equal(rebuilt[name], value)


def test_problem_suite_holds_every_family_in_order_and_draws_each_from_its_own_seed():
    families = sorted(PROBLEM_FAMILIES)
    suite = make_problem_suite(families, problems_per_family=2, random_seed=6)
    assert [problem.family for problem in suite] == [family for family in families for _ in range(2)]
    assert problem_indices_by_family(suite) == {
        family: [2 * family_index, 2 * family_index + 1] for family_index, family in enumerate(families)
    }
    assert len(set(FAMILY_SEED_OFFSETS.values())) == len(PROBLEM_FAMILIES)
    for family in ("least_squares", "teacher_student_streaming"):
        from_suite = [problem for problem in suite if problem.family == family]
        direct = make_problems(2, random_seed=6 + FAMILY_SEED_OFFSETS[family], family=family)
        for suite_problem, direct_problem in zip(from_suite, direct):
            assert torch.equal(suite_problem.train_inputs, direct_problem.train_inputs)


def test_least_squares_validation_loss_is_the_exact_excess_risk():
    for problem in make_problems(6, random_seed=14, family="least_squares"):
        dimension = int(problem.details["dimension"])
        validation_inputs = problem.validation_inputs.double().numpy()
        validation_targets = problem.validation_targets.double().numpy()[:, 0]
        hessian = validation_inputs.T @ validation_inputs / dimension
        optimum = np.linalg.solve(validation_inputs, validation_targets)
        eigenvalues = np.linalg.eigvalsh(hessian)
        assert eigenvalues[-1] == pytest.approx(problem.details["largest_eigenvalue"], rel=1e-3)
        assert eigenvalues[-1] / eigenvalues[0] == pytest.approx(problem.details["condition_number"], rel=2e-2)
        assert 10.0 <= problem.details["condition_number"] <= 1000.0 and 10 <= dimension <= 50
        off_diagonal_size = np.abs(hessian - np.diag(np.diag(hessian))).max()
        assert (off_diagonal_size < 1e-6) == (problem.details["is_rotated"] == 0.0)
        # the model starts at zero, so the first validation loss is optimum^T H optimum
        assert torch.count_nonzero(problem.initial_flat_parameters) == 0
        assert problem.validation_loss(problem.initial_flat_parameters) == pytest.approx(
            float(optimum @ hessian @ optimum), rel=1e-3
        )
        # and for any other parameter vector it is (w - optimum)^T H (w - optimum)
        generator = np.random.default_rng(0)
        other_parameters = generator.standard_normal(dimension)
        expected_excess_risk = float((other_parameters - optimum) @ hessian @ (other_parameters - optimum))
        actual = problem.validation_loss(torch.tensor(other_parameters, dtype=torch.float32))
        assert actual == pytest.approx(expected_excess_risk, rel=1e-3)
        # the optimum fits the noise-free training targets
        optimum_tensor = torch.tensor(optimum, dtype=torch.float32)
        initial_training_loss = float(
            problem.loss(problem.initial_flat_parameters, problem.train_inputs, problem.train_targets)
        )
        optimum_training_loss = float(problem.loss(optimum_tensor, problem.train_inputs, problem.train_targets))
        assert optimum_training_loss < 1e-6 * initial_training_loss
        assert problem.train_inputs.shape == (4 * dimension, dimension)


def test_mixture_classification_reports_the_bayes_cross_entropy_below_the_untrained_loss():
    for problem in make_problems(4, random_seed=15, family="mixture_classification_streaming"):
        class_count = int(problem.details["class_count"])
        assert problem.loss_name == "cross_entropy"
        assert problem.train_targets.dtype == torch.long
        assert int(problem.train_targets.min()) >= 0 and int(problem.train_targets.max()) == class_count - 1
        predictions = functional_call(
            problem.model, problem.unflatten(problem.initial_flat_parameters), (problem.validation_inputs,)
        )
        assert predictions.shape == (STREAMING_VALIDATION_SAMPLES, class_count)
        assert 0.0 < problem.details["bayes_cross_entropy"] < math.log(class_count)
        assert problem.details["bayes_cross_entropy"] < problem.validation_loss(problem.initial_flat_parameters)
        assert 0.0 <= problem.details["bayes_error_rate"] < 1.0 - 1.0 / class_count


def test_teacher_student_targets_are_standardized():
    for problem in make_problems(4, random_seed=16, family="teacher_student_streaming"):
        assert abs(float(problem.validation_targets.mean())) < 0.25
        assert 0.6 < float(problem.validation_targets.std()) < 1.5
        assert math.isfinite(problem.validation_loss(problem.initial_flat_parameters))
        assert problem.train_inputs.shape[1] == int(problem.details["input_dimension"])


# --------------------------------------------------------------------------------------------------
# Standardization across families
# --------------------------------------------------------------------------------------------------
def test_family_standardization_averages_standardized_family_means():
    standardization = FamilyStandardization(
        center={
            "a": {field_name: -1.0 for field_name in SCORE_FIELDS},
            "b": {field_name: -10.0 for field_name in SCORE_FIELDS},
        },
        scale={
            "a": {field_name: 0.1 for field_name in SCORE_FIELDS},
            "b": {field_name: 2.0 for field_name in SCORE_FIELDS},
        },
    )
    score = _score_with_family_means({"a": -1.2, "b": -8.0})
    # family a: (-1.2 + 1) / 0.1 = -2; family b: (-8 + 10) / 2 = +1; mean -0.5
    assert standardization.standardized_value(score, "final_validation_log_ratio") == pytest.approx(-0.5)
    assert selection_value(score, "final_validation", standardization) == pytest.approx(-0.5)
    assert selection_value(score, "final_validation") == pytest.approx(-4.6)  # the plain mean over problems
    assert standardization.families == ["a", "b"]
    problems = [types.SimpleNamespace(family="a"), types.SimpleNamespace(family="b")]
    assert standardization.standardized_per_problem_values(score, problems, "training_area_log_ratio") == (
        pytest.approx([-12.0, -4.0])
    )
    other_family_problems = [types.SimpleNamespace(family="a"), types.SimpleNamespace(family="c")]
    other_values = standardization.standardized_per_problem_values(
        score, other_family_problems, "training_area_log_ratio"
    )
    assert other_values[0] == pytest.approx(-12.0) and math.isnan(other_values[1])
    with pytest.raises(ValueError):
        standardization.standardized_value(_score_with_family_means({"a": -1.0}), "final_validation_log_ratio")
    # a rule whose graph could not be evaluated ranks behind every scored rule
    assert standardization.standardized_value(update_rule_evaluation.INVALID_SCORE, "final_validation_log_ratio") > 1e6
    with pytest.raises(ValueError):
        selection_value(score, "no_such_objective")


# --------------------------------------------------------------------------------------------------
# Tuning the seeds
# --------------------------------------------------------------------------------------------------
def _factor_of(genome) -> float:
    return genome.hyperparameters["learning_rate"] / SEED_RULES[genome.seed_name][1]


# Added to the family means of each seed so that the seeds do not tie (FamilyStandardization refuses a family
# in which they do); the offsets have mean zero, so they leave the centers unchanged.
SEED_OFFSET_BY_NAME = {name: 0.01 * (index - (len(SEED_RULES) - 1) / 2) for index, name in enumerate(SEED_RULES)}


def _evaluator_with_optimum_at(log10_of_best_factor_by_family):
    """Family mean = (log10 factor - optimum of the family)^2 - 100, plus the offset of the seed."""
    problems = [types.SimpleNamespace(family=family) for family in log10_of_best_factor_by_family]

    def score_of_genome(genome):
        factor = _factor_of(genome)
        return _score_with_family_means(
            {
                family: (math.log10(factor) - log10_of_best_factor) ** 2 - 100.0 + SEED_OFFSET_BY_NAME[genome.seed_name]
                for family, log10_of_best_factor in log10_of_best_factor_by_family.items()
            }
        )

    return PreparedScoreEvaluator(problems, score_of_genome)


def test_tune_seeds_extends_the_grid_while_a_family_optimum_is_at_its_end(neat_config):
    # family "high" is best near factor 3162 (beyond the first grid), family "low" near 1
    evaluator = _evaluator_with_optimum_at({"high": 3.5, "low": 0.0})
    seed_tuning = tune_seeds(neat_config.genome_config, evaluator)
    for name in SEED_RULES:
        factors = sorted(float(factor) for factor in seed_tuning.table[name]["selection_value_by_factor"])
        # 1000 and 3000 are added because 300 and then 1000 are best for "high"; 10000 shows 3000 is interior
        assert factors == pytest.approx(sorted(LEARNING_RATE_FACTORS + LARGER_LEARNING_RATE_FACTORS[:3]))
        high_values = seed_tuning.table[name]["family_mean_by_factor"]["high"]
        assert float(min(high_values, key=high_values.get)) == pytest.approx(3000.0)
        assert seed_tuning.table[name]["has_valid_factor"]
    assert seed_tuning.standardization.center["high"]["final_validation_log_ratio"] == pytest.approx(
        (math.log10(3000.0) - 3.5) ** 2 - 100.0
    )
    assert seed_tuning.standardization.center["low"]["final_validation_log_ratio"] == pytest.approx(-100.0)


def test_tune_seeds_extends_towards_smaller_factors_and_can_be_told_not_to(neat_config):
    evaluator = _evaluator_with_optimum_at({"only": -3.2})
    seed_tuning = tune_seeds(neat_config.genome_config, evaluator)
    factors = sorted(float(factor) for factor in seed_tuning.table["adam"]["selection_value_by_factor"])
    assert factors == pytest.approx(sorted(LEARNING_RATE_FACTORS + SMALLER_LEARNING_RATE_FACTORS[:3]))
    assert seed_tuning.table["adam"]["best_factor"] == pytest.approx(0.001)
    assert not seed_tuning.table["adam"]["best_factor_is_at_grid_edge"]
    assert _factor_of(seed_tuning.tuned_seeds["adam"]) == pytest.approx(0.001)
    assert [_factor_of(candidate) for candidate in seed_tuning.candidates["adam"]] == pytest.approx(
        [0.001, 0.0003, 0.003]
    )
    without_extension = tune_seeds(
        neat_config.genome_config, _evaluator_with_optimum_at({"only": -3.2}), extend_grid=False
    )
    assert without_extension.table["adam"]["best_factor"] == pytest.approx(0.01)
    assert without_extension.table["adam"]["best_factor_is_at_grid_edge"]


def test_tune_seeds_prefers_a_valid_factor_to_a_better_invalid_one(neat_config):
    problems = [types.SimpleNamespace(family="only")]

    def score_of_genome(genome):
        factor = _factor_of(genome)
        # the larger the factor the lower the value, but factors above 3 are not valid
        return _score_with_family_means(
            {"only": -math.log10(factor) - 50.0 + SEED_OFFSET_BY_NAME[genome.seed_name]},
            valid=factor <= 3.0 * (1 + 1e-9),
        )

    seed_tuning = tune_seeds(
        neat_config.genome_config, PreparedScoreEvaluator(problems, score_of_genome), extend_grid=False
    )
    for name in SEED_RULES:
        assert seed_tuning.table[name]["best_factor"] == pytest.approx(3.0)
        assert all(_factor_of(candidate) <= 3.0 * (1 + 1e-9) for candidate in seed_tuning.candidates[name])


def test_tuned_seeds_lower_validation_loss_on_the_training_families():
    problems = make_problem_suite(TRAINING_FAMILIES, 2, random_seed=31)
    genome_config = _load_neat_config().genome_config
    with RuleEvaluator(problems, steps=10) as evaluator:
        seed_tuning = tune_seeds(genome_config, evaluator)
        tuned_scores = evaluator.score_many(list(seed_tuning.tuned_seeds.values()))
    assert set(seed_tuning.standardization.center) == set(TRAINING_FAMILIES)
    for name, score in zip(seed_tuning.tuned_seeds, tuned_scores):
        assert score.valid, name
        value_by_factor = seed_tuning.table[name]["selection_value_by_factor"]
        assert selection_value(score, "final_validation", seed_tuning.standardization) == pytest.approx(
            value_by_factor[str(seed_tuning.table[name]["best_factor"])]
        )
    for family in TRAINING_FAMILIES:
        assert seed_tuning.standardization.scale[family]["final_validation_log_ratio"] > 0.0
    # a streaming family has no final training loss to standardize
    assert math.isnan(seed_tuning.standardization.scale["teacher_student_streaming"]["final_training_log_ratio"])
    assert seed_tuning.standardization.scale["least_squares"]["final_training_log_ratio"] > 0.0
    tuned_from_wrapper, table_from_wrapper = tune_seed_learning_rates(genome_config, problems, steps=10)
    assert {name: _factor_of(genome) for name, genome in tuned_from_wrapper.items()} == pytest.approx(
        {name: _factor_of(genome) for name, genome in seed_tuning.tuned_seeds.items()}
    )
    assert table_from_wrapper.keys() == seed_tuning.table.keys()


def test_random_search_starts_from_the_grid_tuned_seed_and_returns_valid_candidates_best_first():
    problems = make_problem_suite(TRAINING_FAMILIES, 1, random_seed=32)
    genome_config = _load_neat_config().genome_config
    with RuleEvaluator(problems, steps=8) as evaluator:
        seed_tuning = tune_seeds(genome_config, evaluator)
        search_arguments = dict(trials_per_seed=4, random_seed=0, candidate_count=3)
        candidates, table = tune_seed_hyperparameters(
            genome_config, evaluator, seed_tuning, "final_validation", **search_arguments
        )
        repeated_candidates, _ = tune_seed_hyperparameters(
            genome_config, evaluator, seed_tuning, "final_validation", **search_arguments
        )
        for name in SEED_RULES:
            assert table[name]["trials"] == 4
            assert table[name]["best_selection_value"] <= table[name]["grid_tuned_selection_value"]
            assert 1 <= len(candidates[name]) <= 3
            scores = evaluator.score_many(candidates[name])
            values = [selection_value(score, "final_validation", seed_tuning.standardization) for score in scores]
            assert values == sorted(values)
            assert values[0] == pytest.approx(table[name]["best_selection_value"])
            assert all(score.valid for score in scores)
            assert [rule_content_key(genome) for genome in candidates[name]] == [
                rule_content_key(genome) for genome in repeated_candidates[name]
            ]
            assert structure_signature(candidates[name][0]) == structure_signature(seed_tuning.tuned_seeds[name])


# --------------------------------------------------------------------------------------------------
# Search modes, fitness, evolution and selection
# --------------------------------------------------------------------------------------------------
def test_constants_only_mutation_keeps_the_graph_of_the_seed():
    config = _load_neat_config()
    seed_genomes = build_seed_genomes(config.genome_config)
    apply_search_mode(config.genome_config, "constants_only")
    random.seed(0)
    constants_changed = 0
    for seed_genome in seed_genomes.values():
        child = copy.deepcopy(seed_genome)
        for _ in range(60):
            child.mutate(config.genome_config)
        assert structure_signature(child) == structure_signature(seed_genome)
        constants_changed += rule_content_key(child) != rule_content_key(seed_genome)
    assert constants_changed == len(seed_genomes)


def test_structure_mode_leaves_the_configured_mutation_rates():
    config = _load_neat_config()
    apply_search_mode(config.genome_config, "structure_and_constants")
    assert config.genome_config.conn_add_prob > 0.0 and config.genome_config.node_add_prob > 0.0
    with pytest.raises(ValueError):
        apply_search_mode(config.genome_config, "no_such_mode")
    assert set(SEARCH_MODES) == {"structure_and_constants", "constants_only"}


def test_pareto_fitness_breaks_ties_with_the_selection_objective(seeds):
    faster_on_training, faster_on_validation = (copy.deepcopy(seeds["sgd"]) for _ in range(2))
    faster_on_training.key, faster_on_validation.key = 1, 2
    scores = {
        1: RuleScore(True, -1.0, -2.0, [], [], validation_area_log_ratio=-0.5),
        2: RuleScore(True, -1.0, -1.0, [], [], validation_area_log_ratio=-1.5),
    }
    assign_pareto_fitness([faster_on_training, faster_on_validation], scores, "training_area")
    assert faster_on_training.fitness > faster_on_validation.fitness
    assign_pareto_fitness([faster_on_training, faster_on_validation], scores, "validation_area")
    assert faster_on_validation.fitness > faster_on_training.fitness
    assert selection_value(scores[2], "validation_area") == -1.5
    assert ValidationLossArea.objective == "min"


def test_pareto_fitness_can_rank_on_standardized_values(seeds):
    standardization = FamilyStandardization(
        center={family: {field_name: 0.0 for field_name in SCORE_FIELDS} for family in ("a", "b")},
        scale={
            "a": {field_name: 0.01 for field_name in SCORE_FIELDS},
            "b": {field_name: 10.0 for field_name in SCORE_FIELDS},
        },
    )
    better_in_small_spread_family, better_in_large_spread_family = (copy.deepcopy(seeds["sgd"]) for _ in range(2))
    better_in_small_spread_family.key, better_in_large_spread_family.key = 1, 2
    scores = {
        1: _score_with_family_means({"a": -0.10, "b": -1.0}),  # standardized: (-10 - 0.1) / 2
        2: _score_with_family_means({"a": -0.05, "b": -3.0}),  # standardized: (-5 - 0.3) / 2
    }
    genomes = [better_in_small_spread_family, better_in_large_spread_family]
    assign_pareto_fitness(genomes, scores, "final_validation")
    assert better_in_large_spread_family.fitness > better_in_small_spread_family.fitness  # the plain mean
    assign_pareto_fitness(genomes, scores, "final_validation", standardization)
    assert better_in_small_spread_family.fitness > better_in_large_spread_family.fitness


@pytest.mark.parametrize("search_mode", SEARCH_MODES)
def test_evolve_returns_distinct_valid_candidates_best_first(search_mode):
    config = _load_neat_config()
    config.pop_size = 14
    apply_search_mode(config.genome_config, search_mode)
    problems = make_problem_suite(TRAINING_FAMILIES, 1, random_seed=41)
    random.seed(0)
    with RuleEvaluator(problems, steps=6) as evaluator:
        seed_tuning = tune_seeds(config.genome_config, evaluator, extend_grid=False)
        result = evolve(
            config,
            seed_tuning.tuned_seeds,
            problems,
            6,
            generations=3,
            evaluator=evaluator,
            standardization=seed_tuning.standardization,
            candidate_count=5,
        )
        assert isinstance(result, EvolutionResult)
        assert [entry["generation"] for entry in result.history] == [0, 1, 2]
        assert all(entry["population"] == 14 for entry in result.history)
        assert 1 <= len(result.candidates) <= 5
        assert result.best_genome is result.candidates[0][0] and result.best_score is result.candidates[0][1]
        content_keys = [rule_content_key(genome) for genome, _ in result.candidates]
        assert len(set(content_keys)) == len(content_keys)
        values = [
            selection_value(score, "final_validation", seed_tuning.standardization) for _, score in result.candidates
        ]
        assert values == sorted(values)
        assert values[0] == pytest.approx(min(entry["best_selection_value"] for entry in result.history))
        for genome, score in result.candidates:
            assert score.valid
            assert _scores_are_equal(score, evaluator.score(genome))
    seed_signatures = {structure_signature(seed) for seed in seed_tuning.tuned_seeds.values()}
    if search_mode == "constants_only":
        assert all(structure_signature(genome) in seed_signatures for genome, _ in result.candidates)
        assert all(entry["structurally_new"] == 0 for entry in result.history)


def test_select_on_problems_takes_the_best_candidate_that_is_valid_on_the_selection_problems():
    candidates = [types.SimpleNamespace(name=name) for name in ("first", "second", "third")]
    score_by_name = {
        "first": _score_with_family_means({"a": -1.0}),
        "second": _score_with_family_means({"a": -3.0}, valid=False),
        "third": _score_with_family_means({"a": -2.0}),
    }
    evaluator = PreparedScoreEvaluator([types.SimpleNamespace(family="a")], lambda genome: score_by_name[genome.name])
    selected, record = select_on_problems(candidates, evaluator, "final_validation")
    assert selected.name == "third" and record["selected_candidate_index"] == 2
    assert record["selection_values"] == [-1.0, -3.0, -2.0]
    assert record["valid_on_selection_problems"] == [True, False, True]
    # without selection problems, and when no candidate is valid on them, the search's own best is kept
    assert select_on_problems(candidates, None)[0].name == "first"
    for score in score_by_name.values():
        score.valid = False
    assert select_on_problems(candidates, evaluator, "final_validation")[0].name == "first"
    with pytest.raises(ValueError):
        select_on_problems([], evaluator)


def test_retune_update_scales_picks_the_best_valid_scale_for_every_rule(seeds):
    def score_of_genome(genome):
        scale = update_scale_of(genome)
        # the value keeps falling with the scale, but scales above 10 are not valid
        return _score_with_family_means({"a": -math.log10(scale) - 5.0}, valid=scale <= 10.0 * (1 + 1e-9))

    evaluator = PreparedScoreEvaluator([types.SimpleNamespace(family="a")], score_of_genome)
    rules = {"sgd": seeds["sgd"], "adam": seeds["adam"]}
    retuned, table = retune_update_scales(rules, evaluator, "final_validation")
    assert evaluator.rules_run == len(rules) * len(UPDATE_SCALE_FACTORS)
    for name in rules:
        assert update_scale_of(retuned[name]) == pytest.approx(10.0)
        assert table[name]["best_update_scale_factor"] == pytest.approx(10.0)
        assert not table[name]["best_factor_is_at_grid_edge"]
        assert table[name]["has_valid_factor"]
        assert update_scale_of(rules[name]) == 1.0


# --------------------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------------------
def test_holm_adjustment_matches_a_hand_computed_family():
    # sorted: 0.005 (x4), 0.01 (x3), 0.03 (x2), 0.04 (x1, raised to the running maximum 0.06)
    assert holm_adjusted_p_values([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm_adjusted_p_values([0.5, 0.6]) == pytest.approx([1.0, 1.0])
    assert holm_adjusted_p_values([]) == []


def test_paired_comparison_reports_direction_counts_and_an_interval_around_the_mean():
    candidate_values = [-0.1, -0.2, -0.3, -0.4, -0.5, -0.6, -0.7, -0.8]  # eight distinct differences
    baseline_values = [0.0] * 8
    result = paired_comparison(candidate_values, baseline_values)
    assert result["problems"] == 8 and result["candidate_better_on_problems"] == 8
    assert result["candidate_worse_on_problems"] == 0
    lower, upper = result["bootstrap_95_interval"]
    assert lower <= result["mean_difference"] <= upper < 0.0
    assert result["median_difference"] == pytest.approx(-0.45)
    assert result["wilcoxon_two_sided_p"] == pytest.approx(2 / 2**8)
    assert result["wilcoxon_method"] == "exact"
    unchanged = paired_comparison(baseline_values, baseline_values)
    assert unchanged["wilcoxon_two_sided_p"] == 1.0 and unchanged["wilcoxon_method"] == "no nonzero difference"
    with pytest.raises(ValueError):
        paired_comparison([0.0, 1.0], [0.0])
    with pytest.raises(ValueError):
        paired_comparison([0.0, float("nan")], [0.0, 1.0])


def test_wilcoxon_test_uses_pratt_zero_handling_when_differences_are_zero_or_tied():
    from scipy.stats import wilcoxon

    with_zeros = [0.0, 0.0, 0.0, -0.1, -0.2, -0.3, -0.4, -0.5, -0.6, -0.7]
    p_value, method = wilcoxon_test(with_zeros, [0.0] * 10)
    assert method == "normal approximation, Pratt zeros"
    expected = wilcoxon(with_zeros, zero_method="pratt", correction=False, method="approx").pvalue
    assert p_value == pytest.approx(float(expected))
    # dropping the zeros (the default of scipy) would give the exact p-value of seven differences of one sign
    assert p_value != pytest.approx(2 / 2**7)
    with_ties = [-0.1, -0.1, -0.2, -0.3, 0.4, -0.5]
    assert wilcoxon_test(with_ties, [0.0] * 6)[1] == "normal approximation, Pratt zeros"
    many_distinct = [(-1) ** index * (index + 1) * 0.01 for index in range(60)]
    assert wilcoxon_test(many_distinct, [0.0] * 60)[1] == "normal approximation, Pratt zeros"
    assert wilcoxon_test([0.1, -0.2, 0.3], [0.0] * 3)[1] == "exact"


def test_sign_test_is_the_exact_binomial_test_on_nonzero_differences():
    # 9 negative and 1 positive of 10: 2 * (1 + 10) / 2^10
    assert sign_test_two_sided_p_value([-1.0] * 9 + [1.0]) == pytest.approx(22 / 1024)
    assert sign_test_two_sided_p_value([-1.0] * 9 + [1.0, 0.0, 0.0]) == pytest.approx(22 / 1024)
    assert sign_test_two_sided_p_value([-0.5] * 10) == pytest.approx(2 / 1024)
    assert sign_test_two_sided_p_value([0.0, 0.0]) == 1.0
    assert sign_test_two_sided_p_value([]) == 1.0


def test_bootstrap_interval_is_reproducible_and_covers_a_constant():
    assert bootstrap_mean_interval([2.0] * 6) == (2.0, 2.0)
    assert bootstrap_mean_interval([0.1, 0.4, -0.2, 0.3]) == bootstrap_mean_interval([0.1, 0.4, -0.2, 0.3])
    assert all(math.isnan(bound) for bound in bootstrap_mean_interval([]))


def test_largest_p_value_is_the_p_value_of_differing_from_every_baseline():
    assert largest_p_value([0.001, 0.2, 0.03]) == 0.2
    assert math.isnan(largest_p_value([]))


# --------------------------------------------------------------------------------------------------
# Comparison on held-out problems
# --------------------------------------------------------------------------------------------------
def test_compare_on_held_out_tests_each_candidate_against_every_other_rule_per_family_and_pooled(seeds):
    families = TRAINING_FAMILIES + ["mixture_classification_streaming"]
    problems = make_problem_suite(families, problems_per_family=3, random_seed=13)
    standardization = FamilyStandardization(
        center={family: {field_name: -1.0 for field_name in SCORE_FIELDS} for family in TRAINING_FAMILIES},
        scale={
            "teacher_student_streaming": {field_name: 0.5 for field_name in SCORE_FIELDS},
            "least_squares": {field_name: 2.0 for field_name in SCORE_FIELDS},
        },
    )
    rules = {
        "sgd": seeds["sgd"],
        "adam": scale_learning_rate(seeds["adam"], 10.0),
        "evolved": scale_learning_rate(seeds["sgd"], 0.5),
        "constants_only": scale_learning_rate(seeds["adam"], 20.0),
    }
    comparison = compare_on_held_out(
        rules, problems, steps=6, candidate_names=("evolved", "constants_only"), standardization=standardization
    )
    assert comparison["families"] == families and comparison["steps"] == 6
    assert comparison["problem_families"] == [family for family in families for _ in range(3)]
    assert set(comparison["rules"]) == set(rules)
    sgd_row = comparison["rules"]["sgd"]
    assert set(sgd_row["by_family"]) == set(families)
    assert sgd_row["by_family"]["least_squares"]["problems"] == 3
    assert sgd_row["update_scale"] == 1.0 and sgd_row["complexity"] == 1

    # the table agrees with the per-problem values
    per_problem = comparison["per_problem_log_ratios"]["sgd"]["final_validation_log_ratio"]
    assert len(per_problem) == len(problems)
    assert sgd_row["by_family"]["least_squares"]["mean_final_validation_log_ratio"] == pytest.approx(
        np.mean(per_problem[3:6])
    )
    assert sgd_row["by_family"]["least_squares"]["median_final_validation_log_ratio"] == pytest.approx(
        np.median(per_problem[3:6])
    )
    expected_standardized = np.mean([(np.mean(per_problem[0:3]) + 1.0) / 0.5, (np.mean(per_problem[3:6]) + 1.0) / 2.0])
    assert sgd_row["standardized"]["final_validation_log_ratio"] == pytest.approx(expected_standardized)
    # streaming families have no final training loss, so the standardized value of that field is not defined
    assert math.isnan(sgd_row["standardized"]["final_training_log_ratio"])
    assert math.isnan(sgd_row["by_family"]["teacher_student_streaming"]["mean_final_training_log_ratio"])

    evolved_tests = comparison["tests"]["evolved"]
    assert set(evolved_tests) == set(families) | {STANDARDIZED_GROUP}
    field_tests = evolved_tests["least_squares"]["final_validation_log_ratio"]
    assert set(field_tests) == {"sgd", "adam", "constants_only", "summary"}
    assert field_tests["sgd"]["problems"] == 3
    # the other candidate is tested against but is not one of the baselines of the summary
    assert field_tests["summary"]["baselines"] == 2
    assert field_tests["summary"]["largest_p_over_baselines"] == max(
        field_tests["sgd"]["wilcoxon_two_sided_p"], field_tests["adam"]["wilcoxon_two_sided_p"]
    )
    assert field_tests["summary"]["candidate_mean_is_lower_than_every_baseline"] == (
        field_tests["sgd"]["mean_difference"] < 0 and field_tests["adam"]["mean_difference"] < 0
    )
    # the pooled group holds the problems of the standardized families, each divided by its family's scale
    pooled_tests = evolved_tests[STANDARDIZED_GROUP]["final_validation_log_ratio"]
    assert pooled_tests["sgd"]["problems"] == 6
    evolved_values = comparison["per_problem_log_ratios"]["evolved"]["final_validation_log_ratio"]
    expected_pooled_difference = np.mean(
        [(evolved_values[index] - per_problem[index]) / 0.5 for index in range(3)]
        + [(evolved_values[index] - per_problem[index]) / 2.0 for index in range(3, 6)]
    )
    assert pooled_tests["sgd"]["mean_difference"] == pytest.approx(expected_pooled_difference)
    # no final training loss on streaming problems: that field is not tested there or in the pooled group
    assert "final_training_log_ratio" not in evolved_tests["teacher_student_streaming"]
    assert "final_training_log_ratio" not in evolved_tests[STANDARDIZED_GROUP]
    assert "final_training_log_ratio" in evolved_tests["least_squares"]

    largest_family_size = add_holm_adjustment([comparison])
    assert largest_family_size == 3  # three other rules per candidate, group and score field
    for candidate_tests in comparison["tests"].values():
        for group_tests in candidate_tests.values():
            for tests_of_field in group_tests.values():
                assert tests_of_field["summary"]["holm_family_size"] == 3
                other_tests = [test for other_name, test in tests_of_field.items() if other_name != "summary"]
                assert [test["holm_adjusted_p"] for test in other_tests] == pytest.approx(
                    holm_adjusted_p_values([test["wilcoxon_two_sided_p"] for test in other_tests])
                )


def test_compare_on_held_out_without_standardization_has_no_pooled_group_and_reports_divergence(seeds):
    problems = make_problems(3, random_seed=17, family="least_squares")
    rules = {
        "sgd": seeds["sgd"],
        "diverging": scale_learning_rate(seeds["sgd"], 1.0e12),
        "evolved": scale_learning_rate(seeds["sgd"], 0.5),
    }
    comparison = compare_on_held_out(rules, problems, steps=5)
    assert set(comparison["tests"]["evolved"]) == {"least_squares"}
    assert "standardized" not in comparison["rules"]["sgd"]
    assert comparison["rules"]["diverging"]["diverged_problems"] == 3
    assert comparison["rules"]["diverging"]["by_family"]["least_squares"]["diverged_problems"] == 3
    assert comparison["per_problem_diverged"]["diverging"] == [True, True, True]
    assert comparison["rules"]["sgd"]["diverged_problems"] == 0
    against_diverging = comparison["tests"]["evolved"]["least_squares"]["final_validation_log_ratio"]["diverging"]
    assert against_diverging["candidate_better_on_problems"] == 3


def test_json_ready_writes_missing_values_as_null():
    converted = json_ready(
        {"a": float("nan"), 2: [np.float64(1.5), np.int64(3), float("inf")], "b": (np.bool_(True), "text", None)}
    )
    assert converted == {"a": None, "2": [1.5, 3, None], "b": [True, "text", None]}
    assert json.loads(json.dumps(converted, allow_nan=False)) == converted


# --------------------------------------------------------------------------------------------------
# The whole run
# --------------------------------------------------------------------------------------------------
def test_a_small_run_writes_a_summary_with_the_primary_comparison(monkeypatch, tmp_path):
    arguments = ["evolve_update_rules.py", "--generations", "1", "--steps", "5", "--long-horizon-steps", "8"]
    arguments += ["--meta-train-tasks", "1", "--selection-tasks", "1", "--held-out-tasks", "2", "--retuning-tasks", "1"]
    arguments += ["--hyperparameter-trials", "2", "--held-out-families", "mixture_classification_streaming"]
    arguments += ["--random-seed", "3", "--output-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", arguments)
    evolve_update_rules.main()

    def reject_constant(name):
        raise AssertionError(f"the file holds the non-standard constant {name}")

    summary = json.loads((tmp_path / "summary.json").read_text(), parse_constant=reject_constant)
    assert summary["arguments"]["task_seed"] == 3 and summary["arguments"]["search_seed"] == 3
    assert summary["problem_seeds"] == {
        "meta_train": 1003,
        "selection": 500003,
        "held_out": 2000003,
        "retuning": 3000003,
    }
    assert set(summary["environment"]) >= {"python", "torch", "numpy", "scipy", "neat_python"}
    rule_names = set(summary["rules"])
    assert rule_names == set(SEED_RULES) | {name + "_random_search" for name in SEED_RULES} | {
        "evolved",
        "constants_only",
    }
    primary = summary["primary_endpoint"]
    assert primary == {
        "candidate": "evolved",
        "comparison": "held_out_5_steps",
        "group": STANDARDIZED_GROUP,
        "score_field": "final_validation_log_ratio",
    }
    primary_tests = summary["comparison"][primary["comparison"]]["tests"]["evolved"][primary["group"]][
        primary["score_field"]
    ]
    assert set(primary_tests) == (rule_names - {"evolved"}) | {"summary"}
    assert primary_tests["summary"]["baselines"] == 20 and primary_tests["summary"]["holm_family_size"] == 21
    assert primary_tests["sgd"]["problems"] == 4  # two held-out problems in each of the two training families
    assert "holm_adjusted_p" in primary_tests["sgd"]
    assert set(summary["comparison"]) == {"held_out_5_steps", "held_out_8_steps"}
    assert set(summary["comparison_update_scale_retuned"]) == {"mixture_classification_streaming"}
    assert set(summary["update_scale_retuning"]["mixture_classification_streaming"]) == rule_names
    assert summary["evolutions"]["evolved"]["genomes_evaluated"] == 60
    assert set(summary["selection"]) == rule_names
    with gzip.open(tmp_path / "per_problem_log_ratios.json.gz", "rt") as handle:
        per_problem = json.load(handle, parse_constant=reject_constant)
    as_selected = per_problem["as_selected"]["held_out_5_steps"]
    assert len(as_selected["problem_families"]) == 6
    assert set(as_selected["per_problem_log_ratios"]) == rule_names
    assert len(as_selected["per_problem_log_ratios"]["evolved"]["final_validation_log_ratio"]) == 6
    assert (tmp_path / "best_genome.pkl").exists() and (tmp_path / "best_genome_constants_only.pkl").exists()


def test_a_run_refuses_a_family_that_is_both_trained_on_and_held_out(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        ["evolve_update_rules.py", "--held-out-families", "least_squares", "--output-dir", str(tmp_path)],
    )
    with pytest.raises(SystemExit):
        evolve_update_rules.main()
    assert "both training and held-out" in capsys.readouterr().err
    # a task seed this large would give the meta-training problems the seeds of the selection problems
    monkeypatch.setattr(sys, "argv", ["evolve_update_rules.py", "--task-seed", "499000", "--output-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        evolve_update_rules.main()
    assert "--task-seed" in capsys.readouterr().err
