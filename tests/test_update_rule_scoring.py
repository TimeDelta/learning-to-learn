"""Scoring a rule: validity, divergence, the horizon, the score cache, the run counter and standardization."""

import copy
import math
import random
import warnings

import numpy as np
import pytest
import torch
from update_rule_test_helpers import connect, empty_rule, load_update_rule_config, run_rule, set_node

import update_rule_evaluation
from update_rule_evaluation import (
    LOG_RATIO_CAP,
    SCORE_FIELDS,
    SMALLEST_STANDARDIZATION_SCALE,
    FamilyStandardization,
    ProblemOutcome,
    RuleEvaluator,
    mean_of_defined,
    rule_content_key,
    run_rule_on_problem,
    score_rule,
)
from update_rule_graph import (
    OUTPUT_KEY_BY_NAME,
    UpdateRuleGenome,
    UpdateRuleOptimizer,
    build_seed_genomes,
    scale_learning_rate,
    scale_update,
)
from update_rule_problems import STREAMING_POOL_STEPS, EvaluationProblem, make_problem_suite, make_problems

UPDATE_KEY = OUTPUT_KEY_BY_NAME["parameter_update"]


@pytest.fixture(scope="module")
def neat_config():
    return load_update_rule_config()


@pytest.fixture()
def seeds(neat_config):
    return build_seed_genomes(neat_config.genome_config)


def _one_weight_least_squares(curvature):
    """Loss curvature * (w - 1) ** 2 for one weight w that starts at 0, on the training and validation data alike.

    Gradient descent with learning rate lr multiplies w - 1 by 1 - 2 lr curvature at every step.
    """
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    inputs = torch.full((4, 1), math.sqrt(curvature))
    return EvaluationProblem(
        train_inputs=inputs,
        train_targets=inputs.clone(),
        validation_inputs=inputs,
        validation_targets=inputs.clone(),
        initial_parameters={name: value.detach().clone() for name, value in model.named_parameters()},
        model=model,
        family="least_squares",
    )


# --------------------------------------------------------------------------------------------------
# Validity (decision D6)
# --------------------------------------------------------------------------------------------------
def test_a_rule_that_ends_one_problem_above_its_initial_loss_is_not_valid(neat_config):
    """sgd with learning rate 0.4 multiplies the loss by 0.04 per step on curvature 1 and by 1.96 per step on
    curvature 3: after 3 steps the second is far from the divergence cap and the family mean still falls."""
    sgd = build_seed_genomes(neat_config.genome_config, learning_rates={"sgd": 0.4})["sgd"]
    converging = [_one_weight_least_squares(1.0) for _ in range(3)]
    growing = _one_weight_least_squares(3.0)
    score = score_rule(sgd, neat_config.genome_config, converging + [growing], steps=3)
    assert score.per_problem_final_validation_log_ratio[:3] == pytest.approx([3 * math.log(0.04)] * 3, rel=1e-4)
    assert score.per_problem_final_validation_log_ratio[3] == pytest.approx(3 * math.log(1.96), rel=1e-4)
    assert score.per_problem_diverged == [False] * 4
    assert score.family_means["least_squares"]["final_validation_log_ratio"] < 0.0
    assert not score.valid
    assert score_rule(sgd, neat_config.genome_config, converging, steps=3).valid


@pytest.mark.parametrize("final_log_ratio_of_one_problem, expected_validity", [(0.0, True), (1e-9, False)])
def test_a_problem_that_ends_exactly_at_its_initial_loss_leaves_a_rule_valid_and_one_just_above_it_does_not(
    monkeypatch, seeds, neat_config, final_log_ratio_of_one_problem, expected_validity
):
    problems = make_problem_suite(["least_squares", "mixture_classification_streaming"], 2, random_seed=5)
    final_log_ratios = [-0.5, final_log_ratio_of_one_problem, -0.3, -0.4]  # the family means stay below zero
    outcome_by_problem = {
        id(problem): ProblemOutcome(final_log_ratio, -0.2, -0.2, -0.2)
        for problem, final_log_ratio in zip(problems, final_log_ratios)
    }
    monkeypatch.setattr(
        update_rule_evaluation, "run_rule_on_problem", lambda optimizer, problem, steps: outcome_by_problem[id(problem)]
    )
    score = score_rule(seeds["sgd"], neat_config.genome_config, problems, steps=4)
    assert score.per_problem_final_validation_log_ratio == final_log_ratios
    assert all(means["final_validation_log_ratio"] < 0.0 for means in score.family_means.values())
    assert score.valid is expected_validity


def test_a_rule_that_changes_no_parameter_is_not_valid(seeds, neat_config):
    frozen = copy.deepcopy(seeds["sgd"])
    frozen.connections[(-1, UPDATE_KEY)].weight = 0.0
    score = score_rule(frozen, neat_config.genome_config, make_problems(2, random_seed=3, family="least_squares"), 4)
    assert score.per_problem_final_validation_log_ratio == [0.0, 0.0]
    assert not score.valid


# --------------------------------------------------------------------------------------------------
# Divergence
# --------------------------------------------------------------------------------------------------
def test_a_run_that_diverges_on_a_streaming_problem_has_no_final_training_value(seeds, neat_config):
    """sgd at ten times its learning rate on this teacher-student problem: the validation loss stays finite and
    ends more than 1000 times above the initial one."""
    problem = make_problems(1, random_seed=31, family="teacher_student_streaming")[0]
    recorded_validation_losses = []
    measure_validation_loss = problem.validation_loss

    def recording_validation_loss(flat_parameters):
        recorded_validation_losses.append(measure_validation_loss(flat_parameters))
        return recorded_validation_losses[-1]

    problem.validation_loss = recording_validation_loss
    optimizer = UpdateRuleOptimizer(scale_learning_rate(seeds["sgd"], 10.0), neat_config.genome_config)
    outcome = run_rule_on_problem(optimizer, problem, steps=10)
    assert all(math.isfinite(loss) for loss in recorded_validation_losses)
    assert recorded_validation_losses[-1] >= 1000.0 * recorded_validation_losses[0]
    assert outcome.diverged
    assert outcome.final_validation_log_ratio == outcome.training_area_log_ratio == LOG_RATIO_CAP
    assert outcome.validation_area_log_ratio == LOG_RATIO_CAP
    assert math.isnan(outcome.final_training_log_ratio)


def test_a_parameter_that_stops_being_finite_ends_the_run_as_diverged(neat_config):
    """An update of exp(100), which is infinite in single precision, makes every parameter infinite while the
    loss before the step is finite."""
    rule = empty_rule()
    set_node(rule, UPDATE_KEY, activation="exp", bias=100.0)
    optimizer = UpdateRuleOptimizer(rule, neat_config.genome_config)
    full_batch_problem = make_problems(1, random_seed=3, family="least_squares")[0]
    outcome = run_rule_on_problem(optimizer, full_batch_problem, steps=1)
    assert outcome.diverged
    assert [getattr(outcome, field_name) for field_name in SCORE_FIELDS] == [LOG_RATIO_CAP] * 4


# --------------------------------------------------------------------------------------------------
# Arguments of scoring
# --------------------------------------------------------------------------------------------------
def test_a_horizon_beyond_the_pool_of_a_streaming_problem_is_refused(seeds, neat_config):
    streaming = make_problems(1, random_seed=8, family="teacher_student_streaming")
    with pytest.raises(ValueError, match="twice"):
        score_rule(seeds["sgd"], neat_config.genome_config, streaming, steps=STREAMING_POOL_STEPS + 1)
    with pytest.raises(ValueError, match="twice"):
        RuleEvaluator(streaming, steps=STREAMING_POOL_STEPS + 1)
    RuleEvaluator(streaming, steps=STREAMING_POOL_STEPS).close()
    full_batch = make_problems(1, random_seed=8, family="least_squares")
    RuleEvaluator(full_batch, steps=STREAMING_POOL_STEPS + 1).close()  # a full-batch problem has no pool


def test_scoring_needs_problems_and_at_least_one_step(seeds, neat_config):
    problems = make_problems(1, random_seed=8, family="least_squares")
    with pytest.raises(ValueError, match="empty"):
        score_rule(seeds["sgd"], neat_config.genome_config, [], steps=3)
    with pytest.raises(ValueError, match="at least 1 step"):
        score_rule(seeds["sgd"], neat_config.genome_config, problems, steps=0)
    with pytest.raises(ValueError, match="empty"):
        RuleEvaluator([], steps=3)


def test_the_mean_of_defined_values_skips_nan():
    assert mean_of_defined([float("nan"), 1.0, 3.0]) == 2.0
    assert math.isnan(mean_of_defined([float("nan")]))


# --------------------------------------------------------------------------------------------------
# The score cache and the run counter (decision D7)
# --------------------------------------------------------------------------------------------------
def _momentum_with_a_dead_accumulator(momentum):
    """momentum plus next_state_2 = gradient ** 2, which no live node reads."""
    extended = copy.deepcopy(momentum)
    set_node(extended, 900, activation="square")
    connect(extended, "gradient", 900, 1.0)
    connect(extended, 900, "next_state_2", 1.0)
    return extended


def _velocity_key(momentum):
    return next(node_key for node_key in momentum.nodes if node_key not in OUTPUT_KEY_BY_NAME.values())


def _change_one_part(momentum, part):
    changed = copy.deepcopy(momentum)
    velocity = changed.nodes[_velocity_key(momentum)]
    if part == "bias":
        velocity.bias += 0.125
    elif part == "response":
        velocity.response = 2.0
    elif part == "activation":
        velocity.activation = "tanh"
    elif part == "aggregation":
        velocity.aggregation = "max"
    elif part == "weight":
        connection = next(iter(changed.connections.values()))
        connection.weight *= 1.5
    elif part == "update_scale":
        changed = scale_update(changed, 1.5)
    return changed


@pytest.mark.parametrize("part", ["bias", "response", "activation", "aggregation", "weight", "update_scale"])
def test_rule_content_key_separates_rules_that_differ_in_one_part_that_the_interpreter_reads(part, seeds):
    assert rule_content_key(_change_one_part(seeds["momentum"], part)) != rule_content_key(seeds["momentum"])


def test_rule_content_key_ignores_what_the_interpreter_does_not_read(seeds):
    momentum = seeds["momentum"]
    with_a_disabled_connection = copy.deepcopy(momentum)
    connect(with_a_disabled_connection, "parameter", "parameter_update", 0.3, enabled=False)
    with_another_genome_key = copy.deepcopy(momentum)
    with_another_genome_key.key = 4321
    for variant in (with_a_disabled_connection, _momentum_with_a_dead_accumulator(momentum), with_another_genome_key):
        assert rule_content_key(variant) == rule_content_key(momentum)


def _gene_values(genome):
    """Every value of a genome that a mutation can change, in its live part or not."""
    return (
        {key: (connection.weight, connection.enabled) for key, connection in genome.connections.items()},
        {key: (node.bias, node.response, node.activation, node.aggregation) for key, node in genome.nodes.items()},
    )


def test_mutated_rules_with_equal_content_keys_take_equal_steps(seeds, neat_config):
    random.seed(12)
    torch.manual_seed(0)
    initial_values = [torch.randn(3, 2, dtype=torch.float64), torch.randn(4, dtype=torch.float64)]
    rules_by_key = {}
    parent = _momentum_with_a_dead_accumulator(seeds["momentum"])
    for _ in range(300):
        child = copy.deepcopy(parent)
        child.mutate(neat_config.genome_config)
        rules_by_key.setdefault(rule_content_key(child), []).append(child)
    groups_of_different_genomes = [
        group
        for group in rules_by_key.values()
        if any(_gene_values(member) != _gene_values(group[0]) for member in group[1:])
    ]
    assert groups_of_different_genomes  # changes in the dead part leave the key alone
    for group in groups_of_different_genomes:
        reference_steps = run_rule(group[0], neat_config.genome_config, initial_values, 6)
        for member in group[1:]:
            for reference_step, member_step in zip(
                reference_steps, run_rule(member, neat_config.genome_config, initial_values, 6)
            ):
                for reference_value, member_value in zip(reference_step, member_step):
                    assert torch.equal(reference_value, member_value)


def test_rules_run_counts_the_rules_run_and_not_the_genomes_given(seeds):
    problems = make_problem_suite(["teacher_student_streaming", "least_squares"], 1, random_seed=4)
    without_update_node = UpdateRuleGenome(99)  # cannot be run: it is scored as not valid and counted
    genomes = [seeds["sgd"], seeds["momentum"], copy.deepcopy(seeds["sgd"]), without_update_node]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with RuleEvaluator(problems, steps=5, worker_count=2) as evaluator:
            scores = evaluator.score_many(genomes)
            assert evaluator.rules_run == 3
            evaluator.score_many(genomes + [_momentum_with_a_dead_accumulator(seeds["momentum"])])
            assert evaluator.rules_run == 3
            evaluator.score(seeds["adam"])
            assert evaluator.rules_run == 4
    assert scores[0] is scores[2]
    assert not scores[3].valid


# --------------------------------------------------------------------------------------------------
# Standardization across families
# --------------------------------------------------------------------------------------------------
def test_standardized_value_reads_the_requested_field_of_a_real_score(seeds, neat_config):
    """Two full-batch families, on which all four fields are defined and differ."""
    families = ["least_squares", "noisy_regression_full_batch"]
    problems = make_problem_suite(families, 2, random_seed=9)
    score = score_rule(seeds["momentum"], neat_config.genome_config, problems, steps=6)
    center = {family: {field: 0.1 * index for index, field in enumerate(SCORE_FIELDS)} for family in families}
    scale = {family: {field: 0.5 + index for index, field in enumerate(SCORE_FIELDS)} for family in families}
    standardization = FamilyStandardization(center=center, scale=scale)
    standardized_values = []
    for field_name in SCORE_FIELDS:
        expected = np.mean(
            [
                (score.family_means[family][field_name] - center[family][field_name]) / scale[family][field_name]
                for family in families
            ]
        )
        standardized_values.append(standardization.standardized_value(score, field_name))
        assert standardized_values[-1] == pytest.approx(expected)
    assert len(set(standardized_values)) == len(SCORE_FIELDS)


@pytest.mark.parametrize("scale_of_one_field", [0.0, 1e-9, SMALLEST_STANDARDIZATION_SCALE * (1.0 - 1e-12), -1.0])
def test_family_standardization_refuses_a_scale_at_which_the_seeds_tie(scale_of_one_field):
    center = {"least_squares": {field_name: -1.0 for field_name in SCORE_FIELDS}}
    scale = {"least_squares": {field_name: 1.0 for field_name in SCORE_FIELDS}}
    scale["least_squares"]["training_area_log_ratio"] = scale_of_one_field
    with pytest.raises(ValueError, match="tie"):
        FamilyStandardization(center=center, scale=scale)


def test_family_standardization_accepts_the_smallest_scale():
    center = {"least_squares": {field_name: -1.0 for field_name in SCORE_FIELDS}}
    scale = {"least_squares": {field_name: 1.0 for field_name in SCORE_FIELDS}}
    scale["least_squares"]["training_area_log_ratio"] = SMALLEST_STANDARDIZATION_SCALE
    assert SMALLEST_STANDARDIZATION_SCALE == 1e-6
    standardization = FamilyStandardization(center=center, scale=scale)
    assert standardization.standardized_family_value(-0.5, "least_squares", "training_area_log_ratio") == (
        pytest.approx(0.5e6)
    )


def test_family_standardization_gives_nan_where_a_field_is_not_defined(seeds, neat_config):
    problems = make_problems(1, random_seed=8, family="teacher_student_streaming")
    score = score_rule(seeds["sgd"], neat_config.genome_config, problems, steps=4)
    defined = {field_name: 1.0 for field_name in SCORE_FIELDS}
    center = {"teacher_student_streaming": {**defined, "final_training_log_ratio": float("nan")}}
    scale = {"teacher_student_streaming": {**defined, "final_training_log_ratio": float("nan")}}
    standardization = FamilyStandardization(center=center, scale=scale)
    assert math.isnan(standardization.standardized_value(score, "final_training_log_ratio"))
    assert math.isnan(
        standardization.standardized_family_value(-0.5, "teacher_student_streaming", "final_training_log_ratio")
    )
    per_problem = standardization.standardized_per_problem_values(score, problems, "final_training_log_ratio")
    assert len(per_problem) == 1 and math.isnan(per_problem[0])
    assert math.isfinite(standardization.standardized_value(score, "training_area_log_ratio"))
