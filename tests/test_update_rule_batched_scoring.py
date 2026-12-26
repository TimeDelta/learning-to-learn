"""The batched scoring path (update_rule_evaluation.run_rule_on_problems) against the reference
(run_rule_on_problem): equal outcomes and validity, also where the validation checkpoints are not every step, a
diverged problem that leaves the others alone, a parameter that is not finite while the loss stays finite, rules
with scalar inputs only, the optimizer reset, the two cases trained one problem after another, the choice of path,
the worker pool and the timing script (scripts/time_rule_evaluation.py)."""

import copy
import json
import math
import random
from typing import Dict, List, Sequence

import numpy as np
import pytest
import torch
from conftest import load_script
from update_rule_test_helpers import WORKER_STATE_NAMES, connect, empty_rule, load_update_rule_config, set_node

import evolve_update_rules
import update_rule_evaluation
from update_rule_evaluation import (
    DEFAULT_SCORING_PATH,
    INVALID_SCORE,
    LOG_RATIO_CAP,
    SCORE_FIELDS,
    SCORING_PATHS,
    RuleEvaluator,
    RuleScore,
    capped_log_ratio,
    check_scoring_arguments,
    run_rule_on_problem,
    run_rule_on_problems,
    score_rule,
    validation_checkpoint_steps,
)
from update_rule_graph import (
    INPUT_KEY_BY_NAME,
    OUTPUT_KEY_BY_NAME,
    UpdateRuleOptimizer,
    build_seed_genomes,
    scale_learning_rate,
)
from update_rule_problems import PROBLEM_FAMILIES, EvaluationProblem, make_problem_suite

time_rule_evaluation = load_script("time_rule_evaluation")

# The corpus on which both paths are compared: two problems of every family, drawn from this seed (on these
# problems some seed rules are valid and some are not), trained for this many steps.
CORPUS_SUITE_SEED = 0
CORPUS_PROBLEMS_PER_FAMILY = 2
CORPUS_STEPS = 10
# validation_checkpoint_steps makes every step a checkpoint at CORPUS_STEPS steps and every third step at this
# many steps
STEPS_WITH_CHECKPOINTS_APART = 30
CHILDREN_PER_SEED = 5
CHILDREN_RANDOM_SEED = 20_261_225
LARGEST_MUTATION_COUNT_OF_A_CHILD = 5
# tolerances of the comparison of a log ratio between the paths
RELATIVE_TOLERANCE = 1e-6
ABSOLUTE_TOLERANCE = 1e-9
# keys of the hidden nodes of the rules built here
FIRST_HIDDEN_NODE_KEY = 10


@pytest.fixture(scope="module")
def genome_config():
    return load_update_rule_config().genome_config


@pytest.fixture(scope="module")
def corpus_problems() -> List[EvaluationProblem]:
    return build_corpus_problems()


def build_corpus_problems() -> List[EvaluationProblem]:
    return make_problem_suite(sorted(PROBLEM_FAMILIES), CORPUS_PROBLEMS_PER_FAMILY, CORPUS_SUITE_SEED)


def mutated_children_of_the_seeds(genome_config) -> Dict[str, object]:
    """``CHILDREN_PER_SEED`` children of every seed rule, each mutated 1 to ``LARGEST_MUTATION_COUNT_OF_A_CHILD``
    times; the same children every time (the global random state is restored afterwards)."""
    seeds = build_seed_genomes(genome_config)
    random_state_before = random.getstate()
    random.seed(CHILDREN_RANDOM_SEED)
    try:
        children = {}
        for seed_name, seed_genome in seeds.items():
            for child_index in range(CHILDREN_PER_SEED):
                child = copy.deepcopy(seed_genome)
                for _ in range(random.randint(1, LARGEST_MUTATION_COUNT_OF_A_CHILD)):
                    child.mutate(genome_config)
                children[f"{seed_name}_child_{child_index}"] = child
    finally:
        random.setstate(random_state_before)
    return children


def rule_whose_update_overflows_where_the_gradient_is_large(gradient_scale: float = 30.0):
    """sgd with learning rate 0.01 minus square(square(exp(clamp(gradient_scale * |gradient| - 30)))).

    The second term is below 1e-25 where gradient_scale * |gradient| is below 15 and infinite in float32 where
    it is above 52.2 (exp of the clamped argument, to the fourth power, overflows): such an element of the
    parameters becomes infinite in one step while the loss before that step is finite.
    """
    rule = empty_rule()
    absolute_gradient = set_node(rule, FIRST_HIDDEN_NODE_KEY, activation="abs")
    exponential = set_node(rule, FIRST_HIDDEN_NODE_KEY + 1, activation="exp", bias=-30.0)
    square = set_node(rule, FIRST_HIDDEN_NODE_KEY + 2, activation="square")
    fourth_power = set_node(rule, FIRST_HIDDEN_NODE_KEY + 3, activation="square")
    connect(rule, "gradient", absolute_gradient, 1.0)
    connect(rule, absolute_gradient, exponential, gradient_scale)
    connect(rule, exponential, square, 1.0)
    connect(rule, square, fourth_power, 1.0)
    connect(rule, "gradient", "parameter_update", -0.01)
    connect(rule, fourth_power, "parameter_update", -1.0)
    return rule


def rule_that_moves_every_parameter_far_away_and_back(distance: float = 1e19):
    """parameter_update = distance * (1 - 2 * state_0 + state_1) with next_state_0 = 1 and next_state_1 = state_0:
    the update is +distance in the first step, -distance in the second and 0 afterwards, whatever the gradient.

    After the first step every parameter is about ``distance``, finite, but the loss of most problems is not;
    after the second step every parameter is 0 (the float32 sum lost the initial values), and the loss is
    finite again. Only the rule that a loss that is not finite is divergence makes those problems diverge.
    """
    rule = empty_rule()
    constant_one = set_node(rule, FIRST_HIDDEN_NODE_KEY, activation="identity", bias=1.0)
    connect(rule, constant_one, "next_state_0", 1.0)
    connect(rule, "state_0", "next_state_1", 1.0)
    connect(rule, constant_one, "parameter_update", distance)
    connect(rule, "state_0", "parameter_update", -2.0 * distance)
    connect(rule, "state_1", "parameter_update", distance)
    return rule


def rules_that_diverge_on_some_problems_only(genome_config) -> Dict[str, object]:
    """On the corpus problems: sgd with 10 times its learning rate ends seven problems at the cap; sgd with
    1000 times its learning rate reaches a loss that is not finite on eight problems;
    ``rule_whose_update_overflows_where_the_gradient_is_large`` makes a parameter of one least-squares problem
    infinite in the first step and the loss of the other infinite in the second;
    ``rule_that_moves_every_parameter_far_away_and_back`` makes the loss of every problem but the two
    mixture-classification problems infinite in the second step while every parameter stays finite."""
    sgd = build_seed_genomes(genome_config)["sgd"]
    return {
        "sgd_with_10_times_its_learning_rate": scale_learning_rate(sgd, 10.0),
        "sgd_with_1000_times_its_learning_rate": scale_learning_rate(sgd, 1000.0),
        "update_that_overflows_where_the_gradient_is_large": rule_whose_update_overflows_where_the_gradient_is_large(),
        "update_that_moves_every_parameter_far_away_and_back": rule_that_moves_every_parameter_far_away_and_back(),
    }


def build_scoring_corpus(genome_config) -> Dict[str, object]:
    """Every rule that the agreement tests score: the seed rules, their mutated children and the rules that
    diverge on some problems only."""
    return {
        **build_seed_genomes(genome_config),
        **mutated_children_of_the_seeds(genome_config),
        **rules_that_diverge_on_some_problems_only(genome_config),
    }


def scores_of_both_paths(rule, genome_config, problems: Sequence[EvaluationProblem], steps: int) -> Dict:
    return {
        scoring_path: score_rule(rule, genome_config, problems, steps, scoring_path=scoring_path)
        for scoring_path in SCORING_PATHS
    }


def assert_outcomes_agree(first: RuleScore, second: RuleScore, problem_count: int) -> None:
    """Each per-problem log ratio within the tolerances (NaN where the other is NaN), divergence and validity
    equal."""
    assert first.per_problem_diverged == second.per_problem_diverged
    for field_name in SCORE_FIELDS:
        first_values = getattr(first, f"per_problem_{field_name}")
        second_values = getattr(second, f"per_problem_{field_name}")
        assert len(first_values) == len(second_values) == problem_count, field_name
        np.testing.assert_allclose(
            first_values,
            second_values,
            rtol=RELATIVE_TOLERANCE,
            atol=ABSOLUTE_TOLERANCE,
            equal_nan=True,
            err_msg=field_name,
        )
    assert first.valid == second.valid


def assert_the_paths_agree(rule, genome_config, problems: Sequence[EvaluationProblem], steps: int) -> Dict:
    scores = scores_of_both_paths(rule, genome_config, problems, steps)
    assert_outcomes_agree(scores["batched"], scores["per_problem"], len(problems))
    return scores


def scores_are_identical(first: RuleScore, second: RuleScore) -> bool:
    """Equality of every field, in which NaN equals NaN (a streaming problem has no final training loss)."""
    if first.valid != second.valid or first.per_problem_diverged != second.per_problem_diverged:
        return False
    for field_name in SCORE_FIELDS:
        if not np.array_equal(getattr(first, field_name), getattr(second, field_name), equal_nan=True):
            return False
        if not np.array_equal(
            getattr(first, f"per_problem_{field_name}"), getattr(second, f"per_problem_{field_name}"), equal_nan=True
        ):
            return False
    return first.family_means.keys() == second.family_means.keys() and all(
        np.array_equal(
            [first.family_means[family][field_name] for field_name in SCORE_FIELDS],
            [second.family_means[family][field_name] for field_name in SCORE_FIELDS],
            equal_nan=True,
        )
        for family in first.family_means
    )


# --------------------------------------------------------------------------------------------------
# Both paths give the same outcomes
# --------------------------------------------------------------------------------------------------
def test_both_paths_agree_on_every_seed_rule(genome_config, corpus_problems):
    validity_by_seed = {}
    for seed_name, seed_genome in build_seed_genomes(genome_config).items():
        scores = assert_the_paths_agree(seed_genome, genome_config, corpus_problems, CORPUS_STEPS)
        validity_by_seed[seed_name] = scores["batched"].valid
    # the corpus decides validity both ways, so the comparison of validity is not empty
    assert 0 < sum(validity_by_seed.values()) < len(validity_by_seed), validity_by_seed


def test_both_paths_agree_on_mutated_children_of_the_seeds(genome_config, corpus_problems):
    children = mutated_children_of_the_seeds(genome_config)
    assert len(children) >= 50
    validity_count = 0
    for child in children.values():
        validity_count += assert_the_paths_agree(child, genome_config, corpus_problems, CORPUS_STEPS)["batched"].valid
    assert 0 < validity_count < len(children)


@pytest.mark.parametrize("seed_name", ["adam", "sgd"])
def test_both_paths_agree_where_the_validation_checkpoints_are_not_every_step(
    genome_config, corpus_problems, seed_name
):
    """At CORPUS_STEPS steps every step is a validation checkpoint, so only a step count with checkpoints apart
    shows whether the batched path takes the validation losses after the steps that validation_checkpoint_steps
    names."""
    assert validation_checkpoint_steps(CORPUS_STEPS) == list(range(1, CORPUS_STEPS + 1))
    assert len(validation_checkpoint_steps(STEPS_WITH_CHECKPOINTS_APART)) < STEPS_WITH_CHECKPOINTS_APART
    seed_genome = build_seed_genomes(genome_config)[seed_name]
    assert_the_paths_agree(seed_genome, genome_config, corpus_problems, STEPS_WITH_CHECKPOINTS_APART)


@pytest.mark.parametrize(
    "rule_name",
    [
        "sgd_with_10_times_its_learning_rate",
        "sgd_with_1000_times_its_learning_rate",
        "update_that_overflows_where_the_gradient_is_large",
        "update_that_moves_every_parameter_far_away_and_back",
    ],
)
def test_both_paths_agree_on_a_rule_that_diverges_on_some_problems_only(genome_config, corpus_problems, rule_name):
    rule = rules_that_diverge_on_some_problems_only(genome_config)[rule_name]
    scores = assert_the_paths_agree(rule, genome_config, corpus_problems, CORPUS_STEPS)
    assert 0 < scores["batched"].diverged_problem_count < len(corpus_problems)


def rule_whose_update_reads_only_scalar_inputs_and_a_constant(scalar_inputs: str):
    """A rule whose parameter_update adds 0.002 times a constant node (0.5, a node without inputs) to

    * ``losses_and_step``: -0.001 * tanh(loss - previous_loss + 0.1 * step);
    * ``step``: -0.0001 * step;
    * ``state_written_from_the_loss``: -0.0005 * state_0, with next_state_0 = loss.

    In run_rule_on_problem the loss, the previous loss and the step are 0-dimensional tensors, and so is the
    update of the first two rules and the value written to the state slot by the third; in run_rule_on_problems
    the losses have one value per element.
    """
    rule = empty_rule()
    constant = set_node(rule, FIRST_HIDDEN_NODE_KEY, activation="identity", bias=0.5)
    connect(rule, constant, "parameter_update", 0.002)
    if scalar_inputs == "losses_and_step":
        change_of_the_loss = set_node(rule, FIRST_HIDDEN_NODE_KEY + 1, activation="tanh")
        connect(rule, "loss", change_of_the_loss, 1.0)
        connect(rule, "previous_loss", change_of_the_loss, -1.0)
        connect(rule, "step", change_of_the_loss, 0.1)
        connect(rule, change_of_the_loss, "parameter_update", -0.001)
    elif scalar_inputs == "step":
        connect(rule, "step", "parameter_update", -0.0001)
    else:
        connect(rule, "loss", "next_state_0", 1.0)
        connect(rule, "state_0", "parameter_update", -0.0005)
    return rule


@pytest.mark.parametrize("scalar_inputs", ["losses_and_step", "step", "state_written_from_the_loss"])
def test_both_paths_agree_on_a_rule_whose_update_reads_only_scalar_inputs_and_a_constant(
    genome_config, corpus_problems, scalar_inputs
):
    rule = rule_whose_update_reads_only_scalar_inputs_and_a_constant(scalar_inputs)
    optimizer = UpdateRuleOptimizer(rule, genome_config)
    element_count = 5
    input_values = {
        INPUT_KEY_BY_NAME["gradient"]: torch.ones(element_count),
        INPUT_KEY_BY_NAME["parameter"]: torch.zeros(element_count),
        INPUT_KEY_BY_NAME["loss"]: torch.tensor(1.0),
        INPUT_KEY_BY_NAME["previous_loss"]: torch.tensor(0.5),
        INPUT_KEY_BY_NAME["step"]: torch.tensor(1.0),
        **{INPUT_KEY_BY_NAME[f"state_{slot_index}"]: torch.zeros(element_count) for slot_index in range(3)},
    }
    node_values = optimizer.evaluate_graph(input_values)
    written_output = "next_state_0" if scalar_inputs == "state_written_from_the_loss" else "parameter_update"
    assert node_values[OUTPUT_KEY_BY_NAME[written_output]].dim() == 0
    scores = assert_the_paths_agree(rule, genome_config, corpus_problems, CORPUS_STEPS)
    assert any(value != 0.0 for value in scores["batched"].per_problem_final_validation_log_ratio)


# --------------------------------------------------------------------------------------------------
# A diverged problem leaves the others alone
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("diverging_problems_come_first", [True, False])
def test_a_problem_that_diverges_early_does_not_change_the_outcomes_of_the_others(
    genome_config, corpus_problems, diverging_problems_come_first
):
    """Under ``rule_whose_update_overflows_where_the_gradient_is_large`` one least-squares problem gets an
    infinite parameter in the first step and the other an infinite loss in the second; the problems of the
    other families keep finite parameters. The least-squares problems have a fixed training set, so every
    log ratio of their diverged outcomes is the cap."""
    rule = rule_whose_update_overflows_where_the_gradient_is_large()
    problems = list(corpus_problems) if diverging_problems_come_first else list(reversed(corpus_problems))
    is_diverging = [problem.family == "least_squares" for problem in problems]
    other_problems = [problem for problem, diverges in zip(problems, is_diverging) if not diverges]
    together = score_rule(rule, genome_config, problems, CORPUS_STEPS)
    alone = score_rule(rule, genome_config, other_problems, CORPUS_STEPS)
    assert together.per_problem_diverged == is_diverging
    assert alone.per_problem_diverged == [False] * len(other_problems)
    for field_name in SCORE_FIELDS:
        values_together = getattr(together, f"per_problem_{field_name}")
        np.testing.assert_allclose(
            [value for value, diverges in zip(values_together, is_diverging) if not diverges],
            getattr(alone, f"per_problem_{field_name}"),
            rtol=RELATIVE_TOLERANCE,
            atol=ABSOLUTE_TOLERANCE,
            equal_nan=True,
            err_msg=field_name,
        )
        values_of_the_diverged_problems = [value for value, diverges in zip(values_together, is_diverging) if diverges]
        assert values_of_the_diverged_problems == [LOG_RATIO_CAP] * sum(is_diverging)
    reference = score_rule(rule, genome_config, problems, CORPUS_STEPS, scoring_path="per_problem")
    assert_outcomes_agree(together, reference, len(problems))


# --------------------------------------------------------------------------------------------------
# A parameter that is not finite while the loss stays finite
# --------------------------------------------------------------------------------------------------
class _ModelWhoseWeightsPassThroughTanh(torch.nn.Module):
    """predictions = inputs @ tanh(weight): infinite weights give finite predictions, so the loss stays finite."""

    def __init__(self, input_dimension: int):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.full((input_dimension,), 0.1))

    def forward(self, inputs):
        return (inputs @ torch.tanh(self.weight)).unsqueeze(-1)


def _problem_whose_loss_stays_finite_when_its_parameters_are_infinite(random_seed: int) -> EvaluationProblem:
    generator = torch.Generator().manual_seed(random_seed)
    model = _ModelWhoseWeightsPassThroughTanh(4)
    teacher_weights = torch.tensor([[0.5], [-0.3], [0.2], [0.1]])
    train_inputs = torch.randn(32, 4, generator=generator)
    validation_inputs = torch.randn(64, 4, generator=generator)
    return EvaluationProblem(
        train_inputs=train_inputs,
        train_targets=train_inputs @ teacher_weights,
        validation_inputs=validation_inputs,
        validation_targets=validation_inputs @ teacher_weights,
        initial_parameters={"weight": model.weight.detach().clone()},
        model=model,
        family="least_squares",
    )


def rule_that_makes_every_parameter_infinite_from_step(first_infinite_step: int):
    """sgd with learning rate 0.01 plus square(square(exp(60 * step + 30 - 60 * first_infinite_step))).

    exp limits its argument to [-30, 30]. Before ``first_infinite_step`` the argument is at most -30, and the
    fourth power of exp(-30) is 0 in float32; from ``first_infinite_step`` on it is at least 30, and the fourth
    power of exp(30) is infinite in float32. So every parameter is finite before that step and infinite after it.
    """
    rule = empty_rule()
    exponential = set_node(rule, FIRST_HIDDEN_NODE_KEY, activation="exp", bias=30.0 - 60.0 * first_infinite_step)
    square = set_node(rule, FIRST_HIDDEN_NODE_KEY + 1, activation="square")
    fourth_power = set_node(rule, FIRST_HIDDEN_NODE_KEY + 2, activation="square")
    connect(rule, "step", exponential, 60.0)
    connect(rule, exponential, square, 1.0)
    connect(rule, square, fourth_power, 1.0)
    connect(rule, "gradient", "parameter_update", -0.01)
    connect(rule, fourth_power, "parameter_update", 1.0)
    return rule


@pytest.mark.parametrize(
    "first_infinite_step", [1, CORPUS_STEPS // 2, CORPUS_STEPS], ids=["first_step", "middle_step", "last_step"]
)
def test_a_parameter_that_is_not_finite_diverges_its_problem_while_its_loss_stays_finite(
    genome_config, corpus_problems, first_infinite_step
):
    """At infinite parameters the problem whose predictions pass through tanh has finite losses and a final
    validation log ratio below the cap, so only the rule that a parameter that is not finite after a step is
    divergence makes it diverge. At the last step the parameters become infinite after the last loss on a
    training batch, so only the check of the parameters after that step can find it. The corpus problems in
    the same batch diverge too."""
    problem_whose_loss_stays_finite = _problem_whose_loss_stays_finite_when_its_parameters_are_infinite(random_seed=1)
    infinite_parameters = torch.full_like(problem_whose_loss_stays_finite.initial_flat_parameters, math.inf)
    training_loss_at_infinite_parameters = float(
        problem_whose_loss_stays_finite.loss(
            infinite_parameters,
            problem_whose_loss_stays_finite.train_inputs,
            problem_whose_loss_stays_finite.train_targets,
        )
    )
    assert math.isfinite(training_loss_at_infinite_parameters)
    final_validation_log_ratio_at_infinite_parameters = capped_log_ratio(
        problem_whose_loss_stays_finite.validation_loss(infinite_parameters),
        problem_whose_loss_stays_finite.validation_loss(problem_whose_loss_stays_finite.initial_flat_parameters),
    )
    assert final_validation_log_ratio_at_infinite_parameters < LOG_RATIO_CAP
    rule = rule_that_makes_every_parameter_infinite_from_step(first_infinite_step)
    if first_infinite_step > 1:  # the parameters stay finite in the steps before
        steps_before = first_infinite_step - 1
        optimizer = UpdateRuleOptimizer(rule, genome_config)
        assert not run_rule_on_problem(optimizer, problem_whose_loss_stays_finite, steps_before).diverged
    problems = [problem_whose_loss_stays_finite] + list(corpus_problems)
    scores = assert_the_paths_agree(rule, genome_config, problems, CORPUS_STEPS)
    assert scores["per_problem"].per_problem_diverged == [True] * len(problems)


# --------------------------------------------------------------------------------------------------
# The optimizer state
# --------------------------------------------------------------------------------------------------
def test_the_batched_path_resets_the_optimizer_state_once_before_it_trains(genome_config, corpus_problems):
    """A second run with the same optimizer starts from the empty state and from step 1, as the first did."""
    optimizer = UpdateRuleOptimizer(build_seed_genomes(genome_config)["adam"], genome_config)
    first_outcomes = run_rule_on_problems(optimizer, corpus_problems, CORPUS_STEPS)
    second_outcomes = run_rule_on_problems(optimizer, corpus_problems, CORPUS_STEPS)
    assert optimizer.update_count_by_parameter_name == {update_rule_evaluation.FLAT_PARAMETER_NAME: CORPUS_STEPS}
    reference_outcomes = [run_rule_on_problem(optimizer, problem, CORPUS_STEPS) for problem in corpus_problems]
    for first, second, reference in zip(first_outcomes, second_outcomes, reference_outcomes):
        assert first.diverged == second.diverged == reference.diverged
        for field_name in SCORE_FIELDS:
            np.testing.assert_allclose(
                [getattr(first, field_name), getattr(second, field_name)],
                [getattr(reference, field_name)] * 2,
                rtol=RELATIVE_TOLERANCE,
                atol=ABSOLUTE_TOLERANCE,
                equal_nan=True,
                err_msg=field_name,
            )


# --------------------------------------------------------------------------------------------------
# The two cases that are trained one problem after another
# --------------------------------------------------------------------------------------------------
class _ModelWithoutAGradientForTheProblemParameters(torch.nn.Module):
    """predictions = inputs * (offset + scale) with ``offset`` detached. ``offset`` is the problem's only
    parameter; ``scale`` is not a parameter of the problem, so the loss requires a gradient, but none reaches
    the problem's parameters: their gradient is None, though the loss depends on their values."""

    def __init__(self):
        super().__init__()
        self.offset = torch.nn.Parameter(torch.full((1,), 0.5))
        self.scale = torch.nn.Parameter(torch.ones(()))

    def forward(self, inputs):
        return inputs * (self.offset.detach() + self.scale)


def _problem_whose_parameters_get_no_gradient() -> EvaluationProblem:
    model = _ModelWithoutAGradientForTheProblemParameters()
    inputs = torch.linspace(1.0, 2.0, 8).reshape(8, 1)
    return EvaluationProblem(
        train_inputs=inputs,
        train_targets=2.0 * inputs,
        validation_inputs=inputs,
        validation_targets=2.0 * inputs,
        initial_parameters={"offset": model.offset.detach().clone()},
        model=model,
        family="least_squares",
    )


def _least_squares_problem_in_double_precision(random_seed: int) -> EvaluationProblem:
    generator = torch.Generator().manual_seed(random_seed)
    model = torch.nn.Linear(3, 1).double()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator, dtype=torch.float64))
    inputs = torch.randn(16, 3, generator=generator, dtype=torch.float64)
    targets = inputs @ torch.tensor([[1.0], [-2.0], [0.5]], dtype=torch.float64)
    return EvaluationProblem(
        train_inputs=inputs,
        train_targets=targets,
        validation_inputs=inputs.clone(),
        validation_targets=targets.clone(),
        initial_parameters={name: value.detach().clone() for name, value in model.named_parameters()},
        model=model,
        family="least_squares",
    )


@pytest.mark.parametrize(
    "unusual_problem_builder",
    [_problem_whose_parameters_get_no_gradient, lambda: _least_squares_problem_in_double_precision(5)],
    ids=["a_gradient_is_none", "data_types_differ"],
)
def test_the_batched_path_trains_one_problem_after_another_when_the_problems_do_not_fit_one_concatenation(
    genome_config, corpus_problems, unusual_problem_builder
):
    """A rule that moves parameters without a gradient (the step rule) would move the parameters of the
    problem without a gradient, which run_rule_on_problem leaves alone, if that problem were trained with the
    others."""
    problems = [corpus_problems[0], unusual_problem_builder(), corpus_problems[-1]]
    rules = {
        "adam": build_seed_genomes(genome_config)["adam"],
        "step": rule_whose_update_reads_only_scalar_inputs_and_a_constant("step"),
    }
    for rule_name, rule in rules.items():
        optimizer = UpdateRuleOptimizer(rule, genome_config)
        batched_outcomes = run_rule_on_problems(optimizer, problems, CORPUS_STEPS)
        reference_outcomes = [run_rule_on_problem(optimizer, problem, CORPUS_STEPS) for problem in problems]
        for batched, reference in zip(batched_outcomes, reference_outcomes):
            for field_name in SCORE_FIELDS:
                assert np.array_equal(
                    getattr(batched, field_name), getattr(reference, field_name), equal_nan=True
                ), f"{rule_name}: {field_name}"
            assert batched.diverged == reference.diverged


def test_the_batched_path_trains_problems_in_double_precision_together(genome_config, path_calls):
    problems = [_least_squares_problem_in_double_precision(random_seed) for random_seed in (1, 2, 3)]
    adam = build_seed_genomes(genome_config)["adam"]
    batched_score = score_rule(adam, genome_config, problems, CORPUS_STEPS)
    assert path_calls == {"batched": [len(problems)], "per_problem": []}
    reference_score = score_rule(adam, genome_config, problems, CORPUS_STEPS, scoring_path="per_problem")
    assert_outcomes_agree(batched_score, reference_score, len(problems))
    assert max(batched_score.per_problem_final_validation_log_ratio) < 0.0


# --------------------------------------------------------------------------------------------------
# The choice of path
# --------------------------------------------------------------------------------------------------
@pytest.fixture()
def path_calls(monkeypatch) -> Dict[str, List[int]]:
    """Count the problems passed to run_rule_on_problems and to run_rule_on_problem, which still do their work."""
    calls: Dict[str, List[int]] = {"batched": [], "per_problem": []}
    original_batched = update_rule_evaluation.run_rule_on_problems
    original_per_problem = update_rule_evaluation.run_rule_on_problem

    def recording_batched(optimizer, problems, steps):
        calls["batched"].append(len(problems))
        return original_batched(optimizer, problems, steps)

    def recording_per_problem(optimizer, problem, steps):
        calls["per_problem"].append(1)
        return original_per_problem(optimizer, problem, steps)

    monkeypatch.setattr(update_rule_evaluation, "run_rule_on_problems", recording_batched)
    monkeypatch.setattr(update_rule_evaluation, "run_rule_on_problem", recording_per_problem)
    return calls


def test_score_rule_uses_the_batched_path_unless_it_is_told_otherwise(genome_config, corpus_problems, path_calls):
    assert DEFAULT_SCORING_PATH == "batched" and set(SCORING_PATHS) == {"batched", "per_problem"}
    adam = build_seed_genomes(genome_config)["adam"]
    default_score = score_rule(adam, genome_config, corpus_problems, 3)
    assert path_calls == {"batched": [len(corpus_problems)], "per_problem": []}
    path_calls["batched"].clear()
    per_problem_score = score_rule(adam, genome_config, corpus_problems, 3, scoring_path="per_problem")
    assert path_calls == {"batched": [], "per_problem": [1] * len(corpus_problems)}
    assert_outcomes_agree(default_score, per_problem_score, len(corpus_problems))


@pytest.mark.parametrize("scoring_path", SCORING_PATHS)
def test_a_rule_evaluator_scores_with_its_scoring_path(genome_config, corpus_problems, path_calls, scoring_path):
    problems = corpus_problems[:3]
    rules = list(build_seed_genomes(genome_config).values())[:2]
    with RuleEvaluator(problems, 3, scoring_path=scoring_path) as evaluator:
        assert evaluator.scoring_path == scoring_path
        evaluator.score_many(rules)
    if scoring_path == "batched":
        assert path_calls == {"batched": [len(problems)] * len(rules), "per_problem": []}
    else:
        assert path_calls == {"batched": [], "per_problem": [1] * (len(problems) * len(rules))}


def test_an_unknown_scoring_path_is_refused(genome_config, corpus_problems):
    adam = build_seed_genomes(genome_config)["adam"]
    for call_with_an_unknown_scoring_path in (
        lambda: score_rule(adam, genome_config, corpus_problems, 3, scoring_path="per-problem"),
        lambda: RuleEvaluator(corpus_problems, 3, scoring_path="Batched"),
        lambda: check_scoring_arguments(corpus_problems, 3, "both"),
    ):
        with pytest.raises(ValueError, match="batched, per_problem"):
            call_with_an_unknown_scoring_path()


# --------------------------------------------------------------------------------------------------
# Worker processes
# --------------------------------------------------------------------------------------------------
def test_two_workers_give_the_scores_of_one_on_the_batched_path(genome_config, corpus_problems):
    seeds = build_seed_genomes(genome_config)
    rules = [seeds[name] for name in ("sgd", "adam", "lion")] + list(
        rules_that_diverge_on_some_problems_only(genome_config).values()
    )
    with RuleEvaluator(corpus_problems, CORPUS_STEPS, worker_count=1) as one_worker:
        scores_of_one_worker = one_worker.score_many(rules)
    with RuleEvaluator(corpus_problems, CORPUS_STEPS, worker_count=2) as two_workers:
        assert two_workers.scoring_path == "batched" and two_workers._pool is not None
        scores_of_two_workers = two_workers.score_many(rules)
    assert any(score.diverged_problem_count for score in scores_of_one_worker)
    for score_of_one_worker, score_of_two_workers in zip(scores_of_one_worker, scores_of_two_workers):
        assert scores_are_identical(score_of_one_worker, score_of_two_workers)


def test_a_worker_scores_with_the_scoring_path_of_its_evaluator(
    genome_config, corpus_problems, monkeypatch, path_calls
):
    """The pool's initializer gets the scoring path, and a worker set up with it scores on that path."""
    pool_arguments = {}

    class _PoolThatRunsNothing:
        def __init__(self, processes, initializer, initargs):
            pool_arguments.update(processes=processes, initializer=initializer, initargs=initargs)

        def close(self):
            pass

        def join(self):
            pass

        def terminate(self):
            pass

    class _Context:
        Pool = _PoolThatRunsNothing

    monkeypatch.setattr(update_rule_evaluation.multiprocessing, "get_context", lambda method: _Context())
    problems = corpus_problems[:2]
    with RuleEvaluator(problems, 3, worker_count=2, scoring_path="per_problem"):
        pass
    assert pool_arguments["processes"] == 2
    assert pool_arguments["initializer"] is update_rule_evaluation._initialize_worker
    # The fourth and the fifth arguments are the expected code and the change times of its files, None outside a run.
    assert pool_arguments["initargs"] == (problems, 3, "per_problem", None, None)
    for name in WORKER_STATE_NAMES:
        monkeypatch.setattr(update_rule_evaluation, name, getattr(update_rule_evaluation, name))
    update_rule_evaluation._initialize_worker(*pool_arguments["initargs"])
    update_rule_evaluation._score_in_worker(build_seed_genomes(genome_config)["adam"])
    assert path_calls == {"batched": [], "per_problem": [1, 1]}


# --------------------------------------------------------------------------------------------------
# evolve_update_rules.py
# --------------------------------------------------------------------------------------------------
def test_the_option_of_evolve_update_rules_names_the_scoring_paths():
    parser = evolve_update_rules.build_argument_parser()
    assert parser.parse_args([]).scoring_path == "batched"
    assert parser.parse_args(["--scoring-path", "per_problem"]).scoring_path == "per_problem"
    with pytest.raises(SystemExit):
        parser.parse_args(["--scoring-path", "both"])


def test_the_default_run_records_the_batched_path(small_update_rule_run):
    assert small_update_rule_run.summary["protocol"]["arguments"]["scoring_path"] == "batched"


def test_a_run_scores_every_rule_on_the_scoring_path_it_is_given(tmp_path, monkeypatch):
    from conftest import SMALL_UPDATE_RULE_RUN_ARGUMENTS

    scoring_paths_of_the_evaluators: List[str] = []

    class RecordingRuleEvaluator(RuleEvaluator):
        def __init__(self, *arguments, **keyword_arguments):
            super().__init__(*arguments, **keyword_arguments)
            scoring_paths_of_the_evaluators.append(self.scoring_path)

    monkeypatch.setattr(evolve_update_rules, "RuleEvaluator", RecordingRuleEvaluator)
    monkeypatch.setattr(
        update_rule_evaluation,
        "run_rule_on_problems",
        lambda optimizer, problems, steps: pytest.fail("a rule was scored on the batched path"),
    )
    output_directory = tmp_path / "run"
    summary = evolve_update_rules.main(
        SMALL_UPDATE_RULE_RUN_ARGUMENTS + ["--scoring-path", "per_problem", "--output-dir", str(output_directory)]
    )
    # at least meta-training, selection, the held-out comparisons at both horizons and, for each of the two
    # held-out families, retuning and its long-horizon check
    assert len(scoring_paths_of_the_evaluators) >= 8
    assert set(scoring_paths_of_the_evaluators) == {"per_problem"}
    assert summary["protocol"]["arguments"]["scoring_path"] == "per_problem"
    protocol = json.loads((output_directory / "protocol.json").read_text())
    assert protocol["arguments"]["scoring_path"] == "per_problem"


# --------------------------------------------------------------------------------------------------
# scripts/time_rule_evaluation.py
# --------------------------------------------------------------------------------------------------
# sgd at 10 times its learning rate diverges on two of the four problems that these arguments draw
TIMING_ARGUMENTS_WITH_SOME_DIVERGED_PROBLEMS = ["--rule", "sgd", "--learning-rate-factor", "10", "--problems", "2"]
TIMING_ARGUMENTS_WITH_SOME_DIVERGED_PROBLEMS += ["--steps", "5", "--repeats", "1"]


def test_the_timing_script_prints_the_problems_on_which_the_rule_diverged_on_each_path(monkeypatch, capsys):
    scores_by_path: Dict[str, List[RuleScore]] = {path: [] for path in SCORING_PATHS}
    original_score_rule = time_rule_evaluation.score_rule

    def recording_score_rule(genome, genome_config, problems, steps, scoring_path):
        score = original_score_rule(genome, genome_config, problems, steps, scoring_path=scoring_path)
        scores_by_path[scoring_path].append(score)
        return score

    monkeypatch.setattr(time_rule_evaluation, "score_rule", recording_score_rule)
    result = time_rule_evaluation.main(TIMING_ARGUMENTS_WITH_SOME_DIVERGED_PROBLEMS)
    printed_lines = capsys.readouterr().out.splitlines()
    for path in SCORING_PATHS:
        # the script reports the score of its first call on each path, which is not timed
        per_problem_diverged = scores_by_path[path][0].per_problem_diverged
        problem_count = len(per_problem_diverged)
        diverged_positions = [position for position, diverged in enumerate(per_problem_diverged) if diverged]
        assert 0 < len(diverged_positions) < problem_count
        assert result["diverged_problem_positions_by_path"][path] == diverged_positions
        printed_positions = ", ".join(str(position) for position in diverged_positions)
        expected_line = f"{path:12s} diverged on {len(diverged_positions)} of {problem_count} problems, at positions"
        assert f"{expected_line} {printed_positions}" in printed_lines


def test_the_timing_script_reports_a_path_on_which_score_rule_could_not_run_the_rule(monkeypatch, capsys):
    """score_rule returns INVALID_SCORE, which holds no per-problem value, for a rule that it cannot run; the
    script must not report that as agreement with the other path."""
    per_problem_scores: List[RuleScore] = []
    original_score_rule = time_rule_evaluation.score_rule

    def score_rule_that_cannot_run_the_rule_on_the_batched_path(genome, genome_config, problems, steps, scoring_path):
        if scoring_path == "batched":
            return INVALID_SCORE
        score = original_score_rule(genome, genome_config, problems, steps, scoring_path=scoring_path)
        per_problem_scores.append(score)
        return score

    monkeypatch.setattr(time_rule_evaluation, "score_rule", score_rule_that_cannot_run_the_rule_on_the_batched_path)
    result = time_rule_evaluation.main(TIMING_ARGUMENTS_WITH_SOME_DIVERGED_PROBLEMS)
    printed_lines = capsys.readouterr().out.splitlines()
    assert result["largest_difference_of_a_log_ratio"] == math.inf
    assert result["diverged_problem_positions_by_path"]["batched"] is None
    assert any(line.startswith("batched      could not run the rule") for line in printed_lines)
    largest_difference = time_rule_evaluation.largest_difference_of_the_log_ratios
    assert largest_difference(per_problem_scores[0], INVALID_SCORE) == math.inf
    assert largest_difference(per_problem_scores[0], per_problem_scores[0]) == 0.0
