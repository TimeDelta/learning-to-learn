"""Problem families: how the problems are drawn and what their stored parameters say about them."""

import math
import random

import numpy as np
import pytest
import scipy.special
import scipy.stats
import torch

import evolve_update_rules
from update_rule_problems import (
    FAMILY_SEED_OFFSETS,
    PROBLEM_FAMILIES,
    STREAMING_POOL_STEPS,
    EvaluationProblem,
    make_problem_suite,
    make_problems,
    steps_without_sample_reuse,
)

STREAMING_FAMILIES = ["noisy_regression_streaming", "teacher_student_streaming", "mixture_classification_streaming"]


def _tensors_of(problem):
    return [
        problem.train_inputs,
        problem.train_targets,
        problem.validation_inputs,
        problem.validation_targets,
        problem.initial_flat_parameters,
    ]


def _draw_after_seeding_the_global_generators_with(global_seed, family):
    random.seed(global_seed)
    np.random.seed(global_seed)
    torch.manual_seed(global_seed)
    return make_problems(2, random_seed=21, family=family)


@pytest.mark.parametrize("family", sorted(PROBLEM_FAMILIES))
def test_a_problem_set_depends_on_its_seed_alone(family):
    first = _draw_after_seeding_the_global_generators_with(1, family)
    second = _draw_after_seeding_the_global_generators_with(2, family)
    for first_problem, second_problem in zip(first, second):
        for first_tensor, second_tensor in zip(_tensors_of(first_problem), _tensors_of(second_problem)):
            assert torch.equal(first_tensor, second_tensor)


def test_a_problem_set_does_not_depend_on_the_thread_count_of_the_caller():
    previous_thread_count = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        drawn_with_one_thread = make_problem_suite(sorted(PROBLEM_FAMILIES), 2, random_seed=1003)
        torch.set_num_threads(4)
        drawn_with_four_threads = make_problem_suite(sorted(PROBLEM_FAMILIES), 2, random_seed=1003)
        assert torch.get_num_threads() == 4  # the caller's setting is restored
    finally:
        torch.set_num_threads(previous_thread_count)
    for first_problem, second_problem in zip(drawn_with_one_thread, drawn_with_four_threads):
        for first_tensor, second_tensor in zip(_tensors_of(first_problem), _tensors_of(second_problem)):
            assert torch.equal(first_tensor, second_tensor), first_problem.family


@pytest.mark.parametrize("family", STREAMING_FAMILIES)
def test_no_validation_sample_is_in_the_training_pool(family):
    for problem in make_problems(2, random_seed=17, family=family):
        pool_rows = {tuple(row) for row in problem.train_inputs.tolist()}
        assert not any(tuple(row) in pool_rows for row in problem.validation_inputs.tolist())


def test_teacher_student_targets_are_the_standardized_outputs_of_the_teacher():
    for problem in make_problems(3, random_seed=16, family="teacher_student_streaming"):
        teacher = problem.generating_parameters["teacher"]
        mean = problem.generating_parameters["target_mean"]
        standard_deviation = problem.generating_parameters["target_standard_deviation"]
        with torch.no_grad():
            for inputs, targets in (
                (problem.train_inputs, problem.train_targets),
                (problem.validation_inputs, problem.validation_targets),
            ):
                assert torch.allclose((teacher(inputs) - mean) / standard_deviation, targets, rtol=1e-5, atol=1e-6)


def test_the_bayes_cross_entropy_of_a_mixture_is_that_of_the_true_class_posterior():
    for problem in make_problems(4, random_seed=15, family="mixture_classification_streaming"):
        class_means = problem.generating_parameters["class_means"]
        class_standard_deviations = problem.generating_parameters["class_standard_deviations"]
        # The validation inputs are stored in single precision; the stored value was computed before rounding.
        inputs = problem.validation_inputs.double().numpy()
        labels = problem.validation_targets.numpy()
        log_densities = np.stack(
            [
                scipy.stats.norm.logpdf(
                    inputs, loc=class_means[class_index], scale=class_standard_deviations[class_index]
                ).sum(axis=1)
                for class_index in range(len(class_means))
            ],
            axis=1,
        )
        # The classes are equally likely, so the posterior is the normalized density.
        log_posteriors = log_densities - scipy.special.logsumexp(log_densities, axis=1, keepdims=True)
        expected_cross_entropy = float(-log_posteriors[np.arange(len(labels)), labels].mean())
        assert problem.details["bayes_cross_entropy"] == pytest.approx(expected_cross_entropy, rel=1e-5)
        expected_error_rate = float((log_posteriors.argmax(axis=1) != labels).mean())
        assert problem.details["bayes_error_rate"] == pytest.approx(expected_error_rate, abs=2.0 / len(labels))


def test_least_squares_training_inputs_have_the_stated_second_moment_and_curvature():
    for problem in make_problems(6, random_seed=14, family="least_squares"):
        second_moment = problem.generating_parameters["second_moment"]
        optimum = problem.generating_parameters["optimum"]
        train_inputs = problem.train_inputs.double().numpy()
        sample_count, dimension = train_inputs.shape
        eigenvalues, eigenvectors = np.linalg.eigh(second_moment)
        assert eigenvalues[-1] == pytest.approx(problem.details["largest_eigenvalue"], rel=1e-9)
        assert eigenvalues[-1] / eigenvalues[0] == pytest.approx(problem.details["condition_number"], rel=1e-9)
        # Whitened by H^(-1/2), the inputs are standard normal: their second moment is the identity up to
        # sampling error, about sqrt(2 / n) on the diagonal and sqrt(1 / n) off it.
        whitening = eigenvectors @ np.diag(eigenvalues**-0.5) @ eigenvectors.T
        whitened = train_inputs @ whitening
        whitened_second_moment = whitened.T @ whitened / sample_count
        assert np.abs(whitened_second_moment - np.eye(dimension)).max() < 6.0 * math.sqrt(2.0 / sample_count)
        assert abs(np.trace(whitened_second_moment) / dimension - 1.0) < 6.0 * math.sqrt(
            2.0 / (sample_count * dimension)
        )
        np.testing.assert_allclose(
            problem.train_targets.double().numpy()[:, 0], train_inputs @ optimum, rtol=1e-4, atol=1e-4
        )
        # The Hessian of the training loss is 2 X^T X / n.
        training_loss_eigenvalues = np.linalg.eigvalsh(2.0 * train_inputs.T @ train_inputs / sample_count)
        assert problem.details["training_loss_largest_hessian_eigenvalue"] == pytest.approx(
            training_loss_eigenvalues[-1], rel=1e-4
        )
        assert problem.details["training_loss_condition_number"] == pytest.approx(
            training_loss_eigenvalues[-1] / training_loss_eigenvalues[0], rel=1e-3
        )
        hessian_of_the_training_loss = torch.autograd.functional.hessian(
            lambda weights: problem.loss(weights, problem.train_inputs, problem.train_targets),
            problem.initial_flat_parameters,
        )
        assert float(torch.linalg.eigvalsh(hessian_of_the_training_loss.double())[-1]) == pytest.approx(
            problem.details["training_loss_largest_hessian_eigenvalue"], rel=1e-4
        )


def test_the_seed_ranges_of_all_problem_sets_and_families_are_disjoint():
    """Set s and family f draw from base_s + task_seed + FAMILY_SEED_OFFSETS[f] for task seeds in
    [0, TASK_SEED_UPPER_BOUND), that is up to LARGEST_TASK_SEED; no two (set, family) pairs may share a seed."""
    set_bases = [
        evolve_update_rules.META_TRAIN_SEED_BASE,
        evolve_update_rules.SELECTION_SEED_BASE,
        evolve_update_rules.HELD_OUT_SEED_BASE,
        evolve_update_rules.RETUNING_SEED_BASE,
    ]
    ranges = sorted(
        (set_base + offset, set_base + offset + evolve_update_rules.TASK_SEED_UPPER_BOUND)
        for set_base in set_bases
        for offset in FAMILY_SEED_OFFSETS.values()
    )
    assert len(ranges) == len(set_bases) * len(PROBLEM_FAMILIES)
    for (_, first_end), (second_start, _) in zip(ranges, ranges[1:]):
        assert first_end <= second_start


def test_a_family_named_twice_is_an_error():
    with pytest.raises(ValueError, match="more than once"):
        make_problem_suite(["least_squares", "teacher_student_streaming", "least_squares"], 1, random_seed=0)


def test_a_problem_whose_initial_loss_is_not_positive_is_an_error():
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    inputs = torch.ones(4, 1)
    with pytest.raises(ValueError, match="positive"):
        EvaluationProblem(
            train_inputs=inputs,
            train_targets=torch.zeros(4, 1),  # the zero model fits these exactly
            validation_inputs=inputs,
            validation_targets=torch.zeros(4, 1),
            initial_parameters={name: value.detach().clone() for name, value in model.named_parameters()},
            model=model,
            family="least_squares",
        )


def test_steps_without_sample_reuse_is_set_by_the_streaming_problems_of_a_list():
    streaming = make_problems(1, random_seed=8, family="teacher_student_streaming")
    full_batch = make_problems(1, random_seed=8, family="least_squares")
    assert steps_without_sample_reuse(streaming + full_batch) == STREAMING_POOL_STEPS
    assert steps_without_sample_reuse(full_batch) is None
