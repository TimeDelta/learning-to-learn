"""Every seed rule against its reference, compared at every step.

The references are torch.optim for the seven rules it implements and the update equations, written out
below, for sign-SGD, AdaBelief and Lion. Runs use double precision, so the tolerances measure how closely the
graph computes the same arithmetic and not the rounding of single precision.
"""

import math
import random

import numpy as np
import pytest
import scipy.stats
import torch
from update_rule_test_helpers import load_update_rule_config, quadratic_loss, run_rule, run_torch_optimizer

import update_rule_graph
from update_rule_graph import (
    SEED_HYPERPARAMETER_RANGES,
    SEED_RULES,
    UpdateRuleOptimizer,
    build_seed_genomes,
    sample_seed_hyperparameters,
    scale_learning_rate,
)

# The hyperparameters of every seed at its defaults, written out so that a changed default fails a test.
DEFAULT_SETTINGS = {
    "sgd": (0.1, {}),
    "sign_sgd": (0.01, {}),
    "momentum": (0.01, {"momentum": 0.9}),
    "nesterov": (0.01, {"momentum": 0.9}),
    "adagrad": (0.01, {"epsilon": 1e-10}),
    "rmsprop": (0.01, {"decay": 0.99, "epsilon": 1e-8}),
    "adam": (0.001, {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8}),
    "adamw": (0.001, {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "weight_decay": 0.01}),
    "adabelief": (0.001, {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-16}),
    "lion": (0.0001, {"beta1": 0.9, "beta2": 0.99}),
}
RELATIVE_TOLERANCE = 1e-9
ABSOLUTE_TOLERANCE = 1e-12


@pytest.fixture(scope="module")
def neat_config():
    return load_update_rule_config()


def _initial_values():
    generator = torch.Generator().manual_seed(0)
    return [
        torch.randn(3, 2, generator=generator, dtype=torch.float64),
        torch.randn(4, generator=generator, dtype=torch.float64),
    ]


def _scaled_quadratic_loss(loss_scale):
    return lambda parameters: loss_scale * quadratic_loss(parameters)


def run_update_equations(update_function, initial_values, step_count, loss_function=quadratic_loss):
    """Train with ``update_function(state, parameter, gradient, step)``, which returns the new parameter and
    keeps its own state in ``state`` (one dictionary per tensor); return the parameters after every step."""
    values = [value.clone() for value in initial_values]
    states = [{} for _ in values]
    parameters_after_each_step = []
    for step in range(1, step_count + 1):
        leaves = [value.clone().requires_grad_(True) for value in values]
        gradients = torch.autograd.grad(loss_function(leaves), leaves)
        values = [
            update_function(state, leaf.detach(), gradient, step)
            for state, leaf, gradient in zip(states, leaves, gradients)
        ]
        parameters_after_each_step.append([value.clone() for value in values])
    return parameters_after_each_step


def sign_sgd_update(learning_rate):
    def update(state, parameter, gradient, step):
        return parameter - learning_rate * torch.sign(gradient)

    return update


def lion_update(learning_rate, beta1, beta2):
    """Lion without weight decay: the sign of an interpolation of momentum and gradient is the step."""

    def update(state, parameter, gradient, step):
        momentum = state.get("momentum", torch.zeros_like(parameter))
        new_parameter = parameter - learning_rate * torch.sign(beta1 * momentum + (1 - beta1) * gradient)
        state["momentum"] = beta2 * momentum + (1 - beta2) * gradient
        return new_parameter

    return update


def adabelief_update(learning_rate, beta1, beta2, epsilon, epsilon_added_to_the_second_moment=True):
    """Algorithm 2 of the AdaBelief paper (arXiv:2010.07468, section 2.1), in the form the project decided on:

    s_t <- beta_2 s_(t-1) + (1 - beta_2) (g_t - m_t)^2 + epsilon
    theta_t <- theta_(t-1) - alpha m_hat_t / (sqrt(s_hat_t) + epsilon)

    with m_hat_t = m_t / (1 - beta_1^t) and s_hat_t = s_t / (1 - beta_2^t). Without the epsilon in the
    second moment it is the rule the seed computed before.
    """
    inner_epsilon = epsilon if epsilon_added_to_the_second_moment else 0.0

    def update(state, parameter, gradient, step):
        first_moment = beta1 * state.get("first_moment", torch.zeros_like(parameter)) + (1 - beta1) * gradient
        second_moment = (
            beta2 * state.get("second_moment", torch.zeros_like(parameter))
            + (1 - beta2) * (gradient - first_moment) ** 2
            + inner_epsilon
        )
        state["first_moment"], state["second_moment"] = first_moment, second_moment
        first_moment_corrected = first_moment / (1 - beta1**step)
        second_moment_corrected = second_moment / (1 - beta2**step)
        return parameter - learning_rate * first_moment_corrected / (torch.sqrt(second_moment_corrected) + epsilon)

    return update


def reference_run(seed_name, learning_rate, hyperparameters, initial_values, step_count, loss_function=quadratic_loss):
    """The parameters after every step of the reference of ``seed_name``; every hyperparameter must be given."""
    settings = dict(hyperparameters)
    torch_optimizers = {
        "sgd": lambda parameters: torch.optim.SGD(parameters, lr=learning_rate),
        "momentum": lambda parameters: torch.optim.SGD(parameters, lr=learning_rate, momentum=settings["momentum"]),
        "nesterov": lambda parameters: torch.optim.SGD(
            parameters, lr=learning_rate, momentum=settings["momentum"], nesterov=True
        ),
        "adagrad": lambda parameters: torch.optim.Adagrad(parameters, lr=learning_rate, eps=settings["epsilon"]),
        "rmsprop": lambda parameters: torch.optim.RMSprop(
            parameters, lr=learning_rate, alpha=settings["decay"], eps=settings["epsilon"]
        ),
        "adam": lambda parameters: torch.optim.Adam(
            parameters, lr=learning_rate, betas=(settings["beta1"], settings["beta2"]), eps=settings["epsilon"]
        ),
        "adamw": lambda parameters: torch.optim.AdamW(
            parameters,
            lr=learning_rate,
            betas=(settings["beta1"], settings["beta2"]),
            eps=settings["epsilon"],
            weight_decay=settings["weight_decay"],
        ),
    }
    if seed_name in torch_optimizers:
        return run_torch_optimizer(torch_optimizers[seed_name], initial_values, step_count, loss_function)
    update_functions = {
        "sign_sgd": lambda: sign_sgd_update(learning_rate),
        "adabelief": lambda: adabelief_update(learning_rate, settings["beta1"], settings["beta2"], settings["epsilon"]),
        "lion": lambda: lion_update(learning_rate, settings["beta1"], settings["beta2"]),
    }
    return run_update_equations(update_functions[seed_name](), initial_values, step_count, loss_function)


def seed_run(genome, genome_config, initial_values, step_count, loss_function=quadratic_loss):
    return run_rule(genome, genome_config, initial_values, step_count, loss_function)


def assert_runs_agree(expected_run, actual_run, relative_tolerance, absolute_tolerance, description=""):
    """Every tensor after every step agrees; the message names the first step that does not."""
    assert len(expected_run) == len(actual_run)
    for step_index, (expected_step, actual_step) in enumerate(zip(expected_run, actual_run), start=1):
        assert len(expected_step) == len(actual_step)
        for expected_value, actual_value in zip(expected_step, actual_step):
            assert torch.isfinite(actual_value).all(), f"{description}: not finite after step {step_index}"
            largest_difference = float((expected_value - actual_value).abs().max())
            assert torch.allclose(
                expected_value, actual_value, rtol=relative_tolerance, atol=absolute_tolerance
            ), f"{description}: differs by {largest_difference:.3g} after step {step_index}"


def largest_relative_difference(first_run, second_run):
    """Largest |first - second| / max(|first|, 1e-300) over every step, tensor and element."""
    largest = 0.0
    for first_step, second_step in zip(first_run, second_run):
        for first_value, second_value in zip(first_step, second_step):
            relative = (first_value - second_value).abs() / first_value.abs().clamp(min=1e-300)
            largest = max(largest, float(relative.max()))
    return largest


def _seed_with(neat_config, seed_name, learning_rate, hyperparameters):
    return build_seed_genomes(
        neat_config.genome_config,
        learning_rates={seed_name: learning_rate},
        hyperparameters={seed_name: hyperparameters},
    )[seed_name]


@pytest.mark.parametrize("seed_name", sorted(SEED_RULES))
def test_every_seed_at_its_defaults_takes_the_steps_of_its_reference(seed_name, neat_config):
    learning_rate, hyperparameters = DEFAULT_SETTINGS[seed_name]
    assert SEED_RULES[seed_name][1] == learning_rate
    seed = build_seed_genomes(neat_config.genome_config)[seed_name]
    assert seed.hyperparameters == {"learning_rate": learning_rate, **hyperparameters}
    expected = reference_run(seed_name, learning_rate, hyperparameters, _initial_values(), step_count=60)
    actual = seed_run(seed, neat_config.genome_config, _initial_values(), step_count=60)
    assert_runs_agree(expected, actual, RELATIVE_TOLERANCE, ABSOLUTE_TOLERANCE, seed_name)


@pytest.mark.parametrize("factor", [0.3, 3.0])
@pytest.mark.parametrize("seed_name", sorted(SEED_RULES))
def test_a_seed_with_a_scaled_learning_rate_takes_the_steps_of_its_reference(seed_name, factor, neat_config):
    learning_rate, hyperparameters = DEFAULT_SETTINGS[seed_name]
    seed = build_seed_genomes(neat_config.genome_config)[seed_name]
    expected = reference_run(seed_name, learning_rate * factor, hyperparameters, _initial_values(), step_count=60)
    actual = seed_run(scale_learning_rate(seed, factor), neat_config.genome_config, _initial_values(), step_count=60)
    assert_runs_agree(expected, actual, RELATIVE_TOLERANCE, ABSOLUTE_TOLERANCE, f"{seed_name} times {factor}")


# Settings in which epsilon is not negligible: tiny gradients, or a large epsilon with gradients near 1.
SETTINGS_IN_WHICH_EPSILON_MATTERS = {
    "adagrad": [(0.01, {"epsilon": 1e-10}, 1e-18), (0.01, {"epsilon": 1e-2}, 1.0)],
    "rmsprop": [(0.01, {"decay": 0.99, "epsilon": 1e-8}, 1e-16), (0.01, {"decay": 0.99, "epsilon": 1e-2}, 1.0)],
    "adam": [
        (0.001, {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8}, 1e-16),
        (0.01, {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-2}, 1.0),
    ],
    "adamw": [
        (0.001, {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "weight_decay": 0.01}, 1e-16),
        (0.01, {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-2, "weight_decay": 0.01}, 1.0),
    ],
    "adabelief": [
        (0.001, {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-16}, 1e-14),
        (0.01, {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8}, 1e-4),
        (0.01, {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-2}, 1.0),
    ],
}


@pytest.mark.parametrize(
    "seed_name, setting_index",
    [(name, index) for name, settings in SETTINGS_IN_WHICH_EPSILON_MATTERS.items() for index in range(len(settings))],
)
def test_an_adaptive_seed_places_epsilon_as_its_reference_does(seed_name, setting_index, neat_config):
    learning_rate, hyperparameters, loss_scale = SETTINGS_IN_WHICH_EPSILON_MATTERS[seed_name][setting_index]
    loss_function = _scaled_quadratic_loss(loss_scale)
    expected = reference_run(seed_name, learning_rate, hyperparameters, _initial_values(), 40, loss_function)
    without_epsilon = reference_run(
        seed_name, learning_rate, {**hyperparameters, "epsilon": 0.0}, _initial_values(), 40, loss_function
    )
    # epsilon changes the steps of the reference by much more than the tolerance, so a seed that put it
    # elsewhere would fail
    assert largest_relative_difference(expected, without_epsilon) > 1e-3
    genome = _seed_with(neat_config, seed_name, learning_rate, hyperparameters)
    actual = seed_run(genome, neat_config.genome_config, _initial_values(), 40, loss_function)
    assert_runs_agree(expected, actual, RELATIVE_TOLERANCE, ABSOLUTE_TOLERANCE, f"{seed_name} {hyperparameters}")


def test_adabelief_adds_epsilon_to_the_second_moment_at_every_step(neat_config):
    """With zero gradients Algorithm 2 gives s_t = epsilon * (1 - beta_2^t) / (1 - beta_2) and no step."""
    beta2, epsilon = 0.9, 1e-3
    genome = _seed_with(neat_config, "adabelief", 0.1, {"beta1": 0.5, "beta2": beta2, "epsilon": epsilon})
    optimizer = UpdateRuleOptimizer(genome, neat_config.genome_config)
    parameter = torch.ones(2, dtype=torch.float64)
    for step in range(1, 6):
        parameter = optimizer.step(
            torch.tensor(1.0), torch.tensor(1.0), [("weight", parameter)], [torch.zeros(2, dtype=torch.float64)]
        )["weight"]
        second_moment = optimizer.state_by_parameter_name["weight"][1]
        expected_second_moment = epsilon * (1 - beta2**step) / (1 - beta2)
        assert torch.allclose(second_moment, torch.full((2,), expected_second_moment, dtype=torch.float64))
        assert torch.equal(parameter, torch.ones(2, dtype=torch.float64))


def test_lion_stores_its_momentum_with_beta2_and_steps_with_beta1(neat_config):
    """The state is m_t = beta2 * m_(t-1) + (1 - beta2) * g_t, the step -lr * sign(beta1 * m_(t-1) + (1 - beta1) * g_t).

    On smooth problems the sign rarely depends on beta2, so the steps alone would not show which decay the
    stored momentum uses; the gradients here change sign."""
    learning_rate, beta1, beta2 = 0.1, 0.6, 0.95
    genome = _seed_with(neat_config, "lion", learning_rate, {"beta1": beta1, "beta2": beta2})
    optimizer = UpdateRuleOptimizer(genome, neat_config.genome_config)
    parameter = torch.zeros(3, dtype=torch.float64)
    momentum = torch.zeros(3, dtype=torch.float64)
    for step in range(1, 9):
        gradient = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64) * (-1.0) ** step + 0.3
        expected_parameter = parameter - learning_rate * torch.sign(beta1 * momentum + (1.0 - beta1) * gradient)
        momentum = beta2 * momentum + (1.0 - beta2) * gradient
        parameter = optimizer.step(torch.tensor(1.0), torch.tensor(1.0), [("weight", parameter)], [gradient])["weight"]
        assert torch.allclose(optimizer.state_by_parameter_name["weight"][0], momentum, rtol=1e-12, atol=1e-15)
        assert torch.allclose(parameter, expected_parameter, rtol=1e-12, atol=1e-15)


def test_the_adabelief_seed_is_not_the_rule_without_epsilon_in_the_second_moment(neat_config):
    """The reference of the earlier seed differs from Algorithm 2 where the gradient varies little."""
    learning_rate, beta1, beta2, epsilon = 0.01, 0.9, 0.999, 1e-8
    loss_function = _scaled_quadratic_loss(1e-4)
    earlier_rule = run_update_equations(
        adabelief_update(learning_rate, beta1, beta2, epsilon, epsilon_added_to_the_second_moment=False),
        _initial_values(),
        40,
        loss_function,
    )
    genome = _seed_with(neat_config, "adabelief", learning_rate, {"beta1": beta1, "beta2": beta2, "epsilon": epsilon})
    actual = seed_run(genome, neat_config.genome_config, _initial_values(), 40, loss_function)
    assert largest_relative_difference(earlier_rule, actual) > 1e-2


def test_lion_and_adabelief_references_differ_from_simpler_rules(neat_config):
    """The references are not trivial: Lion's momentum and AdaBelief's centering change the steps."""
    lion = run_update_equations(lion_update(0.1, 0.9, 0.99), _initial_values(), 60)
    sign_sgd = run_update_equations(sign_sgd_update(0.1), _initial_values(), 60)
    assert largest_relative_difference(lion, sign_sgd) > 1e-2
    adabelief = run_update_equations(adabelief_update(0.01, 0.9, 0.999, 1e-16), _initial_values(), 60)
    adam = reference_run("adam", 0.01, {"beta1": 0.9, "beta2": 0.999, "epsilon": 1e-16}, _initial_values(), 60)
    assert largest_relative_difference(adabelief, adam) > 1e-2


def _settings_over_the_ranges(seed_name, random_generator, sampled_count):
    """The two corners of the ranges of a seed (every hyperparameter at its lower or at its upper end) and
    ``sampled_count`` settings drawn by ``sample_seed_hyperparameters``, each with a learning rate within a
    decade of the default."""
    ranges = SEED_HYPERPARAMETER_RANGES[seed_name]

    def value_at(scale, end_value):
        return 1.0 - end_value if scale == "one_minus_log" else end_value

    corners = [
        {name: value_at(scale, low) for name, (scale, low, high) in ranges.items()},
        {name: value_at(scale, high) for name, (scale, low, high) in ranges.items()},
    ]
    sampled = [sample_seed_hyperparameters(seed_name, random_generator) for _ in range(sampled_count)]
    default_learning_rate = SEED_RULES[seed_name][1]
    return [
        (default_learning_rate * 10.0 ** random_generator.uniform(-1.0, 1.0), hyperparameters)
        for hyperparameters in corners + sampled
    ]


@pytest.mark.parametrize("seed_name", sorted(SEED_RULES))
def test_every_seed_takes_the_steps_of_its_reference_over_its_hyperparameter_ranges(seed_name, neat_config):
    random_generator = random.Random(sorted(SEED_RULES).index(seed_name))
    for learning_rate, hyperparameters in _settings_over_the_ranges(seed_name, random_generator, sampled_count=20):
        settings = {**DEFAULT_SETTINGS[seed_name][1], **hyperparameters}
        expected = reference_run(seed_name, learning_rate, settings, _initial_values(), step_count=25)
        genome = _seed_with(neat_config, seed_name, learning_rate, hyperparameters)
        actual = seed_run(genome, neat_config.genome_config, _initial_values(), step_count=25)
        assert_runs_agree(
            expected, actual, RELATIVE_TOLERANCE, ABSOLUTE_TOLERANCE, f"{seed_name} at {learning_rate} {settings}"
        )


def test_the_epsilon_of_adabelief_can_be_searched_down_to_1e_16():
    scale, low, high = SEED_HYPERPARAMETER_RANGES["adabelief"]["epsilon"]
    assert scale == "log" and low <= 1e-16 <= high


@pytest.mark.parametrize("seed_name", sorted(name for name, ranges in SEED_HYPERPARAMETER_RANGES.items() if ranges))
def test_sampled_hyperparameters_are_log_uniform_over_their_ranges(seed_name):
    """The logarithm of a drawn value (of one minus it on the one_minus_log scale) is uniform on the logarithm
    of its range: half of the draws lie below the geometric midpoint of the range, and the Kolmogorov-Smirnov
    test of scipy against that uniform distribution does not reject."""
    random_generator = random.Random(sorted(SEED_HYPERPARAMETER_RANGES).index(seed_name))
    draws = [sample_seed_hyperparameters(seed_name, random_generator) for _ in range(2000)]
    for name, (scale, low, high) in SEED_HYPERPARAMETER_RANGES[seed_name].items():
        values = np.array([1.0 - draw[name] if scale == "one_minus_log" else draw[name] for draw in draws])
        log_values, log_low, log_high = np.log(values), math.log(low), math.log(high)
        assert log_values.min() >= log_low - 1e-9 and log_values.max() <= log_high + 1e-9, name
        share_below_geometric_midpoint = float(np.mean(log_values < (log_low + log_high) / 2.0))
        assert abs(share_below_geometric_midpoint - 0.5) < 0.04, (name, share_below_geometric_midpoint)
        test = scipy.stats.kstest(log_values, "uniform", args=(log_low, log_high - log_low))
        assert test.pvalue > 0.001, (name, test)


def test_an_unknown_seed_name_is_an_error(neat_config):
    with pytest.raises(ValueError, match="adamm"):
        build_seed_genomes(neat_config.genome_config, learning_rates={"adamm": 0.1})
    with pytest.raises(ValueError, match="no_such_seed"):
        build_seed_genomes(neat_config.genome_config, hyperparameters={"no_such_seed": {}})
    with pytest.raises(ValueError, match="no_such_seed"):
        sample_seed_hyperparameters("no_such_seed", random.Random(0))


def test_an_unknown_scale_of_a_hyperparameter_range_is_an_error(monkeypatch):
    monkeypatch.setitem(
        update_rule_graph.SEED_HYPERPARAMETER_RANGES,
        "adam",
        {**SEED_HYPERPARAMETER_RANGES["adam"], "epsilon": ("logarithmic", 1e-10, 1e-1)},
    )
    with pytest.raises(ValueError, match="logarithmic"):
        sample_seed_hyperparameters("adam", random.Random(0))


def test_a_sampled_setting_of_every_seed_gives_finite_parameters(neat_config):
    random_generator = random.Random(5)
    for seed_name in SEED_RULES:
        hyperparameters = sample_seed_hyperparameters(seed_name, random_generator)
        genome = _seed_with(neat_config, seed_name, SEED_RULES[seed_name][1], hyperparameters)
        final_values = seed_run(genome, neat_config.genome_config, _initial_values(), step_count=30)[-1]
        assert all(bool(torch.isfinite(value).all()) for value in final_values), seed_name
        assert not math.isnan(float(quadratic_loss(final_values)))
