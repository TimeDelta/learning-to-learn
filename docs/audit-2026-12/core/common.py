"""Shared helpers for the core audit scripts (scratch only; nothing here writes into the repository)."""
import math
import os
import sys
import warnings

REPO = "/home/user/learning-to-learn"
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import neat  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)

from update_rule_graph import (  # noqa: E402
    INPUT_KEY_BY_NAME,
    OUTPUT_KEY_BY_NAME,
    SEED_RULES,
    STATE_SLOT_COUNT,
    UpdateRuleGenome,
    UpdateRuleOptimizer,
    build_seed_genomes,
)


def make_config():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return neat.Config(
            UpdateRuleGenome,
            neat.DefaultReproduction,
            neat.DefaultSpeciesSet,
            neat.DefaultStagnation,
            os.path.join(REPO, "neat-config-update-rules"),
        )


def quadratic_loss(parameters):
    return sum(((parameter - 0.5) ** 2 * (index + 1)).sum() for index, parameter in enumerate(parameters))


def run_rule(genome, genome_config, initial_values, step_count, loss_function=quadratic_loss, record=False):
    """Run a genome with UpdateRuleOptimizer exactly like tests/test_update_rule_graph._run_seed_rule."""
    optimizer = UpdateRuleOptimizer(genome, genome_config)
    values = {f"p{index}": value.clone() for index, value in enumerate(initial_values)}
    previous_loss = torch.zeros((), dtype=initial_values[0].dtype)
    trajectory = []
    for _ in range(step_count):
        leaves = {name: value.clone().requires_grad_(True) for name, value in values.items()}
        loss = loss_function(list(leaves.values()))
        gradients = torch.autograd.grad(loss, list(leaves.values()), allow_unused=True)
        values = optimizer.step(
            loss.detach(), previous_loss, [(name, leaf.detach()) for name, leaf in leaves.items()], gradients
        )
        previous_loss = loss.detach()
        if record:
            trajectory.append([value.clone() for value in values.values()])
    if record:
        return list(values.values()), trajectory
    return list(values.values())


def run_reference(step_function, initial_values, step_count, loss_function=quadratic_loss, record=False):
    """Run a hand-written reference. step_function(state, parameter, gradient, step) -> new parameter."""
    values = [value.clone() for value in initial_values]
    states = [dict() for _ in values]
    trajectory = []
    for step in range(1, step_count + 1):
        leaves = [value.clone().requires_grad_(True) for value in values]
        loss = loss_function(leaves)
        gradients = torch.autograd.grad(loss, leaves, allow_unused=True)
        new_values = []
        for state, leaf, gradient in zip(states, leaves, gradients):
            if gradient is None:
                gradient = torch.zeros_like(leaf)
            new_values.append(step_function(state, leaf.detach(), gradient, step))
        values = new_values
        if record:
            trajectory.append([value.clone() for value in values])
    if record:
        return values, trajectory
    return values


def run_torch(make_optimizer, initial_values, step_count, loss_function=quadratic_loss, record=False):
    parameters = [torch.nn.Parameter(value.clone()) for value in initial_values]
    optimizer = make_optimizer(parameters)
    trajectory = []
    for _ in range(step_count):
        optimizer.zero_grad()
        loss_function(parameters).backward()
        optimizer.step()
        if record:
            trajectory.append([parameter.detach().clone() for parameter in parameters])
    if record:
        return [parameter.detach() for parameter in parameters], trajectory
    return [parameter.detach() for parameter in parameters]


def max_relative_difference(expected, actual):
    worst = 0.0
    for expected_value, actual_value in zip(expected, actual):
        difference = (expected_value.double() - actual_value.double()).abs()
        scale = expected_value.double().abs().clamp(min=1e-12)
        worst = max(worst, float((difference / scale).max()))
    return worst


def max_absolute_difference(expected, actual):
    return max(float((e.double() - a.double()).abs().max()) for e, a in zip(expected, actual))
