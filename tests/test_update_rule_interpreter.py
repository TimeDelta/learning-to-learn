"""The interpreter of update rules: what a genome computes, step by step."""

import copy
import random

import pytest
import torch
from update_rule_test_helpers import (
    connect,
    empty_rule,
    largest_difference_over_all_steps,
    load_update_rule_config,
    run_rule,
    run_torch_optimizer,
    set_node,
    tensors_are_identical,
)

from update_rule_evaluation import INVALID_SCORE, rule_content_key, score_rule
from update_rule_graph import OUTPUT_KEY_BY_NAME, UpdateRuleGenome, UpdateRuleOptimizer, build_seed_genomes
from update_rule_problems import make_problems


@pytest.fixture(scope="module")
def neat_config():
    return load_update_rule_config()


def _with_connections_stored_in_another_order(genome, random_generator):
    """The same nodes, connections and weights; only the order of the connection dictionary differs."""
    reordered = UpdateRuleGenome(genome.key)
    reordered.nodes = copy.deepcopy(genome.nodes)
    connection_items = list(genome.connections.items())
    random_generator.shuffle(connection_items)
    for connection_key, connection in connection_items:
        reordered.connections[connection_key] = copy.deepcopy(connection)
    return reordered


def test_the_order_in_which_connections_were_added_does_not_change_an_update(neat_config):
    # In float32, (1e8 - 1e8) + 1 is 1 and (1e8 + 1) - 1e8 is 0.
    weight_by_source = {"gradient": 1.0, "loss": -1.0, "previous_loss": 1.0}
    updates = []
    content_keys = []
    for source_order in (["gradient", "loss", "previous_loss"], ["gradient", "previous_loss", "loss"]):
        rule = empty_rule()
        for source in source_order:
            connect(rule, source, "parameter_update", weight_by_source[source])
        optimizer = UpdateRuleOptimizer(rule, neat_config.genome_config)
        new_parameters = optimizer.step(
            torch.tensor(1e8), torch.tensor(1.0), [("weights", torch.zeros(2))], [torch.full((2,), 1e8)]
        )
        updates.append(new_parameters["weights"])
        content_keys.append(rule_content_key(rule))
    assert content_keys[0] == content_keys[1]
    assert torch.equal(updates[0], updates[1])
    # The inputs are added in the order of their keys: previous_loss (-4), loss (-3), gradient (-1).
    previous_loss, loss, gradient = torch.tensor(1.0), torch.tensor(1e8), torch.full((2,), 1e8)
    assert torch.equal(updates[0], (previous_loss - loss) + gradient)


def test_rules_with_equal_content_keys_take_the_same_steps_bit_for_bit(neat_config):
    seeds = build_seed_genomes(neat_config.genome_config)
    random_generator = random.Random(3)
    torch.manual_seed(0)
    initial_values = [torch.randn(4, 3), torch.randn(5)]
    compared = 0
    for seed_name in ("nesterov", "adam", "adamw", "lion"):
        for _ in range(6):
            child = copy.deepcopy(seeds[seed_name])
            for _ in range(random_generator.randint(1, 4)):
                child.mutate(neat_config.genome_config)
            reordered = _with_connections_stored_in_another_order(child, random_generator)
            assert list(reordered.connections) != list(child.connections)
            assert rule_content_key(reordered) == rule_content_key(child)
            expected = run_rule(child, neat_config.genome_config, initial_values, step_count=6)
            actual = run_rule(reordered, neat_config.genome_config, initial_values, step_count=6)
            for expected_step, actual_step in zip(expected, actual):
                for expected_value, actual_value in zip(expected_step, actual_step):
                    assert tensors_are_identical(expected_value, actual_value)
            compared += 1
    assert compared == 24


def test_the_content_key_leaves_out_what_cannot_change_an_update(neat_config):
    seeds = build_seed_genomes(neat_config.genome_config)
    sgd = seeds["sgd"]
    # parameter_update of sgd has one input: its aggregation cannot matter.
    other_aggregation = copy.deepcopy(sgd)
    other_aggregation.nodes[OUTPUT_KEY_BY_NAME["parameter_update"]].aggregation = "max"
    assert rule_content_key(other_aggregation) == rule_content_key(sgd)

    # A live node without input is the constant activation(bias): aggregation and response cannot matter.
    reading_a_constant = copy.deepcopy(sgd)
    constant_key = set_node(reading_a_constant, 700, activation="exp", bias=0.5)
    connect(reading_a_constant, constant_key, "parameter_update", 0.001)
    other_constant_node = copy.deepcopy(reading_a_constant)
    other_constant_node.nodes[constant_key].aggregation = "product"
    other_constant_node.nodes[constant_key].response = 3.0
    assert rule_content_key(other_constant_node) == rule_content_key(reading_a_constant)

    initial_values = [torch.linspace(-1.0, 1.0, 6)]
    for first, second in ((sgd, other_aggregation), (reading_a_constant, other_constant_node)):
        first_steps = run_rule(first, neat_config.genome_config, initial_values, step_count=4)
        second_steps = run_rule(second, neat_config.genome_config, initial_values, step_count=4)
        for first_step, second_step in zip(first_steps, second_steps):
            assert torch.equal(first_step[0], second_step[0])

    # What can change an update stays in the key.
    for attribute, value in (("activation", "tanh"), ("bias", 0.25)):
        changed = copy.deepcopy(reading_a_constant)
        setattr(changed.nodes[constant_key], attribute, value)
        assert rule_content_key(changed) != rule_content_key(reading_a_constant), attribute
    adam = seeds["adam"]
    two_input_node_key = next(
        node_key
        for node_key in adam.nodes
        if sum(1 for _, target_key in adam.connections if target_key == node_key) == 2
    )
    for attribute, value in (("aggregation", "max"), ("response", 2.0), ("activation", "tanh"), ("bias", 0.3)):
        changed = copy.deepcopy(adam)
        setattr(changed.nodes[two_input_node_key], attribute, value)
        assert rule_content_key(changed) != rule_content_key(adam), attribute
    other_weight = copy.deepcopy(adam)
    next(iter(other_weight.connections.values())).weight *= 1.01
    assert rule_content_key(other_weight) != rule_content_key(adam)


# --------------------------------------------------------------------------------------------------
# What the interpreter is given: lists of unequal length, missing gradients, data types and devices
# --------------------------------------------------------------------------------------------------
def test_parameters_and_gradients_of_unequal_number_are_an_error(neat_config):
    sgd = build_seed_genomes(neat_config.genome_config)["sgd"]
    optimizer = UpdateRuleOptimizer(sgd, neat_config.genome_config)
    named_parameters = [("first", torch.ones(2)), ("second", torch.ones(3))]
    with pytest.raises(ValueError, match="2 parameters were given with 1 gradients"):
        optimizer.step(torch.tensor(1.0), torch.tensor(0.0), named_parameters, [torch.ones(2)])


TORCH_OPTIMIZERS_WITH_STATE = {
    "momentum": lambda parameters: torch.optim.SGD(parameters, lr=0.01, momentum=0.9),
    "nesterov": lambda parameters: torch.optim.SGD(parameters, lr=0.01, momentum=0.9, nesterov=True),
    "rmsprop": lambda parameters: torch.optim.RMSprop(parameters, lr=0.01, alpha=0.99, eps=1e-8),
    "adam": lambda parameters: torch.optim.Adam(parameters, lr=0.001, betas=(0.9, 0.999), eps=1e-8),
    "adamw": lambda parameters: torch.optim.AdamW(
        parameters, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01
    ),
}


@pytest.mark.parametrize("seed_name", sorted(TORCH_OPTIMIZERS_WITH_STATE))
def test_a_parameter_without_gradient_is_left_alone_as_torch_optim_leaves_it(seed_name, neat_config):
    steps_without_gradient = range(6, 11)

    def loss_at(step_index, parameters):
        loss = ((parameters[0] - 0.5) ** 2).sum()
        if step_index not in steps_without_gradient:  # otherwise the second tensor is not used: gradient None
            loss = loss + 2.0 * ((parameters[1] - 0.5) ** 2).sum()
        return loss

    torch.manual_seed(0)
    initial_values = [torch.randn(3), torch.randn(4)]
    step_count = 17

    torch_parameters = [torch.nn.Parameter(value.clone()) for value in initial_values]
    torch_optimizer = TORCH_OPTIMIZERS_WITH_STATE[seed_name](torch_parameters)
    expected = []
    for step_index in range(step_count):
        torch_optimizer.zero_grad(set_to_none=True)
        loss_at(step_index, torch_parameters).backward()
        assert (torch_parameters[1].grad is None) == (step_index in steps_without_gradient)
        torch_optimizer.step()
        expected.append([parameter.detach().clone() for parameter in torch_parameters])

    seed = build_seed_genomes(neat_config.genome_config)[seed_name]
    optimizer = UpdateRuleOptimizer(seed, neat_config.genome_config)
    values = [value.clone() for value in initial_values]
    previous_loss = torch.zeros(())
    for step_index in range(step_count):
        leaves = [value.clone().requires_grad_(True) for value in values]
        loss = loss_at(step_index, leaves)
        gradients = torch.autograd.grad(loss, leaves, allow_unused=True)
        assert (gradients[1] is None) == (step_index in steps_without_gradient)
        new_values = optimizer.step(
            loss.detach(), previous_loss, [("first", leaves[0].detach()), ("second", leaves[1].detach())], gradients
        )
        if gradients[1] is None:
            assert torch.equal(new_values["second"], values[1])
        values = [new_values["first"], new_values["second"]]
        previous_loss = loss.detach()
        for expected_value, actual_value in zip(expected[step_index], values):
            torch.testing.assert_close(actual_value, expected_value, rtol=1e-4, atol=1e-6)
    assert optimizer.update_count_by_parameter_name == {
        "first": step_count,
        "second": step_count - len(steps_without_gradient),
    }


def test_a_rule_runs_in_the_data_type_of_its_parameters(neat_config):
    adam = build_seed_genomes(neat_config.genome_config)["adam"]
    torch.manual_seed(0)
    initial_values = [torch.randn(3, 2, dtype=torch.float64), torch.randn(4, dtype=torch.float64)]
    expected = run_torch_optimizer(
        lambda parameters: torch.optim.Adam(parameters, lr=0.001, betas=(0.9, 0.999), eps=1e-8),
        initial_values,
        step_count=12,
    )
    actual = run_rule(adam, neat_config.genome_config, initial_values, step_count=12)
    assert all(value.dtype == torch.float64 for step_values in actual for value in step_values)
    # Adam reads the step count and three constants. With any of them in single precision the difference
    # is near 1e-9; in double precision it is rounding error.
    assert largest_difference_over_all_steps(expected, actual) < 1e-13


def test_the_losses_take_the_data_type_of_the_parameter(neat_config):
    rule = empty_rule()
    connect(rule, "gradient", "parameter_update", -0.1)
    connect(rule, "loss", "parameter_update", -0.01)
    connect(rule, "previous_loss", "parameter_update", -0.001)
    optimizer = UpdateRuleOptimizer(rule, neat_config.genome_config)
    loss = torch.tensor(2.0, dtype=torch.float64)
    previous_loss = torch.tensor(3.0, dtype=torch.float64)
    new_parameters = optimizer.step(loss, previous_loss, [("scalar", torch.tensor(1.0))], [torch.tensor(0.5)])
    assert new_parameters["scalar"].dtype == torch.float32
    assert new_parameters["scalar"].shape == ()
    torch.testing.assert_close(new_parameters["scalar"], torch.tensor(1.0 - 0.05 - 0.02 - 0.003))


def test_constants_and_the_step_count_are_created_on_the_device_of_the_parameter(neat_config):
    # The "meta" device carries shapes, data types and devices without data. Combining a tensor on it with
    # a tensor on the CPU is an error, like combining a CUDA tensor with a CPU tensor.
    rule = empty_rule()
    constant_key = set_node(rule, 500, activation="exp", bias=0.5)
    connect(rule, constant_key, "parameter_update", -0.01)
    connect(rule, "step", "parameter_update", -0.001)
    connect(rule, "loss", "parameter_update", -0.001)
    connect(rule, constant_key, "next_state_0", 1.0)
    connect(rule, "state_0", "parameter_update", 0.5)
    optimizer = UpdateRuleOptimizer(rule, neat_config.genome_config)
    parameter = torch.zeros(3, dtype=torch.float64, device="meta")
    gradient = torch.zeros(3, dtype=torch.float64, device="meta")
    for _ in range(2):
        new_parameters = optimizer.step(torch.tensor(1.0), torch.tensor(0.0), [("weights", parameter)], [gradient])
        parameter = new_parameters["weights"]
        assert parameter.device.type == "meta"
        assert parameter.dtype == torch.float64
        assert parameter.shape == (3,)
    assert all(slot.device.type == "meta" for slot in optimizer.state_by_parameter_name["weights"])


# --------------------------------------------------------------------------------------------------
# Genomes that are not complete
# --------------------------------------------------------------------------------------------------
def test_a_genome_without_the_update_node_is_an_error_and_is_scored_as_not_valid(neat_config):
    sgd = build_seed_genomes(neat_config.genome_config)["sgd"]
    without_update_node = copy.deepcopy(sgd)
    del without_update_node.nodes[OUTPUT_KEY_BY_NAME["parameter_update"]]
    with pytest.raises(ValueError, match="no parameter_update node"):
        UpdateRuleOptimizer(without_update_node, neat_config.genome_config)
    problems = make_problems(2, random_seed=3)
    with pytest.warns(RuntimeWarning, match="could not be run"):
        assert score_rule(without_update_node, neat_config.genome_config, problems, steps=3) is INVALID_SCORE


def test_a_missing_state_output_node_leaves_its_slot_at_zero(neat_config):
    momentum = build_seed_genomes(neat_config.genome_config)["momentum"]
    without_state_node = copy.deepcopy(momentum)
    del without_state_node.nodes[OUTPUT_KEY_BY_NAME["next_state_0"]]
    initial_values = [torch.linspace(-1.0, 1.0, 5)]
    # Without a value in state_0, momentum is gradient descent with the same learning rate.
    expected = run_torch_optimizer(lambda parameters: torch.optim.SGD(parameters, lr=0.01), initial_values, 4)
    actual = run_rule(without_state_node, neat_config.genome_config, initial_values, step_count=4)
    assert largest_difference_over_all_steps(expected, actual) < 1e-6


def test_a_live_state_output_without_input_writes_its_constant_at_every_step(neat_config):
    rule = empty_rule()
    connect(rule, "state_0", "parameter_update", -0.1)
    rule.nodes[OUTPUT_KEY_BY_NAME["next_state_0"]].bias = 0.7
    optimizer = UpdateRuleOptimizer(rule, neat_config.genome_config)
    parameter = torch.zeros(2)
    for expected_parameter in (0.0, -0.07, -0.14):
        new_parameters = optimizer.step(torch.tensor(1.0), torch.tensor(1.0), [("weights", parameter)], [parameter])
        parameter = new_parameters["weights"]
        torch.testing.assert_close(parameter, torch.full((2,), expected_parameter))


def test_an_error_while_a_rule_runs_scores_the_rule_as_not_valid(neat_config, monkeypatch):
    sgd = build_seed_genomes(neat_config.genome_config)["sgd"]
    problems = make_problems(2, random_seed=3)
    assert score_rule(sgd, neat_config.genome_config, problems, steps=3) is not INVALID_SCORE

    def step_that_fails(self, loss, previous_loss, named_parameters, gradients):
        raise RuntimeError("Expected all tensors to be on the same device")

    monkeypatch.setattr(UpdateRuleOptimizer, "step", step_that_fails)
    with pytest.warns(RuntimeWarning, match="Expected all tensors to be on the same device"):
        assert score_rule(sgd, neat_config.genome_config, problems, steps=3) is INVALID_SCORE


def test_a_graph_with_a_cycle_is_an_error_and_is_scored_as_not_valid(neat_config):
    rule = empty_rule()
    first_key, second_key = set_node(rule, 600), set_node(rule, 601)
    connect(rule, "gradient", first_key, 1.0)
    connect(rule, first_key, second_key, 1.0)
    connect(rule, second_key, first_key, 0.5)
    connect(rule, second_key, "parameter_update", -0.1)
    with pytest.raises(ValueError, match="cycle"):
        UpdateRuleOptimizer(rule, neat_config.genome_config)
    with pytest.warns(RuntimeWarning, match="cycle"):
        assert score_rule(rule, neat_config.genome_config, make_problems(1, random_seed=3), steps=2) is INVALID_SCORE


def test_building_the_seeds_again_does_not_move_the_node_counter_backwards():
    config = load_update_rule_config()
    seeds = build_seed_genomes(config.genome_config)
    largest_seed_key = max(max(seed.nodes) for seed in seeds.values())
    first_child = copy.deepcopy(seeds["adam"])
    random.seed(0)
    first_child.mutate_add_node(config.genome_config)
    first_new_key = max(first_child.nodes)
    assert first_new_key == largest_seed_key + 1

    seeds_again = build_seed_genomes(config.genome_config)
    assert {name: sorted(seed.nodes) for name, seed in seeds_again.items()} == {
        name: sorted(seed.nodes) for name, seed in seeds.items()
    }
    second_child = copy.deepcopy(seeds_again["adam"])
    second_child.mutate_add_node(config.genome_config)
    assert max(second_child.nodes) == first_new_key + 1
    # The first child can still grow: its next node gets a key that no genome holds.
    first_child.mutate_add_node(config.genome_config)
    assert max(first_child.nodes) == first_new_key + 2
