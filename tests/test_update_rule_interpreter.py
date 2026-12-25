"""The interpreter of update rules: what a genome computes, step by step."""

import copy
import random

import pytest
import torch
from update_rule_test_helpers import (
    connect,
    empty_rule,
    load_update_rule_config,
    run_rule,
    set_node,
    tensors_are_identical,
)

from update_rule_evaluation import rule_content_key
from update_rule_graph import OUTPUT_KEY_BY_NAME, UpdateRuleGenome, UpdateRuleOptimizer, build_seed_genomes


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
