"""Scaling the parameter update of a rule: in its genes (scale_learning_rate) or outside them (scale_update)."""

import copy
import random

import pytest
import torch
from update_rule_test_helpers import connect, empty_rule, load_update_rule_config, run_rule, set_node

from update_rule_graph import (
    OUTPUT_KEY_BY_NAME,
    SEED_RULES,
    UpdateRuleGenome,
    UpdateRuleOptimizer,
    build_seed_genomes,
    scale_learning_rate,
    scale_update,
)
from update_rule_vae_bridge import genome_to_graph_data, graph_to_genome

UPDATE_KEY = OUTPUT_KEY_BY_NAME["parameter_update"]


@pytest.fixture()
def neat_config():
    return load_update_rule_config()


def _initial_values():
    generator = torch.Generator().manual_seed(0)
    return [
        torch.randn(3, 2, generator=generator, dtype=torch.float64),
        torch.randn(4, generator=generator, dtype=torch.float64),
    ]


def _updates(genome, genome_config, step_count=5):
    """The update of every step (new parameter minus old) for one fixed sequence of parameters, gradients and
    losses, so that two rules can be compared on the same inputs at every step."""
    generator = torch.Generator().manual_seed(1)
    optimizer = UpdateRuleOptimizer(genome, genome_config)
    updates = []
    previous_loss = torch.tensor(2.0, dtype=torch.float64)
    for _ in range(step_count):
        parameters = [
            torch.randn(3, 2, generator=generator, dtype=torch.float64),
            torch.randn(4, generator=generator, dtype=torch.float64),
        ]
        gradients = [torch.randn(value.shape, generator=generator, dtype=torch.float64) for value in parameters]
        loss = torch.rand((), generator=generator, dtype=torch.float64)
        named_parameters = [(f"p{index}", value) for index, value in enumerate(parameters)]
        new_values = optimizer.step(loss, previous_loss, named_parameters, gradients)
        updates.append([new_values[name] - value for name, value in named_parameters])
        previous_loss = loss
    return updates


def _assert_updates_are_scaled(scaled_updates, unscaled_updates, factor):
    for scaled_step, unscaled_step in zip(scaled_updates, unscaled_updates):
        for scaled_value, unscaled_value in zip(scaled_step, unscaled_step):
            assert torch.allclose(scaled_value, factor * unscaled_value, rtol=1e-6, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("seed_name", sorted(SEED_RULES))
def test_a_scaled_seed_has_the_genes_of_the_seed_built_with_the_scaled_learning_rate(seed_name, neat_config):
    seed = build_seed_genomes(neat_config.genome_config)[seed_name]
    factor = 0.3
    built = build_seed_genomes(
        neat_config.genome_config, learning_rates={seed_name: SEED_RULES[seed_name][1] * factor}
    )[seed_name]
    scaled = scale_learning_rate(seed, factor)
    assert set(scaled.nodes) == set(built.nodes) and set(scaled.connections) == set(built.connections)
    for node_key, node in built.nodes.items():
        scaled_node = scaled.nodes[node_key]
        assert (scaled_node.activation, scaled_node.aggregation) == (node.activation, node.aggregation)
        assert scaled_node.bias == pytest.approx(node.bias, rel=1e-12)
    for connection_key, connection in built.connections.items():
        assert scaled.connections[connection_key].weight == pytest.approx(connection.weight, rel=1e-12)
    assert scaled.hyperparameters == pytest.approx(built.hyperparameters, rel=1e-12)
    assert seed.hyperparameters["learning_rate"] == SEED_RULES[seed_name][1]  # the original is not changed


def test_scaling_a_rule_whose_update_is_read_by_a_state_slot_leaves_the_state_unscaled(neat_config):
    """parameter_update = 0.5 * state_0 - 0.1 * gradient and next_state_0 = parameter_update. Scaled by 0.3,
    the steps are 0.3 times those of the rule, whose state is that of the unscaled rule."""
    genome = empty_rule()
    connect(genome, "state_0", "parameter_update", 0.5)
    connect(genome, "gradient", "parameter_update", -0.1)
    connect(genome, "parameter_update", "next_state_0", 1.0)
    scaled = scale_learning_rate(genome, 0.3, neat_config.genome_config)
    optimizer = UpdateRuleOptimizer(scaled, neat_config.genome_config)
    parameter, updates = torch.zeros(1, dtype=torch.float64), []
    for _ in range(4):
        new_parameter = optimizer.step(
            torch.tensor(1.0), torch.tensor(1.0), [("weight", parameter)], [torch.ones(1, dtype=torch.float64)]
        )["weight"]
        updates.append(float(new_parameter - parameter))
        parameter = new_parameter
    assert updates == pytest.approx([-0.03, -0.045, -0.0525, -0.05625], rel=1e-12)


def test_scaling_a_plain_sum_update_scales_its_bias_and_its_weights(neat_config):
    """parameter_update = 0.01 - 0.1 * gradient: both terms scale, and no node is added."""
    genome = empty_rule()
    set_node(genome, "parameter_update", bias=0.01)
    connect(genome, "gradient", "parameter_update", -0.1)
    scaled = scale_learning_rate(genome, 3.0)
    assert set(scaled.nodes) == set(genome.nodes)
    assert scaled.nodes[UPDATE_KEY].bias == pytest.approx(0.03, rel=1e-12)
    _assert_updates_are_scaled(
        _updates(scaled, neat_config.genome_config), _updates(genome, neat_config.genome_config), 3.0
    )


def test_scaling_a_rule_whose_update_node_is_not_a_plain_sum_moves_its_function_into_a_new_node(neat_config):
    genome = empty_rule()
    set_node(genome, "parameter_update", activation="tanh", aggregation="product", bias=0.2, response=2.0)
    connect(genome, "gradient", "parameter_update", -0.5)
    connect(genome, "parameter", "parameter_update", 0.25)
    unscaled_updates = _updates(genome, neat_config.genome_config)
    with pytest.raises(ValueError, match="genome config"):
        scale_learning_rate(genome, 4.0)
    scaled = scale_learning_rate(genome, 4.0, neat_config.genome_config)
    (new_node_key,) = set(scaled.nodes) - set(genome.nodes)
    assert (scaled.nodes[new_node_key].activation, scaled.nodes[new_node_key].aggregation) == ("tanh", "product")
    assert [key for key in scaled.connections if key[1] == UPDATE_KEY] == [(new_node_key, UPDATE_KEY)]
    _assert_updates_are_scaled(_updates(scaled, neat_config.genome_config), unscaled_updates, 4.0)


def test_rules_without_the_records_of_a_seed_are_scaled(neat_config):
    """A crossover child and a rule decoded by the VAE bridge carry no record of how they were built."""
    seeds = build_seed_genomes(neat_config.genome_config)
    first_parent, second_parent = copy.deepcopy(seeds["adam"]), copy.deepcopy(seeds["adam"])
    first_parent.fitness, second_parent.fitness = 1.0, 0.0
    crossover_child = UpdateRuleGenome(100)
    crossover_child.configure_crossover(first_parent, second_parent, neat_config.genome_config)
    graph = genome_to_graph_data(seeds["momentum"])
    decoded, _ = graph_to_genome(
        graph.node_types, graph.edge_index, graph.node_attributes, neat_config.genome_config, genome_key=101
    )
    for genome in (crossover_child, decoded):
        assert not hasattr(genome, "hyperparameters")
        scaled = scale_learning_rate(genome, 0.25, neat_config.genome_config)
        _assert_updates_are_scaled(
            _updates(scaled, neat_config.genome_config), _updates(genome, neat_config.genome_config), 0.25
        )


def test_scaling_mutated_rules_in_the_genes_gives_the_steps_of_scaling_outside_them(neat_config):
    random.seed(3)
    seeds = build_seed_genomes(neat_config.genome_config)
    changed_update_node_count = 0
    for seed_name in ("sgd", "momentum", "adam", "adamw", "lion"):
        for _ in range(12):
            child = copy.deepcopy(seeds[seed_name])
            for _ in range(random.randint(1, 8)):
                child.mutate(neat_config.genome_config)
            scaled_in_the_genes = scale_learning_rate(child, 0.4, neat_config.genome_config)
            changed_update_node_count += len(scaled_in_the_genes.nodes) > len(child.nodes)
            in_the_genes = run_rule(scaled_in_the_genes, neat_config.genome_config, _initial_values(), 5)
            outside_the_genes = run_rule(scale_update(child, 0.4), neat_config.genome_config, _initial_values(), 5)
            for step_in_the_genes, step_outside in zip(in_the_genes, outside_the_genes):
                for value_in_the_genes, value_outside in zip(step_in_the_genes, step_outside):
                    assert torch.allclose(value_in_the_genes, value_outside, rtol=1e-6, atol=1e-9, equal_nan=True)
    assert changed_update_node_count > 0  # some children have an update node that is not a plain sum
