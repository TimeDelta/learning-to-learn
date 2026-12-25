"""Only the part of a rule that can reach ``parameter_update`` counts: liveness and everything built on it."""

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
    with_new_keys_and_order,
)

from update_rule_evaluation import RuleEvaluator, rule_content_key
from update_rule_graph import (
    OUTPUT_KEY_BY_NAME,
    SEED_RULES,
    UpdateRuleOptimizer,
    build_seed_genomes,
    describe_update_rule,
    live_node_keys,
    rule_complexity,
    structure_signature,
)
from update_rule_problems import make_problems
from update_rule_vae_bridge import canonical_form, genome_to_graph_data, graph_to_genome, structure_form

UPDATE_KEY = OUTPUT_KEY_BY_NAME["parameter_update"]
GRADIENT_SQUARED_KEY = 900
ACCUMULATOR_KEY = 901


@pytest.fixture(scope="module")
def neat_config():
    return load_update_rule_config()


@pytest.fixture()
def seeds(neat_config):
    return build_seed_genomes(neat_config.genome_config)


def _with_an_accumulator_written_to_slot_2(genome):
    """The rule plus next_state_2 = state_2 + gradient ** 2, which changes no parameter unless state_2 is read."""
    extended = copy.deepcopy(genome)
    set_node(extended, GRADIENT_SQUARED_KEY, activation="square")
    set_node(extended, ACCUMULATOR_KEY)
    connect(extended, "gradient", GRADIENT_SQUARED_KEY, 1.0)
    connect(extended, "state_2", ACCUMULATOR_KEY, 1.0)
    connect(extended, GRADIENT_SQUARED_KEY, ACCUMULATOR_KEY, 1.0)
    connect(extended, ACCUMULATOR_KEY, "next_state_2", 1.0)
    return extended


def _with_slot_2_read_by_the_update(genome):
    extended = copy.deepcopy(genome)
    connect(extended, "state_2", "parameter_update", 0.01)
    return extended


def test_live_nodes_are_those_that_reach_the_update_directly_or_through_a_state_slot(seeds):
    momentum = seeds["momentum"]
    velocity_key = next(node_key for node_key in momentum.nodes if node_key not in OUTPUT_KEY_BY_NAME.values())
    assert live_node_keys(momentum) == {UPDATE_KEY, OUTPUT_KEY_BY_NAME["next_state_0"], velocity_key}
    assert live_node_keys(seeds["sgd"]) == {UPDATE_KEY}

    # The accumulator reads state_2 itself, but nothing live reads the slot: the whole addition is dead.
    with_dead_accumulator = _with_an_accumulator_written_to_slot_2(seeds["sgd"])
    assert live_node_keys(with_dead_accumulator) == {UPDATE_KEY}
    with_live_accumulator = _with_slot_2_read_by_the_update(with_dead_accumulator)
    assert live_node_keys(with_live_accumulator) == {
        UPDATE_KEY,
        OUTPUT_KEY_BY_NAME["next_state_2"],
        ACCUMULATOR_KEY,
        GRADIENT_SQUARED_KEY,
    }
    # A disabled connection does not carry liveness.
    with_live_accumulator.connections[(-8, UPDATE_KEY)].enabled = False
    assert live_node_keys(with_live_accumulator) == {UPDATE_KEY}


def test_liveness_passes_through_a_chain_of_state_slots():
    rule = empty_rule()
    connect(rule, "state_0", "parameter_update", -0.1)
    connect(rule, "state_1", "next_state_0", 1.0)
    connect(rule, "gradient", "next_state_1", 1.0)
    connect(rule, "gradient", "next_state_2", 1.0)  # slot 2 is written and never read
    assert live_node_keys(rule) == {
        UPDATE_KEY,
        OUTPUT_KEY_BY_NAME["next_state_0"],
        OUTPUT_KEY_BY_NAME["next_state_1"],
    }


def test_complexity_counts_live_nodes_and_their_incoming_connections_only(seeds):
    sgd = seeds["sgd"]
    with_dead_accumulator = _with_an_accumulator_written_to_slot_2(sgd)
    assert rule_complexity(sgd) == 1
    assert rule_complexity(with_dead_accumulator) == 1
    # Read by the update: 2 hidden nodes and 6 connections into live nodes.
    assert rule_complexity(_with_slot_2_read_by_the_update(with_dead_accumulator)) == 8
    expected_seed_complexities = {
        "sgd": 1,
        "sign_sgd": 3,
        "momentum": 5,
        "nesterov": 8,
        "adagrad": 14,
        "rmsprop": 14,
        "adam": 32,
        "adamw": 33,
        "adabelief": 33,
        "lion": 8,
    }
    assert {name: rule_complexity(genome) for name, genome in seeds.items()} == expected_seed_complexities


def test_a_dead_part_changes_no_parameter_and_is_not_evaluated(seeds, neat_config):
    torch.manual_seed(0)
    initial_values = [torch.randn(3, 2), torch.randn(4)]
    for seed_name in ("sgd", "adam"):
        with_dead_accumulator = _with_an_accumulator_written_to_slot_2(seeds[seed_name])
        # a constant on a state output that nothing reads
        with_dead_accumulator.nodes[OUTPUT_KEY_BY_NAME["next_state_2"]].bias = 0.7
        expected = run_rule(seeds[seed_name], neat_config.genome_config, initial_values, step_count=5)
        actual = run_rule(with_dead_accumulator, neat_config.genome_config, initial_values, step_count=5)
        for expected_step, actual_step in zip(expected, actual):
            for expected_value, actual_value in zip(expected_step, actual_step):
                assert torch.equal(expected_value, actual_value), seed_name
        optimizer = UpdateRuleOptimizer(with_dead_accumulator, neat_config.genome_config)
        assert set(optimizer.evaluation_order) == live_node_keys(seeds[seed_name])
        optimizer.step(torch.tensor(1.0), torch.tensor(0.0), [("weights", torch.ones(3))], [torch.ones(3)])
        # the dead output was not written to its slot
        assert torch.equal(optimizer.state_by_parameter_name["weights"][2], torch.zeros(3))


def test_rules_that_differ_only_in_dead_parts_share_a_content_key_and_are_run_once(seeds):
    momentum = seeds["momentum"]
    with_dead_accumulator = _with_an_accumulator_written_to_slot_2(momentum)
    with_bias_on_an_unread_output = copy.deepcopy(momentum)
    with_bias_on_an_unread_output.nodes[OUTPUT_KEY_BY_NAME["next_state_1"]].bias = 0.0077
    with_other_function_on_an_unread_output = copy.deepcopy(momentum)
    with_other_function_on_an_unread_output.nodes[OUTPUT_KEY_BY_NAME["next_state_2"]].activation = "sqrt"
    with_other_function_on_an_unread_output.nodes[OUTPUT_KEY_BY_NAME["next_state_2"]].aggregation = "min"
    variants = [with_dead_accumulator, with_bias_on_an_unread_output, with_other_function_on_an_unread_output]
    for variant in variants:
        assert rule_content_key(variant) == rule_content_key(momentum)
    assert rule_content_key(_with_slot_2_read_by_the_update(with_dead_accumulator)) != rule_content_key(momentum)
    with RuleEvaluator(make_problems(1, random_seed=5), steps=3) as evaluator:
        scores = evaluator.score_many([momentum] + variants)
        assert evaluator.rules_run == 1
    assert all(score is scores[0] for score in scores)


def test_structure_signature_ignores_keys_constants_dead_parts_and_pass_through_nodes(seeds, neat_config):
    random_generator = random.Random(1)
    for seed_name in ("momentum", "adam", "lion"):
        seed = seeds[seed_name]
        relabelled = with_new_keys_and_order(seed, random_generator)
        assert set(relabelled.nodes) != set(seed.nodes)
        assert structure_signature(relabelled) == structure_signature(seed), seed_name
        assert structure_signature(_with_an_accumulator_written_to_slot_2(seed)) == structure_signature(seed)
        other_constants = copy.deepcopy(seed)
        for scale, connection in enumerate(other_constants.connections.values(), start=2):
            connection.weight *= 1.0 + 0.1 * scale
        for node in other_constants.nodes.values():
            node.bias += 0.25
        assert structure_signature(other_constants) == structure_signature(seed), seed_name

    # Splitting a connection adds an identity node with one input: the same kind of function, more genes.
    random.seed(4)
    sgd = seeds["sgd"]
    split = copy.deepcopy(sgd)
    split.mutate_add_node(neat_config.genome_config)
    assert len(split.nodes) == len(sgd.nodes) + 1
    assert structure_signature(split) == structure_signature(sgd)
    assert rule_complexity(split) == rule_complexity(sgd) + 2

    # The aggregation of a node with one input does not matter, on the update node and on a hidden node.
    other_aggregation = copy.deepcopy(sgd)
    other_aggregation.nodes[UPDATE_KEY].aggregation = "max"
    assert structure_signature(other_aggregation) == structure_signature(sgd)
    sign_sgd = seeds["sign_sgd"]
    (sign_key,) = [node_key for node_key in sign_sgd.nodes if node_key not in OUTPUT_KEY_BY_NAME.values()]
    assert sign_sgd.nodes[sign_key].activation == "sign"
    for aggregation in ("product", "max", "min"):
        other_aggregation_of_the_sign = copy.deepcopy(sign_sgd)
        other_aggregation_of_the_sign.nodes[sign_key].aggregation = aggregation
        assert structure_signature(other_aggregation_of_the_sign) == structure_signature(sign_sgd), aggregation
        assert _take_the_same_steps(other_aggregation_of_the_sign, sign_sgd, neat_config.genome_config)


def test_structure_signature_changes_with_a_live_function_or_connection(seeds):
    momentum = seeds["momentum"]
    velocity_key = next(node_key for node_key in momentum.nodes if node_key not in OUTPUT_KEY_BY_NAME.values())
    other_activation = copy.deepcopy(momentum)
    other_activation.nodes[velocity_key].activation = "tanh"
    assert structure_signature(other_activation) != structure_signature(momentum)
    other_aggregation = copy.deepcopy(momentum)
    other_aggregation.nodes[velocity_key].aggregation = "max"  # the node has two inputs
    assert structure_signature(other_aggregation) != structure_signature(momentum)
    with_another_input = copy.deepcopy(momentum)
    connect(with_another_input, "parameter", "parameter_update", -0.001)
    assert structure_signature(with_another_input) != structure_signature(momentum)
    reading_slot_2 = _with_slot_2_read_by_the_update(_with_an_accumulator_written_to_slot_2(momentum))
    assert structure_signature(reading_slot_2) != structure_signature(momentum)


def _take_the_same_steps(first_rule, second_rule, genome_config, step_count=5):
    torch.manual_seed(0)
    initial_values = [torch.randn(3, 2), torch.randn(4)]
    first_steps = run_rule(first_rule, genome_config, initial_values, step_count)
    second_steps = run_rule(second_rule, genome_config, initial_values, step_count)
    return all(
        torch.equal(first_value, second_value)
        for first_step, second_step in zip(first_steps, second_steps)
        for first_value, second_value in zip(first_step, second_step)
    )


def test_structure_signature_ignores_inputs_that_are_zero_at_every_step(seeds, neat_config):
    sgd = seeds["sgd"]
    with_a_connection_of_weight_zero = copy.deepcopy(sgd)
    connect(with_a_connection_of_weight_zero, "parameter", "parameter_update", 0.0)
    reading_a_slot_that_is_never_written = copy.deepcopy(sgd)
    connect(reading_a_slot_that_is_never_written, "state_2", "parameter_update", 0.3)
    # next_state_1 = 0.9 * state_1: the slot starts at zero and stays zero
    reading_a_slot_written_with_zero = copy.deepcopy(sgd)
    connect(reading_a_slot_written_with_zero, "state_1", "parameter_update", 0.3)
    connect(reading_a_slot_written_with_zero, "state_1", "next_state_1", 0.9)
    reading_a_node_that_is_zero = copy.deepcopy(sgd)
    set_node(reading_a_node_that_is_zero, GRADIENT_SQUARED_KEY, activation="square")
    connect(reading_a_node_that_is_zero, "state_2", GRADIENT_SQUARED_KEY, 1.0)
    connect(reading_a_node_that_is_zero, GRADIENT_SQUARED_KEY, "parameter_update", 0.5)
    # a product with one zero factor is zero, and so are the maximum and the minimum of zeros
    reading_a_product_with_a_zero_factor = copy.deepcopy(sgd)
    set_node(reading_a_product_with_a_zero_factor, GRADIENT_SQUARED_KEY, aggregation="product")
    connect(reading_a_product_with_a_zero_factor, "gradient", GRADIENT_SQUARED_KEY, 1.0)
    connect(reading_a_product_with_a_zero_factor, "state_2", GRADIENT_SQUARED_KEY, 1.0)
    connect(reading_a_product_with_a_zero_factor, GRADIENT_SQUARED_KEY, "parameter_update", 0.5)
    variants = [
        with_a_connection_of_weight_zero,
        reading_a_slot_that_is_never_written,
        reading_a_slot_written_with_zero,
        reading_a_node_that_is_zero,
        reading_a_product_with_a_zero_factor,
    ]
    for aggregation in ("max", "min"):
        reading_an_extremum_of_zeros = copy.deepcopy(sgd)
        set_node(reading_an_extremum_of_zeros, GRADIENT_SQUARED_KEY, aggregation=aggregation)
        connect(reading_an_extremum_of_zeros, "state_1", GRADIENT_SQUARED_KEY, 1.0)
        connect(reading_an_extremum_of_zeros, "state_2", GRADIENT_SQUARED_KEY, 1.0)
        connect(reading_an_extremum_of_zeros, GRADIENT_SQUARED_KEY, "parameter_update", 0.5)
        variants.append(reading_an_extremum_of_zeros)
    for variant in variants:
        assert structure_signature(variant) == structure_signature(sgd)
        assert _take_the_same_steps(variant, sgd, neat_config.genome_config)


def test_structure_signature_keeps_a_zero_input_where_it_changes_the_function(seeds, neat_config):
    sgd = seeds["sgd"]
    parameter_update_position = 0
    # A zero factor makes the update the constant activation(bias).
    product_with_a_zero = copy.deepcopy(sgd)
    connect(product_with_a_zero, "state_2", "parameter_update", 1.0)
    product_with_a_zero.nodes[UPDATE_KEY].aggregation = "product"
    assert structure_signature(product_with_a_zero)[parameter_update_position] == ("constant",)
    # max(-lr * gradient, 0) is not the gradient step.
    maximum_with_a_zero = copy.deepcopy(product_with_a_zero)
    maximum_with_a_zero.nodes[UPDATE_KEY].aggregation = "max"
    assert structure_signature(maximum_with_a_zero)[parameter_update_position] == (
        "identity",
        "max",
        (("constant",), ("input", "gradient")),
    )
    # A slot written with exp(0) = 1 holds 1 from the second step on.
    reading_a_slot_that_holds_one = copy.deepcopy(sgd)
    connect(reading_a_slot_that_holds_one, "state_2", "parameter_update", 0.3)
    reading_a_slot_that_holds_one.nodes[OUTPUT_KEY_BY_NAME["next_state_2"]].activation = "exp"
    for variant in (product_with_a_zero, maximum_with_a_zero, reading_a_slot_that_holds_one):
        assert structure_signature(variant) != structure_signature(sgd)
        assert not _take_the_same_steps(variant, sgd, neat_config.genome_config)


def test_the_ten_seeds_have_nine_structure_signatures_because_adagrad_and_rmsprop_differ_in_weights_only(seeds):
    signature_by_name = {name: structure_signature(genome) for name, genome in seeds.items()}
    assert set(signature_by_name) == set(SEED_RULES)
    assert signature_by_name["adagrad"] == signature_by_name["rmsprop"]
    assert len(set(signature_by_name.values())) == len(SEED_RULES) - 1


def test_the_formula_leaves_out_what_cannot_reach_the_update(seeds):
    sgd = seeds["sgd"]
    with_dead_accumulator = _with_an_accumulator_written_to_slot_2(sgd)
    assert describe_update_rule(with_dead_accumulator) == describe_update_rule(sgd)
    with_live_accumulator = _with_slot_2_read_by_the_update(with_dead_accumulator)
    assert "next_state_2 = " in describe_update_rule(with_live_accumulator)


def test_the_graph_format_and_both_forms_hold_the_live_part_only(seeds, neat_config):
    for seed_name in ("sgd", "adam"):
        seed = seeds[seed_name]
        with_dead_accumulator = _with_an_accumulator_written_to_slot_2(seed)
        with_dead_accumulator.nodes[OUTPUT_KEY_BY_NAME["next_state_2"]].bias = 0.7
        graph, graph_with_dead_part = genome_to_graph_data(seed), genome_to_graph_data(with_dead_accumulator)
        assert graph_with_dead_part.node_types.tolist() == graph.node_types.tolist(), seed_name
        assert graph_with_dead_part.edge_index.tolist() == graph.edge_index.tolist(), seed_name
        assert graph_with_dead_part.node_attributes == graph.node_attributes, seed_name
        assert canonical_form(with_dead_accumulator) == canonical_form(seed), seed_name
        assert structure_form(with_dead_accumulator) == structure_form(seed), seed_name
        assert structure_form(seed)[OUTPUT_KEY_BY_NAME["next_state_2"]] is None  # no seed uses slot 2

        with_live_accumulator = _with_slot_2_read_by_the_update(with_dead_accumulator)
        live_graph = genome_to_graph_data(with_live_accumulator)
        assert live_graph.node_types.numel() > graph.node_types.numel()
        assert structure_form(with_live_accumulator) != structure_form(seed)
        rebuilt, report = graph_to_genome(
            live_graph.node_types, live_graph.edge_index, live_graph.node_attributes, neat_config.genome_config, 7
        )
        assert not report.repairs
        assert canonical_form(rebuilt) == canonical_form(with_live_accumulator), seed_name
