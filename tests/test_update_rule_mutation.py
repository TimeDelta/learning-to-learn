"""Mutation of update rules: weights per connection, then at most one other change per mutation (decision D9); and
crossover, which can change more."""

import copy
import itertools
import math
import random

import neat
import numpy as np
import pytest
import scipy.stats
import torch
from update_rule_test_helpers import connect, empty_rule, load_update_rule_config, run_rule, set_node

from evolve_update_rules import apply_search_mode
from update_rule_graph import (
    OUTPUT_KEY_BY_NAME,
    LogScaleConnectionGene,
    UpdateRuleGenome,
    build_seed_genomes,
    live_node_keys,
    scale_learning_rate,
    unused_node_key,
)
from utility import repository_file

UPDATE_KEY = OUTPUT_KEY_BY_NAME["parameter_update"]
CHANGE_SETTINGS = dict(UpdateRuleGenome.SINGLE_CHANGE_SETTINGS)
CHANGE_NAMES = [change_name for _, change_name in UpdateRuleGenome.SINGLE_CHANGE_SETTINGS]


@pytest.fixture()
def neat_config():
    return load_update_rule_config()


def _with_only(neat_config, change_name):
    """The config with probability 1 for one kind of change and 0 for the others."""
    for setting_name, other_change_name in UpdateRuleGenome.SINGLE_CHANGE_SETTINGS:
        setattr(neat_config.genome_config, setting_name, 1.0 if other_change_name == change_name else 0.0)
    return neat_config


def _gene_differences(parent, child):
    common_connections = set(parent.connections) & set(child.connections)
    return {
        "added_nodes": set(child.nodes) - set(parent.nodes),
        "removed_nodes": set(parent.nodes) - set(child.nodes),
        "added_connections": set(child.connections) - set(parent.connections),
        "removed_connections": set(parent.connections) - set(child.connections),
        "enabled_changed": {
            key for key in common_connections if parent.connections[key].enabled != child.connections[key].enabled
        },
        "attributes_changed": [
            (node_key, attribute_name)
            for node_key in set(parent.nodes) & set(child.nodes)
            for attribute_name in ("bias", "response", "activation", "aggregation")
            if getattr(parent.nodes[node_key], attribute_name) != getattr(child.nodes[node_key], attribute_name)
        ],
    }


def kind_of_change(parent, child):
    """The one change besides weight changes that turns ``parent`` into ``child``: None when there is none,
    "several changes" when the differences are not those of one change."""
    differences = _gene_differences(parent, child)
    present = {name for name, value in differences.items() if value}
    added_nodes, added_connections = differences["added_nodes"], differences["added_connections"]
    removed_nodes, removed_connections = differences["removed_nodes"], differences["removed_connections"]
    enabled_changed, attributes_changed = differences["enabled_changed"], differences["attributes_changed"]
    if not present:
        return None
    if present == {"attributes_changed"} and len(attributes_changed) == 1:
        changed_attribute = attributes_changed[0][1]
        change_by_attribute = {
            "bias": "change_bias",
            "activation": "change_activation",
            "aggregation": "change_aggregation",
        }
        return change_by_attribute.get(changed_attribute, "several changes")
    if present == {"added_connections"} and len(added_connections) == 1:
        return "add_connection"
    if present == {"enabled_changed"} and len(enabled_changed) == 1:
        (enabled_again,) = enabled_changed
        return "add_connection" if child.connections[enabled_again].enabled else "several changes"
    if (
        present == {"added_nodes", "added_connections", "enabled_changed"}
        and len(added_nodes) == len(enabled_changed) == 1
    ):
        (new_node_key,) = added_nodes
        (split_key,) = enabled_changed
        source_key, target_key = split_key
        splits_an_enabled_connection = parent.connections[split_key].enabled
        if splits_an_enabled_connection and added_connections == {
            (source_key, new_node_key),
            (new_node_key, target_key),
        }:
            return "add_node"
        return "several changes"
    if present == {"removed_connections"} and len(removed_connections) == 1:
        return "delete_connection"
    if present <= {"removed_nodes", "removed_connections"} and len(removed_nodes) == 1:
        (removed_node_key,) = removed_nodes
        connections_of_the_node = {key for key in parent.connections if removed_node_key in key}
        return "delete_node" if removed_connections == connections_of_the_node else "several changes"
    return "several changes"


def _parents(neat_config):
    """The ten seeds and, for each, a rule a few changes away from it."""
    random.seed(11)
    seeds = build_seed_genomes(neat_config.genome_config)
    parents = list(seeds.values())
    for seed in seeds.values():
        grown = copy.deepcopy(seed)
        for _ in range(6):
            grown.mutate(neat_config.genome_config)
        parents.append(grown)
    return parents


def test_a_child_gets_at_most_one_change_besides_weight_changes(neat_config):
    random.seed(0)
    probability_of_a_change = sum(getattr(neat_config.genome_config, setting) for setting in CHANGE_SETTINGS)
    assert probability_of_a_change == pytest.approx(0.3)
    counts = {change_name: 0 for change_name in CHANGE_NAMES}
    child_count = changed_count = 0
    for parent in _parents(neat_config):
        for _ in range(150):
            child = copy.deepcopy(parent)
            change_name = child.mutate(neat_config.genome_config)
            assert kind_of_change(parent, child) == change_name
            child_count += 1
            if change_name is not None:
                counts[change_name] += 1
                changed_count += 1
    # 3000 children: the share with a change is 0.3 within about four standard errors (0.0084 each)
    assert abs(changed_count / child_count - probability_of_a_change) < 0.035
    assert all(count > 0 for count in counts.values()), counts


def test_every_change_is_made_in_the_live_part_of_the_rule(neat_config):
    """A rule with a dead part: an accumulator written to next_state_2 that nothing reads."""
    random.seed(1)
    parent = copy.deepcopy(build_seed_genomes(neat_config.genome_config)["momentum"])
    dead_node_key = set_node(parent, 900, activation="square")
    connect(parent, "gradient", dead_node_key, 1.0)
    connect(parent, dead_node_key, "next_state_2", 1.0)
    live_keys = live_node_keys(parent)
    assert dead_node_key not in live_keys and OUTPUT_KEY_BY_NAME["next_state_2"] not in live_keys
    for _ in range(400):
        child = copy.deepcopy(parent)
        child.mutate(neat_config.genome_config)
        differences = _gene_differences(parent, child)
        changed_node_keys = {node_key for node_key, _ in differences["attributes_changed"]} | differences[
            "removed_nodes"
        ]
        target_keys = {
            target_key
            for key_set in ("added_connections", "removed_connections", "enabled_changed")
            for _, target_key in differences[key_set]
        }
        assert changed_node_keys <= live_keys
        assert target_keys <= live_keys | differences["added_nodes"]


def test_a_new_connection_gets_a_small_weight_of_either_sign(neat_config):
    _with_only(neat_config, "add_connection")
    random.seed(2)
    seed = build_seed_genomes(neat_config.genome_config)["adam"]
    new_weights = []
    for _ in range(300):
        child = copy.deepcopy(seed)
        assert child.mutate(neat_config.genome_config) == "add_connection"
        (new_key,) = set(child.connections) - set(seed.connections)
        new_weights.append(child.connections[new_key].weight)
    low, high = UpdateRuleGenome.NEW_CONNECTION_LOG10_MAGNITUDE_RANGE
    assert all(10.0**low <= abs(weight) <= 10.0**high for weight in new_weights)
    assert 0.35 < sum(weight > 0 for weight in new_weights) / len(new_weights) < 0.65
    log_magnitudes = [math.log10(abs(weight)) for weight in new_weights]
    assert min(log_magnitudes) < low + 0.2 and max(log_magnitudes) > high - 0.2  # spread over the whole range


def test_a_new_connection_closes_no_cycle_and_joins_no_two_outputs(neat_config):
    _with_only(neat_config, "add_connection")
    random.seed(3)
    output_keys = set(OUTPUT_KEY_BY_NAME.values())
    for parent in _parents(neat_config):
        for _ in range(30):
            child = copy.deepcopy(parent)
            assert child.mutate(neat_config.genome_config) == "add_connection"
            assert kind_of_change(parent, child) == "add_connection"
            differences = _gene_differences(parent, child)
            (new_key,) = differences["added_connections"] | differences["enabled_changed"]
            source_key, target_key = new_key
            assert not (source_key in output_keys and target_key in output_keys)
            other_connections = [key for key in parent.connections if key != new_key]
            assert not neat.graphs.creates_cycle(other_connections, new_key)


def test_a_new_connection_with_the_ends_of_a_disabled_one_enables_it_with_a_small_weight(neat_config):
    """sgd with its one connection split: gradient -> new node -> update, and gradient -> update disabled."""
    neat_config.genome_config.weight_mutate_rate = 0.0
    _with_only(neat_config, "add_node")
    random.seed(9)
    parent = copy.deepcopy(build_seed_genomes(neat_config.genome_config)["sgd"])
    parent.mutate(neat_config.genome_config)
    split_key = (-1, UPDATE_KEY)
    assert not parent.connections[split_key].enabled
    _with_only(neat_config, "add_connection")
    enabled_again_count = 0
    for _ in range(200):
        child = copy.deepcopy(parent)
        child.mutate(neat_config.genome_config)
        if child.connections[split_key].enabled:
            enabled_again_count += 1
            assert set(child.connections) == set(parent.connections)
            low, high = UpdateRuleGenome.NEW_CONNECTION_LOG10_MAGNITUDE_RANGE
            assert 10.0**low <= abs(child.connections[split_key].weight) <= 10.0**high
    # The target is parameter_update with probability 1/2 (the other live node is the new one) and the source is
    # then the gradient with probability 1/8 (one of the eight inputs): 12.5 of 200 children expected.
    assert 3 <= enabled_again_count <= 30


def test_a_node_is_added_on_an_enabled_connection_and_changes_no_step(neat_config):
    _with_only(neat_config, "add_node")
    neat_config.genome_config.weight_mutate_rate = 0.0  # so that the children differ from the parent in the node only
    random.seed(4)
    parent = copy.deepcopy(build_seed_genomes(neat_config.genome_config)["nesterov"])
    for connection in parent.connections.values():
        connection.weight *= 0.5  # weights below 1, so that a split connection is not mistaken for its copy
    split_once = copy.deepcopy(parent)
    split_once.mutate(neat_config.genome_config)  # leaves one disabled connection in the parent of the rest
    torch.manual_seed(0)
    initial_values = [torch.randn(3, 2, dtype=torch.float64), torch.randn(4, dtype=torch.float64)]
    parent_steps = run_rule(split_once, neat_config.genome_config, initial_values, 8)
    for _ in range(60):
        child = copy.deepcopy(split_once)
        assert child.mutate(neat_config.genome_config) == "add_node"
        (split_key,) = _gene_differences(split_once, child)["enabled_changed"]
        assert split_once.connections[split_key].enabled
        (new_node_key,) = set(child.nodes) - set(split_once.nodes)
        new_node = child.nodes[new_node_key]
        assert (new_node.activation, new_node.aggregation, new_node.bias, new_node.response) == (
            "identity",
            "sum",
            0,
            1,
        )
        for parent_step, child_step in zip(parent_steps, run_rule(child, neat_config.genome_config, initial_values, 8)):
            for parent_value, child_value in zip(parent_step, child_step):
                assert torch.allclose(parent_value, child_value, rtol=1e-12, atol=1e-15)


def test_no_mutation_flips_whether_a_connection_is_enabled(neat_config):
    neat_config.genome_config.weight_mutate_rate = 1.0
    neat_config.genome_config.enabled_mutate_rate = 1.0  # neat-python's rate, which the gene does not use
    random.seed(5)
    for enabled in (True, False):
        for _ in range(200):
            connection = LogScaleConnectionGene((-1, 0))
            connection.weight, connection.enabled = 0.1, enabled
            connection.mutate(neat_config.genome_config)
            assert connection.enabled is enabled and connection.weight != 0.1


def _mutated_weights(neat_config, weight, count, seed):
    """``count`` weights, each from one mutation of a fresh connection with ``weight``."""
    neat_config.genome_config.weight_mutate_rate = 1.0
    random.seed(seed)
    mutated = []
    for _ in range(count):
        connection = LogScaleConnectionGene((-1, 0))
        connection.weight, connection.enabled = weight, True
        connection.mutate(neat_config.genome_config)
        mutated.append(connection.weight)
    return np.array(mutated)


def _assert_log_normal_with_the_stated_spread(log_factors):
    """mean 0 and standard deviation LOG_SCALE_STDEV, and scipy's Kolmogorov-Smirnov test does not reject the
    normal distribution with these parameters."""
    spread = LogScaleConnectionGene.LOG_SCALE_STDEV
    assert abs(float(log_factors.mean())) < 0.03
    assert float(log_factors.std()) == pytest.approx(spread, rel=0.05)
    assert scipy.stats.kstest(log_factors, "norm", args=(0.0, spread)).pvalue > 0.001


# 0.5 and 1 are the ends of the range of decay-like weights, which is open at both ends
@pytest.mark.parametrize("weight", [1e-3, 0.5, 1.0, 3.0, -0.9, -2.0])
def test_a_weight_outside_the_decay_range_is_multiplied_by_a_log_normal_factor_and_its_sign_flips_rarely(
    neat_config, weight
):
    mutated = _mutated_weights(neat_config, weight, count=4000, seed=7)
    share_flipped = float(np.mean(np.sign(mutated) != np.sign(weight)))
    assert abs(share_flipped - LogScaleConnectionGene.SIGN_FLIP_PROBABILITY) < 0.01
    _assert_log_normal_with_the_stated_spread(np.log(np.abs(mutated) / abs(weight)))
    assert len(np.unique(mutated)) == len(mutated)


@pytest.mark.parametrize("weight", [0.9, 0.999])
def test_a_decay_weight_moves_by_a_log_normal_factor_on_one_minus_the_weight_and_stays_below_one(neat_config, weight):
    mutated = _mutated_weights(neat_config, weight, count=4000, seed=8)
    share_flipped = float(np.mean(mutated < 0.0))
    assert abs(share_flipped - LogScaleConnectionGene.SIGN_FLIP_PROBABILITY) < 0.01
    magnitudes = np.abs(mutated)
    assert magnitudes.min() >= 0.5 and magnitudes.max() <= 1.0 - 1e-6
    _assert_log_normal_with_the_stated_spread(np.log((1.0 - magnitudes) / (1.0 - weight)))


def test_a_mutated_weight_is_clipped_to_the_weight_bounds_of_the_config(neat_config):
    bound = neat_config.genome_config.weight_max_value
    assert neat_config.genome_config.weight_min_value == -bound
    weight = bound - 1.0
    mutated = _mutated_weights(neat_config, weight, count=2000, seed=9)
    assert mutated.max() == bound and mutated.min() == -bound
    # a draw whose factor is above bound / weight ends on a bound, with or without a sign flip
    expected_share_on_a_bound = scipy.stats.norm.sf(
        math.log(bound / weight), scale=LogScaleConnectionGene.LOG_SCALE_STDEV
    )
    assert float(np.mean(np.abs(mutated) == bound)) == pytest.approx(expected_share_on_a_bound, abs=0.04)


def test_the_constants_only_search_makes_no_structural_change(neat_config):
    apply_search_mode(neat_config.genome_config, "constants_only")
    random.seed(6)
    weight_changes = bias_changes = 0
    for parent in _parents(load_update_rule_config()):
        for _ in range(100):
            child = copy.deepcopy(parent)
            change_name = child.mutate(neat_config.genome_config)
            assert change_name in (None, "change_bias")
            assert set(child.nodes) == set(parent.nodes) and set(child.connections) == set(parent.connections)
            for node_key, node in parent.nodes.items():
                child_node = child.nodes[node_key]
                assert (child_node.activation, child_node.aggregation, child_node.response) == (
                    node.activation,
                    node.aggregation,
                    node.response,
                )
                bias_changes += child_node.bias != node.bias
            for connection_key, connection in parent.connections.items():
                assert child.connections[connection_key].enabled == connection.enabled
                weight_changes += child.connections[connection_key].weight != connection.weight
    assert weight_changes > 0 and bias_changes > 0


def _child_of_crossover(neat_config, first_parent, second_parent):
    """What neat-python's reproduction makes of two parents before it mutates the child."""
    child = UpdateRuleGenome(0)
    child.configure_crossover(first_parent, second_parent, neat_config.genome_config)
    return child


def test_crossover_takes_the_enabled_flag_and_the_activation_of_a_gene_of_both_parents_from_either(neat_config):
    """A child has the genes of the fitter parent, and a gene of both parents takes each attribute from either:
    the child can lose a connection (disabled, with no node on it) or have a split connection enabled next to
    the path that replaced it, and a node can get the activation of the other parent."""
    neat_config.genome_config.weight_mutate_rate = 0.0
    random.seed(13)
    parent = copy.deepcopy(build_seed_genomes(neat_config.genome_config)["momentum"])
    split = copy.deepcopy(parent)
    assert split.mutate(_with_only(neat_config, "add_node").genome_config) == "add_node"
    (split_key,) = _gene_differences(parent, split)["enabled_changed"]
    (new_node_key,) = set(split.nodes) - set(parent.nodes)
    changed_activation = copy.deepcopy(parent)
    assert changed_activation.mutate(_with_only(neat_config, "change_activation").genome_config) == "change_activation"
    ((changed_node_key, _),) = _gene_differences(parent, changed_activation)["attributes_changed"]
    flags_and_nodes = set()
    activations = set()
    for fitter_parent, other_parent in ((parent, split), (split, parent), (parent, changed_activation)):
        fitter_parent.fitness, other_parent.fitness = 1.0, 0.0
        for _ in range(40):
            child = _child_of_crossover(neat_config, other_parent, fitter_parent)
            assert set(child.nodes) == set(fitter_parent.nodes)
            assert set(child.connections) == set(fitter_parent.connections)
            if other_parent is changed_activation:
                activations.add(child.nodes[changed_node_key].activation)
            else:
                flags_and_nodes.add((child.connections[split_key].enabled, new_node_key in child.nodes))
    # (True, False) and (False, True) are the two parents.
    assert flags_and_nodes == {(True, False), (False, True), (False, False), (True, True)}
    assert activations == {
        parent.nodes[changed_node_key].activation,
        changed_activation.nodes[changed_node_key].activation,
    }


def test_crossover_in_the_constants_only_search_mixes_only_weights_and_biases(neat_config):
    seeds = build_seed_genomes(neat_config.genome_config)
    output_keys = set(OUTPUT_KEY_BY_NAME.values())
    for first_seed, second_seed in itertools.combinations(seeds.values(), 2):
        assert not set(first_seed.connections) & set(second_seed.connections)
        assert set(first_seed.nodes) & set(second_seed.nodes) == output_keys
    for seed in seeds.values():
        for output_key in output_keys:
            output_node = seed.nodes[output_key]
            assert (output_node.activation, output_node.aggregation, output_node.response) == ("identity", "sum", 1.0)
    apply_search_mode(neat_config.genome_config, "constants_only")
    neat_config.genome_config.bias_mutate_rate = 0.5  # so that parents of one seed rule differ in their biases
    random.seed(14)
    parents = []
    for seed in seeds.values():
        for _ in range(3):
            parent = copy.deepcopy(seed)
            for _ in range(4):
                parent.mutate(neat_config.genome_config)
            parent.fitness = random.random()
            parents.append(parent)
    mixed_biases = mixed_weights = 0
    for first_parent, second_parent in itertools.product(parents, repeat=2):
        child = _child_of_crossover(neat_config, first_parent, second_parent)
        fitter_parent = max(first_parent, second_parent, key=lambda parent: parent.fitness)
        assert set(child.nodes) == set(fitter_parent.nodes)
        assert set(child.connections) == set(fitter_parent.connections)
        assert all(connection.enabled for connection in child.connections.values())
        for node_key, node in fitter_parent.nodes.items():
            child_node = child.nodes[node_key]
            assert (child_node.activation, child_node.aggregation, child_node.response) == (
                node.activation,
                node.aggregation,
                node.response,
            )
            mixed_biases += child_node.bias != node.bias
        mixed_weights += any(
            child.connections[key].weight != connection.weight for key, connection in fitter_parent.connections.items()
        )
    assert mixed_biases > 0 and mixed_weights > 0


def test_a_bias_change_that_the_bias_bound_undoes_is_no_change_and_raises_nothing(neat_config):
    genome_config = neat_config.genome_config
    apply_search_mode(genome_config, "constants_only")
    genome_config.bias_mutate_rate = 1.0  # every child tries a bias change, the only change allowed
    genome_config.weight_mutate_rate = 0.0
    seed = build_seed_genomes(genome_config)["sgd"]
    for node_key in live_node_keys(seed):
        seed.nodes[node_key].bias = genome_config.bias_max_value
    random.seed(12)
    change_names = []
    for _ in range(200):
        child = copy.deepcopy(seed)
        change_name = child.mutate(genome_config)
        bias_changed = any(child.nodes[key].bias != node.bias for key, node in seed.nodes.items())
        assert change_name == ("change_bias" if bias_changed else None)
        # a child that did not change keeps the records of its seed
        assert hasattr(child, "seed_name") is (change_name is None)
        change_names.append(change_name)
    # a step above the bound is undone, a step below is kept
    assert 0 < change_names.count("change_bias") < len(change_names)
    for _ in range(200):
        genome = copy.deepcopy(seed)
        reported_change = genome.mutate_bias(genome_config)
        assert reported_change is any(genome.nodes[key].bias != node.bias for key, node in seed.nodes.items())


def test_a_new_aggregation_is_given_only_to_a_node_with_two_or_more_inputs(neat_config):
    genome_config = neat_config.genome_config
    sgd = build_seed_genomes(genome_config)["sgd"]  # its only live node has one input
    random.seed(13)
    for _ in range(20):
        genome = copy.deepcopy(sgd)
        assert genome.mutate_aggregation(genome_config) is False
        assert {key: node.aggregation for key, node in genome.nodes.items()} == {
            key: node.aggregation for key, node in sgd.nodes.items()
        }
    rule = empty_rule()
    hidden_key = set_node(rule, 7, activation="tanh")
    connect(rule, "gradient", hidden_key, 1.0)  # a hidden node with one input
    connect(rule, hidden_key, "parameter_update", -0.1)
    connect(rule, "parameter", "parameter_update", -0.01)  # the update node has two inputs
    aggregations_given = set()
    for _ in range(60):
        genome = copy.deepcopy(rule)
        assert genome.mutate_aggregation(genome_config) is True
        changed = {key for key, node in genome.nodes.items() if node.aggregation != rule.nodes[key].aggregation}
        assert changed == {UPDATE_KEY}
        aggregations_given.add(genome.nodes[UPDATE_KEY].aggregation)
    assert aggregations_given == set(genome_config.aggregation_options) - {"sum"}


def test_unused_node_key_skips_every_key_of_the_counter_that_the_genome_uses(neat_config):
    genome_config = neat_config.genome_config
    genome_config.node_indexer = itertools.count(500)
    rule = empty_rule()
    for node_key in (500, 501, 503):
        set_node(rule, node_key)
    assert [unused_node_key(rule, genome_config) for _ in range(3)] == [502, 504, 505]


def test_mutation_removes_the_records_of_a_seed_and_keeps_the_update_scale(neat_config):
    random.seed(8)
    seed = build_seed_genomes(neat_config.genome_config)["adam"]
    seed.seed_name, seed.learning_rate_factor, seed.update_scale = "adam", 3.0, 0.5
    child = copy.deepcopy(seed)
    child.mutate(neat_config.genome_config)
    for attribute_name in ("seed_name", "hyperparameters", "learning_rate_factor"):
        assert hasattr(seed, attribute_name) and not hasattr(child, attribute_name)
    assert child.update_scale == 0.5


def test_a_mutation_that_changes_nothing_keeps_the_records_of_the_seed(neat_config):
    neat_config.genome_config.weight_mutate_rate = 0.0
    for setting_name in CHANGE_SETTINGS:
        setattr(neat_config.genome_config, setting_name, 0.0)
    seed = build_seed_genomes(neat_config.genome_config)["sgd"]
    child = copy.deepcopy(seed)
    assert child.mutate(neat_config.genome_config) is None
    assert (child.seed_name, child.hyperparameters) == (seed.seed_name, seed.hyperparameters)


def test_probabilities_of_the_changes_that_sum_above_one_are_an_error(tmp_path):
    text = open(repository_file("neat-config-update-rules")).read()
    text = text.replace("conn_add_prob           = 0.09", "conn_add_prob           = 0.9")
    path = tmp_path / "neat-config-update-rules"
    path.write_text(text)
    with pytest.raises(ValueError, match="above 1"):
        neat.Config(UpdateRuleGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet, neat.DefaultStagnation, path)


def test_the_search_is_one_population(neat_config):
    """Seeds at extreme learning rates, rules many changes away and a rule without connections share one
    species, and so do two genomes at opposite ends of every bound of the config (distance 51.5)."""
    random.seed(7)
    seeds = build_seed_genomes(neat_config.genome_config)
    genomes = []
    for seed in seeds.values():
        genomes += [scale_learning_rate(seed, 1e-4), scale_learning_rate(seed, 3e4)]
        grown = copy.deepcopy(seed)
        for _ in range(30):
            grown.mutate(neat_config.genome_config)
        genomes.append(grown)
    empty = UpdateRuleGenome(0)
    for output_key in OUTPUT_KEY_BY_NAME.values():
        set_node(empty, output_key)
    genomes.append(empty)
    population = {}
    for key, genome in enumerate(genomes, start=1):
        genome = copy.deepcopy(genome)
        genome.key = key
        population[key] = genome
    species_set = neat.DefaultSpeciesSet(neat_config.species_set_config, neat.reporting.ReporterSet())
    species_set.speciate(neat_config, population, generation=0)
    assert len(species_set.species) == 1

    genome_config = neat_config.genome_config
    first, second = UpdateRuleGenome(1), UpdateRuleGenome(2)
    for genome, sign, activation, aggregation in ((first, 1.0, "identity", "sum"), (second, -1.0, "exp", "max")):
        for node_key in OUTPUT_KEY_BY_NAME.values():
            set_node(genome, node_key, activation, aggregation, sign * genome_config.bias_max_value, sign * 10.0)
        for source_key in (-1, -2):
            connect(genome, source_key, UPDATE_KEY, sign * genome_config.weight_max_value, enabled=sign > 0)
    assert first.distance(second, genome_config) == pytest.approx(51.5)
    assert first.distance(second, genome_config) < neat_config.species_set_config.compatibility_threshold
