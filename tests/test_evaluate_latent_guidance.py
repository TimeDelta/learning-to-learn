import copy
import hashlib
import importlib.util
import json
import logging
import math
import os
import random
import shutil
import subprocess
import warnings
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import neat
import numpy as np
import pytest
import torch
import torch_geometric.nn.norm as geometric_normalization
from torch_geometric.data import Batch

from search_space_compression import RECONSTRUCTION_LOSS_PARTS, group_node_attributes, group_node_types
from update_rule_evaluation import INVALID_SCORE, LOG_RATIO_CAP, FamilyStandardization, RuleEvaluator
from update_rule_graph import INPUT_NAMES, UpdateRuleGenome, build_seed_genomes
from update_rule_problems import make_problem_suite
from update_rule_vae_bridge import (
    SMALLEST_NODE_COUNT,
    canonical_form,
    genome_to_graph_data,
    graph_to_genome,
    register_update_rule_vocabulary,
    structure_form,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPOSITORY_ROOT / "scripts" / "evaluate_latent_guidance.py"
CONFIG_PATH = REPOSITORY_ROOT / "neat-config-update-rules"
FAMILIES = ["teacher_student_streaming", "least_squares"]


def _load_script():
    specification = importlib.util.spec_from_file_location("evaluate_latent_guidance", SCRIPT_PATH)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


latent_guidance = _load_script()
GIT_STATE_OF_THE_SCRIPT = latent_guidance.git_state


@pytest.fixture(autouse=True, scope="module")
def runs_that_record_no_git_state():
    """The runs of this module do not call git on the checkout that holds the tests (git diff can take the
    lock of its index while someone else commits there); the tests of git_state use repositories of their
    own and GIT_STATE_OF_THE_SCRIPT."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            latent_guidance,
            "git_state",
            lambda *arguments, **keyword_arguments: {"git_commit": None, "git_diff_sha256": None},
        )
        yield


@pytest.fixture(scope="module")
def neat_config():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return neat.Config(
            UpdateRuleGenome,
            neat.DefaultReproduction,
            neat.DefaultSpeciesSet,
            neat.DefaultStagnation,
            str(CONFIG_PATH),
        )


@pytest.fixture(scope="module")
def seed_genomes(neat_config):
    return build_seed_genomes(neat_config.genome_config)


@pytest.fixture(scope="module")
def standardization():
    return FamilyStandardization(
        center={family: {"final_validation_log_ratio": -1.0, "training_area_log_ratio": -0.5} for family in FAMILIES},
        scale={family: {"final_validation_log_ratio": 0.5, "training_area_log_ratio": 0.25} for family in FAMILIES},
    )


def _with_new_hidden_keys(genome, genome_config):
    """The same rule after a round trip through the VAE graph format, which renumbers the hidden nodes."""
    graph = genome_to_graph_data(genome)
    relabelled, report = graph_to_genome(
        graph.node_types, graph.edge_index, graph.node_attributes, genome_config, genome_key=77, first_hidden_key=5_000
    )
    assert sum(report.repairs.values()) == 0
    return relabelled


def test_standardized_objective_is_capped_at_the_value_of_divergence(standardization):
    value_of_divergence = (LOG_RATIO_CAP + 1.0) / 0.5
    assert latent_guidance.standardized_objective(INVALID_SCORE, "final_validation", standardization) == pytest.approx(
        value_of_divergence
    )
    assert latent_guidance.standardized_objective(INVALID_SCORE, "training_area", standardization) == pytest.approx(
        (LOG_RATIO_CAP + 0.5) / 0.25
    )


def test_fitness_targets_are_the_standardized_objectives(neat_config, seed_genomes, standardization):
    problems = make_problem_suite(FAMILIES, 1, 11)
    with RuleEvaluator(problems, 4) as evaluator:
        score = evaluator.score(seed_genomes["sgd"])
    targets = latent_guidance.fitness_dictionary(seed_genomes["sgd"], score, standardization)
    expected_final_validation = np.mean(
        [(score.family_means[family]["final_validation_log_ratio"] + 1.0) / 0.5 for family in FAMILIES]
    )
    assert targets[latent_guidance.FinalValidationLoss] == pytest.approx(expected_final_validation)
    assert targets[latent_guidance.RuleComplexity] > 0


def test_mutation_children_are_split_by_what_changed(neat_config, seed_genomes):
    parent = seed_genomes["momentum"]
    identical_child = copy.deepcopy(parent)
    constants_child = copy.deepcopy(parent)
    next(iter(constants_child.connections.values())).weight *= 3.0
    structure_child = seed_genomes["sgd"]
    valid_score = copy.copy(INVALID_SCORE)
    valid_score.valid = True
    split = latent_guidance.mutation_children_by_change(
        [parent, parent, parent],
        [identical_child, constants_child, structure_child],
        [valid_score, INVALID_SCORE, valid_score],
    )
    assert split == {
        "identical_to_parent": {"children": 1, "valid": 1},
        "constants_changed": {"children": 1, "valid": 0},
        "structure_changed": {"children": 1, "valid": 1},
    }


def test_rank_correlation_with_interval():
    actual = [float(value) for value in range(30)]
    same_order = latent_guidance.rank_correlation_with_interval([value**3 for value in actual], actual, random_seed=0)
    assert same_order["spearman"] == pytest.approx(1.0)
    assert same_order["interval_95"] == pytest.approx([1.0, 1.0])
    generator = random.Random(3)
    noisy = latent_guidance.rank_correlation_with_interval(
        [value + generator.gauss(0.0, 12.0) for value in actual], actual, random_seed=0
    )
    assert noisy["interval_95"][0] < noisy["spearman"] < noisy["interval_95"][1]
    too_few = latent_guidance.rank_correlation_with_interval([1.0, 2.0], [1.0, 2.0], random_seed=0)
    assert too_few == {"rules": 2, "spearman": None, "interval_95": None}
    constant = latent_guidance.rank_correlation_with_interval([1.0] * 5, actual[:5], random_seed=0)
    assert constant["spearman"] is None


def test_ridge_reference_fits_a_target_that_is_linear_in_a_feature(seed_genomes):
    rules = list(seed_genomes.values())
    targets = [latent_guidance.hand_counted_features(genome)[0] for genome in rules]  # the number of nodes
    fitted = latent_guidance.ridge_predictions(rules, targets, rules)
    assert len(fitted) == len(rules)
    assert np.corrcoef(fitted, targets)[0, 1] > 0.95
    assert np.mean(fitted) == pytest.approx(np.mean(targets))  # the intercept is not penalized
    over_splits = latent_guidance.ridge_over_random_splits(rules, targets, test_size=4, random_seed=0)
    assert 1 <= over_splits["splits"] <= latent_guidance.RIDGE_SPLIT_COUNT
    assert over_splits["smallest"] <= over_splits["mean"] <= over_splits["largest"] <= 1.0


def test_teacher_forced_summary_of_an_untrained_model(seed_genomes):
    torch.manual_seed(0)
    model, _ = latent_guidance.build_vae(latent_dimension=8, learning_rate=1e-3)
    rules = [seed_genomes["sgd"], seed_genomes["sign_sgd"]]
    summary = latent_guidance.teacher_forced_summary(model, rules)
    assert summary["rules"] == 2
    assert 0 <= summary["rules_with_every_structure_decision_right"] <= 2
    for rate_name in ("stop_accuracy", "node_type_accuracy", "edge_accuracy", "edge_recall"):
        assert 0.0 <= summary[rate_name] <= 1.0
    assert not model.decoder.training  # the decoder is left in evaluation mode


def test_a_teacher_forced_check_leaves_the_global_generator_alone(seed_genomes):
    torch.manual_seed(0)
    model, _ = latent_guidance.build_vae(latent_dimension=8, learning_rate=1e-3, edge_decoder="pairwise")
    rules = [seed_genomes["sgd"], seed_genomes["sign_sgd"], seed_genomes["momentum"]]
    generator_state_before_the_check = torch.get_rng_state().clone()
    latent_guidance.teacher_forced_summary(model, rules)
    assert torch.equal(torch.get_rng_state(), generator_state_before_the_check)


def test_teacher_forced_summary_reports_each_rule_in_order_and_each_attribute_name_on_its_own(seed_genomes):
    torch.manual_seed(0)
    model, _ = latent_guidance.build_vae(latent_dimension=8, learning_rate=1e-3)
    rules = [seed_genomes["sgd"], seed_genomes["momentum"], seed_genomes["sign_sgd"]]
    node_types_of_each_rule = [tuple(genome_to_graph_data(genome).node_types.tolist()) for genome in rules]
    assert len(set(node_types_of_each_rule)) == len(rules)  # the decoder below tells the rules apart by them
    structure_counts = {"stop_correct": 4, "node_tokens": 4, "node_type_correct": 3, "node_type_tokens": 3}
    counts_of_each_rule = [
        # every structure decision right
        {
            **structure_counts,
            "edge_correct": 6,
            "edge_tokens": 6,
            "attr_values_by_name": {
                "weight_log10": {"scored": 2, "close": 2, "abs_error": 0.2, "not_scored_for_type_mismatch": 0},
                "bias_log10": {"scored": 1, "close": 0, "abs_error": 0.9, "not_scored_for_type_mismatch": 0},
            },
        },
        # every structure decision right
        {
            **structure_counts,
            "edge_correct": 6,
            "edge_tokens": 6,
            "attr_values_by_name": {
                "weight_log10": {"scored": 2, "close": 1, "abs_error": 0.6, "not_scored_for_type_mismatch": 3}
            },
        },
        # one edge decision wrong, every other structure decision right
        {**structure_counts, "edge_correct": 5, "edge_tokens": 6},
    ]

    def decode_that_returns_the_counts_of_the_rule(latent, teacher_node_types, **keyword_arguments):
        rule_index = node_types_of_each_rule.index(tuple(teacher_node_types[0].tolist()))
        return None, counts_of_each_rule[rule_index]

    model.decode = decode_that_returns_the_counts_of_the_rule
    summary = latent_guidance.teacher_forced_summary(model, rules)
    assert summary["rule_keys"] == [genome.key for genome in rules]
    assert summary["every_structure_decision_right_by_rule"] == [True, True, False]
    assert summary["rules_with_every_structure_decision_right"] == 2
    assert summary["edge_accuracy"] == pytest.approx(17 / 18)
    weight_values = summary["attribute_values_by_name"]["weight_log10"]
    assert weight_values["values_scored"] == 4 and weight_values["values_not_scored_for_type_mismatch"] == 3
    assert weight_values["share_within_tolerance"] == pytest.approx(3 / 4)
    assert weight_values["mean_absolute_error"] == pytest.approx(0.8 / 4)
    bias_values = summary["attribute_values_by_name"]["bias_log10"]
    assert bias_values["values_scored"] == 1 and bias_values["values_not_scored_for_type_mismatch"] == 0
    assert bias_values["share_within_tolerance"] == 0.0
    assert bias_values["mean_absolute_error"] == pytest.approx(0.9)


def test_geometric_learning_rate_decay_runs_from_the_rate_to_its_fraction():
    learning_rate_of_epoch = latent_guidance.geometric_learning_rate_decay(0.01, 0.1, epochs=5)
    assert learning_rate_of_epoch(0) == pytest.approx(0.01)
    assert learning_rate_of_epoch(2) == pytest.approx(0.01 * math.sqrt(0.1))
    assert learning_rate_of_epoch(4) == pytest.approx(0.001)
    assert learning_rate_of_epoch(40) == pytest.approx(0.001)  # it stays at the last rate
    constant_rate = latent_guidance.geometric_learning_rate_decay(0.01, 1.0, epochs=5)
    assert [constant_rate(epoch) for epoch in range(5)] == [0.01] * 5
    one_epoch = latent_guidance.geometric_learning_rate_decay(0.01, 0.1, epochs=1)
    assert one_epoch(0) == pytest.approx(0.01)
    for fraction_outside_the_range in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            latent_guidance.geometric_learning_rate_decay(0.01, fraction_outside_the_range, epochs=5)


def test_the_trainer_takes_the_learning_rate_of_each_epoch_from_its_schedule(seed_genomes, standardization):
    torch.manual_seed(0)
    model, trainer = latent_guidance.build_vae(latent_dimension=8, learning_rate=1e-3)
    rules = [seed_genomes["sgd"], seed_genomes["sign_sgd"]]
    trainer.add_data(
        [genome_to_graph_data(genome) for genome in rules],
        [latent_guidance.fitness_dictionary(genome, INVALID_SCORE, standardization) for genome in rules],
        invalid_flags=[True, True],
    )
    learning_rates_at_the_optimizer_steps = []
    step_of_the_optimizer = trainer.optimizer.step

    def recording_step(*arguments, **keyword_arguments):
        learning_rates_at_the_optimizer_steps.append(trainer.optimizer.param_groups[0]["lr"])
        return step_of_the_optimizer(*arguments, **keyword_arguments)

    trainer.optimizer.step = recording_step
    latent_guidance.train_vae(trainer, epochs=1, batch_size=2, kl_weight=0.0, prune=False)
    assert learning_rates_at_the_optimizer_steps == [1e-3]  # without a schedule the optimizer's rate stays

    trainer.learning_rate_schedule = lambda epochs_trained_so_far: 0.1 / epochs_trained_so_far
    # Two calls: the schedule counts the epochs of all calls, here the one above too.
    latent_guidance.train_vae(trainer, epochs=2, batch_size=2, kl_weight=0.0, prune=False)
    latent_guidance.train_vae(trainer, epochs=1, batch_size=2, kl_weight=0.0, prune=False)
    assert learning_rates_at_the_optimizer_steps[1:] == pytest.approx([0.1, 0.05, 0.1 / 3])


def _trainer_of_two_rules(seed_genomes, standardization, **build_options):
    torch.manual_seed(0)
    model, trainer = latent_guidance.build_vae(latent_dimension=8, learning_rate=1e-3, **build_options)
    rules = [seed_genomes["sgd"], seed_genomes["sign_sgd"]]
    trainer.add_data(
        [genome_to_graph_data(genome) for genome in rules],
        [latent_guidance.fitness_dictionary(genome, INVALID_SCORE, standardization) for genome in rules],
        invalid_flags=[True, True],
    )
    return rules, trainer


def _record_the_rates_of_every_optimizer_step(trainer):
    """From now on, each optimizer step of ``trainer`` appends the rates of all parameter groups to the list."""
    rates_of_every_step = []
    step_of_the_optimizer = trainer.optimizer.step

    def recording_step(*arguments, **keyword_arguments):
        rates_of_every_step.append([group["lr"] for group in trainer.optimizer.param_groups])
        return step_of_the_optimizer(*arguments, **keyword_arguments)

    trainer.optimizer.step = recording_step
    return rates_of_every_step


def test_the_schedule_sets_every_parameter_group_once_per_epoch_and_not_per_batch(seed_genomes, standardization):
    rules, trainer = _trainer_of_two_rules(seed_genomes, standardization)
    trainer.optimizer.add_param_group({"params": [torch.nn.Parameter(torch.zeros(1))], "lr": 5e-4})
    rates_of_every_step = _record_the_rates_of_every_optimizer_step(trainer)
    trainer.learning_rate_schedule = lambda epochs_trained_so_far: 0.1 / (1 + epochs_trained_so_far)
    # batch size 1: two optimizer steps per epoch, which share the rate of their epoch
    latent_guidance.train_vae(trainer, epochs=2, batch_size=1, kl_weight=0.0, prune=False)
    assert rates_of_every_step == [[0.1, 0.1], [0.1, 0.1], [0.05, 0.05], [0.05, 0.05]]


def test_resetting_the_kl_scheduler_does_not_reset_the_epochs_of_the_learning_rate_schedule(
    seed_genomes, standardization
):
    rules, trainer = _trainer_of_two_rules(seed_genomes, standardization)
    rates_of_every_step = _record_the_rates_of_every_optimizer_step(trainer)
    trainer.learning_rate_schedule = lambda epochs_trained_so_far: 0.1 / (1 + epochs_trained_so_far)
    latent_guidance.train_vae(trainer, epochs=2, batch_size=2, kl_weight=0.0, prune=False)
    trainer.configure_kl_scheduler(None, reset_state=True)
    latent_guidance.train_vae(trainer, epochs=1, batch_size=2, kl_weight=0.0, prune=False)
    assert [rates[0] for rates in rates_of_every_step] == pytest.approx([0.1, 0.05, 0.1 / 3])
    assert trainer.epochs_trained == 3


@pytest.mark.parametrize("refused_rate", [-1e-3, float("nan"), float("inf")])
def test_a_schedule_that_gives_a_negative_or_not_finite_rate_is_refused(seed_genomes, standardization, refused_rate):
    rules, trainer = _trainer_of_two_rules(seed_genomes, standardization)
    trainer.learning_rate_schedule = lambda epochs_trained_so_far: refused_rate
    with pytest.raises(ValueError, match="learning rate must be finite and not negative"):
        latent_guidance.train_vae(trainer, epochs=1, batch_size=2, kl_weight=0.0, prune=False)


def test_the_teacher_force_pass_rehearses_the_extra_graphs_together_with_the_stored_graphs(
    seed_genomes, standardization
):
    """No script calls OnlineTrainer.teacher_force_pass, so this test is the only code that runs it. With a batch
    larger than the data each epoch is one batch: the two stored rules, and in the second pass also the rule of
    ``extra_graphs``, which the pass takes as dictionaries in the format that the decoder returns."""
    _, trainer = _trainer_of_two_rules(seed_genomes, standardization)
    graph_count_and_weight_of_each_batch = []
    compute_reconstruction_losses = trainer._compute_reconstruction_losses

    def recording_reconstruction_losses(batch, *arguments, **keyword_arguments):
        graph_count_and_weight_of_each_batch.append((batch.num_graphs, keyword_arguments["teacher_force_weight"]))
        return compute_reconstruction_losses(batch, *arguments, **keyword_arguments)

    trainer._compute_reconstruction_losses = recording_reconstruction_losses
    graph_of_adam = genome_to_graph_data(seed_genomes["adam"])
    extra_graph = {key: graph_of_adam[key] for key in ("node_types", "edge_index", "node_attributes")}
    parameters_before = [parameter.detach().clone() for parameter in trainer.model.parameters()]
    trainer.teacher_force_pass(epochs=1, batch_size=8, teacher_force_weight=3.0, verbose=False)
    trainer.teacher_force_pass(
        epochs=1, batch_size=8, teacher_force_weight=3.0, verbose=False, extra_graphs=[extra_graph]
    )
    assert graph_count_and_weight_of_each_batch == [(2, 3.0), (3, 3.0)]
    assert any(
        not torch.equal(before, after.detach()) for before, after in zip(parameters_before, trainer.model.parameters())
    )


def _parameters_are_equal(first_parameters, second_parameters):
    return first_parameters.keys() == second_parameters.keys() and all(
        torch.equal(first_parameters[name], second_parameters[name]) for name in first_parameters
    )


def test_a_decoder_seed_gives_the_same_decoder_whatever_the_encoder():
    decoder_parameters = {}
    for decoder_seed in (None, 11):
        for message_passing in ("attention", "asynchronous"):
            torch.manual_seed(0)
            model, _ = latent_guidance.build_vae(
                latent_dimension=8, learning_rate=1e-3, message_passing=message_passing, decoder_seed=decoder_seed
            )
            decoder_parameters[decoder_seed, message_passing] = model.decoder.state_dict()
    assert _parameters_are_equal(decoder_parameters[11, "attention"], decoder_parameters[11, "asynchronous"])
    # without it the two encoders take different numbers of draws from the generator before the decoder
    assert not _parameters_are_equal(decoder_parameters[None, "attention"], decoder_parameters[None, "asynchronous"])


def test_the_optimizer_holds_the_attribute_embedding_from_the_start():
    model, trainer = latent_guidance.build_vae(latent_dimension=8, learning_rate=1e-3)
    embedding_weight = model.shared_attr_vocab.embedding.weight
    assert any(
        parameter is embedding_weight for group in trainer.optimizer.param_groups for parameter in group["params"]
    )
    for attribute_name in ("weight_sign", "weight_log10", "bias_sign", "bias_log10", "response"):
        assert attribute_name in model.shared_attr_vocab.name_to_index


def test_reconstruction_summary_counts_copies_as_exact(neat_config, seed_genomes, standardization):
    originals = [seed_genomes["sgd"], seed_genomes["momentum"], seed_genomes["sign_sgd"]]
    decoded = [
        _with_new_hidden_keys(originals[0], neat_config.genome_config),
        None,  # unreadable
        _with_new_hidden_keys(seed_genomes["sgd"], neat_config.genome_config),  # another rule came back
    ]
    with RuleEvaluator(make_problem_suite(FAMILIES, 1, 11), 4) as evaluator:
        summary = latent_guidance.reconstruction_summary(
            originals, decoded, [0, None, 2], evaluator, "final_validation", standardization
        )
    assert summary["rules"] == 3
    assert summary["readable_as_update_rule"] == 2
    assert summary["same_structure_ignoring_constants"] == 1
    assert summary["same_structure_without_repairs"] == 1
    assert summary["same_constants_to_one_decimal"] == 1
    assert summary["mean_repairs_per_readable_graph"] == pytest.approx(1.0)
    # in the order of the originals, so that two runs can be compared rule by rule
    assert summary["rule_keys"] == [genome.key for genome in originals]
    assert summary["same_structure_by_rule"] == [True, False, False]


def _momentum_without_the_input_of_its_first_state_output(seed_genomes, bias):
    """The momentum seed without its connection into next_state_0 (output key 1), whose bias is ``bias``."""
    genome = copy.deepcopy(seed_genomes["momentum"])
    del genome.connections[(5, 1)]
    genome.nodes[1].bias = bias
    return genome


def _reading_the_parameter_where_it_read_the_gradient(genome, genome_config):
    """The rule whose first edge, from the gradient pin to a weight node, leaves the parameter pin instead: its
    VAE graph has the node types of the rule's graph and one other edge."""
    graph = genome_to_graph_data(genome)
    edge_index = graph.edge_index.clone()
    assert int(edge_index[0, 0]) == INPUT_NAMES.index("gradient")
    edge_index[0, 0] = INPUT_NAMES.index("parameter")
    rewired, report = graph_to_genome(
        graph.node_types, edge_index, graph.node_attributes, genome_config, genome_key=78, first_hidden_key=6_000
    )
    assert sum(report.repairs.values()) == 0
    return rewired


def _applying_tanh_where_it_applied_the_identity(genome, genome_config):
    """The rule whose first sum node with the identity as activation applies tanh instead: its VAE graph has the
    edges of the rule's graph and one other node type."""
    graph = genome_to_graph_data(genome)
    type_index_by_name = register_update_rule_vocabulary()
    node_types = graph.node_types.clone()
    node_index = node_types.tolist().index(type_index_by_name["update_rule::node::sum::identity"])
    node_types[node_index] = type_index_by_name["update_rule::node::sum::tanh"]
    retyped, report = graph_to_genome(
        node_types, graph.edge_index, graph.node_attributes, genome_config, genome_key=79, first_hidden_key=7_000
    )
    assert sum(report.repairs.values()) == 0
    return retyped


def test_reconstruction_summary_tells_the_graph_of_a_rule_from_its_structure_form(
    neat_config, seed_genomes, standardization
):
    without_bias = _momentum_without_the_input_of_its_first_state_output(seed_genomes, 0.0)
    with_bias = _momentum_without_the_input_of_its_first_state_output(seed_genomes, 0.5)
    # A state output without input is the constant zero at bias 0, which the graph leaves out; the structure
    # form ignores biases and cannot tell the two rules apart.
    assert structure_form(without_bias) == structure_form(with_bias)
    graph_sizes = [
        (graph.node_types.numel(), graph.edge_index.size(1))
        for graph in map(genome_to_graph_data, (without_bias, with_bias))
    ]
    assert graph_sizes == [(14, 7), (16, 8)]
    sgd, adam = seed_genomes["sgd"], seed_genomes["adam"]
    rewired_sgd = _reading_the_parameter_where_it_read_the_gradient(sgd, neat_config.genome_config)
    sgd_graph, rewired_graph = latent_guidance.vae_graph(sgd), latent_guidance.vae_graph(rewired_sgd)
    assert rewired_graph[0] == sgd_graph[0] and rewired_graph[1] != sgd_graph[1]
    retyped_sgd = _applying_tanh_where_it_applied_the_identity(sgd, neat_config.genome_config)
    retyped_graph = latent_guidance.vae_graph(retyped_sgd)
    assert retyped_graph[1] == sgd_graph[1]
    assert [old != new for old, new in zip(sgd_graph[0], retyped_graph[0], strict=True)].count(True) == 1
    originals = [without_bias, sgd, adam, seed_genomes["lion"], sgd, seed_genomes["momentum"], sgd]
    decoded = [
        with_bias,
        _with_new_hidden_keys(sgd, neat_config.genome_config),
        _with_new_hidden_keys(adam, neat_config.genome_config),
        None,  # unreadable
        rewired_sgd,  # the node types of the original, another edge: the original's graph is a training graph
        _with_new_hidden_keys(sgd, neat_config.genome_config),  # a training graph decoded from another rule
        retyped_sgd,  # the edges of the original, another node type
    ]
    repair_counts = [0, 0, 2, None, 0, 0, 0]
    with RuleEvaluator(make_problem_suite(FAMILIES, 1, 11), 4) as evaluator:
        summary = latent_guidance.reconstruction_summary(
            originals,
            decoded,
            repair_counts,
            evaluator,
            "final_validation",
            standardization,
            training_graphs={sgd_graph},
        )
        summary_without_training_graphs = latent_guidance.reconstruction_summary(
            originals, decoded, repair_counts, evaluator, "final_validation", standardization
        )
    assert summary["same_structure_by_rule"] == [True, True, True, False, False, False, False]
    assert summary["same_graph_by_rule"] == [False, True, True, False, False, False, False]
    assert summary["same_graph"] == 2 and summary["same_graph_without_repairs"] == 1
    # the decoded graph counts, not the graph of the original
    assert summary["decoded_as_a_training_graph_by_rule"] == [False, True, False, False, False, True, False]
    assert summary["decoded_as_a_training_graph"] == 2
    assert {key: value for key, value in summary.items() if not key.startswith("decoded_as")} == (
        summary_without_training_graphs
    )


def test_the_default_split_holds_out_the_first_fifth_of_a_shuffle_as_before():
    rules = [object()] * 23  # the default split reads only the number of rules
    random.seed(5)
    held_out, training = latent_guidance.split_rule_indices(rules, by_graph=False)
    state_after_the_split = random.getstate()
    random.seed(5)
    order = list(range(23))
    random.shuffle(order)
    assert (held_out, training) == (order[:4], order[4:])
    assert random.getstate() == state_after_the_split


def _twin_of(genome, key):
    """The genome under another key with other weights: the same VAE graph and structure form."""
    twin = copy.deepcopy(genome)
    twin.key = key
    for connection in twin.connections.values():
        connection.weight *= 2.0
    return twin


def test_the_split_by_graph_holds_out_no_graph_and_no_structure_form_of_a_training_rule(seed_genomes):
    rules = list(seed_genomes.values()) + [
        _twin_of(seed_genomes["sgd"], 20),
        _momentum_without_the_input_of_its_first_state_output(seed_genomes, 0.0),
        _momentum_without_the_input_of_its_first_state_output(seed_genomes, 0.5),
    ]
    for key, genome in zip((21, 22), rules[-2:]):
        genome.key = key
    eligible = latent_guidance.rules_eligible_for_a_held_out_graph(rules)
    keys_of_the_eligible_rules = {rules[index].key for index in eligible}
    # sgd and its twin share a graph, the two momentum variants a structure form
    assert not keys_of_the_eligible_rules & {seed_genomes["sgd"].key, 20, 21, 22}
    assert seed_genomes["momentum"].key in keys_of_the_eligible_rules
    graphs = [latent_guidance.vae_graph(genome) for genome in rules]
    forms = [structure_form(genome) for genome in rules]
    held_out_sets = set()
    for random_seed in range(10):
        random.seed(random_seed)
        held_out, training = latent_guidance.split_rule_indices(rules, by_graph=True)
        state_after_the_split = random.getstate()
        assert len(held_out) == len(rules) // 5 and set(held_out) <= set(eligible)
        assert training == [index for index in range(len(rules)) if index not in held_out]
        assert not {graphs[index] for index in held_out} & {graphs[index] for index in training}
        assert not {forms[index] for index in held_out} & {forms[index] for index in training}
        # the held-out rules are the first fifth of a shuffle of the eligible rules, as with the default split
        random.seed(random_seed)
        shuffled = latent_guidance.rules_eligible_for_a_held_out_graph(rules)
        random.shuffle(shuffled)
        assert held_out == shuffled[: len(rules) // 5]
        assert random.getstate() == state_after_the_split
        held_out_sets.add(frozenset(held_out))
    assert len(held_out_sets) > 1
    random.seed(0)
    first_split = latent_guidance.split_rule_indices(rules, by_graph=True)
    random.seed(0)
    assert latent_guidance.split_rule_indices(rules, by_graph=True) == first_split
    copies_of_one_rule = [_twin_of(seed_genomes["sgd"], key) for key in range(30, 36)]
    with pytest.raises(ValueError, match="--split-by-graph holds out 1 rules, but only 0 of the 6 rules"):
        latent_guidance.split_rule_indices(copies_of_one_rule, by_graph=True)


def test_token_edit_distance_counts_the_node_tokens_to_insert_delete_or_replace():
    chain = ((0, 1, 2), ((0, 1), (1, 2)))
    assert latent_guidance.node_tokens(chain) == [(0, ()), (1, (0,)), (2, (1,))]
    other_type = ((0, 3, 2), ((0, 1), (1, 2)))
    other_edge = ((0, 1, 2), ((0, 1), (0, 2)))
    longer = ((0, 1, 2, 2), ((0, 1), (1, 2), (2, 3)))
    distance = latent_guidance.token_edit_distance
    tokens = latent_guidance.node_tokens
    assert distance(tokens(chain), tokens(chain)) == 0
    assert distance(tokens(chain), tokens(other_type)) == 1
    assert distance(tokens(chain), tokens(other_edge)) == 1
    assert distance(tokens(chain), tokens(longer)) == distance(tokens(longer), tokens(chain)) == 1
    assert distance([], tokens(longer)) == 4


def test_the_rule_record_names_the_twins_and_the_distances_of_the_held_out_rules(seed_genomes):
    sgd, adam, lion = seed_genomes["sgd"], seed_genomes["adam"], seed_genomes["lion"]
    train_rules = [sgd, seed_genomes["momentum"]]
    test_rules = [_twin_of(sgd, 20), adam]
    record = latent_guidance.rule_set_record(
        [*train_rules, *test_rules], seed_genomes, train_rules, test_rules, [], 0, by_graph=False
    )
    assert record["split"] == "random"
    assert record["test_rule_keys"] == [20, adam.key] and record["train_rule_keys"] == [
        sgd.key,
        record["train_rule_keys"][1],
    ]
    assert record["test_rule_has_a_training_graph_twin"] == [True, False]
    assert record["test_rules_with_a_training_graph_twin"] == 1
    assert record["test_rule_graph_sha256"][0] == record["train_rule_graph_sha256"][0]
    assert record["test_rule_graph_sha256"][0] == latent_guidance.vae_graph_sha256(latent_guidance.vae_graph(sgd))
    distances = record["test_rule_distance_to_the_nearest_scored_training_graph"]
    assert distances[0] == 0 and distances[1] >= 1
    assert record["test_rule_distance_to_the_nearest_unscored_training_graph"] == [None, None]
    assert record["unscored_training_rules"] == record["unscored_training_rule_attempts"] == 0
    assert record["tuned_seed_keys"] == [genome.key for genome in seed_genomes.values()]
    with_unscored_rules = latent_guidance.rule_set_record(
        [*train_rules, *test_rules], seed_genomes, train_rules, test_rules, [lion, adam], 7, by_graph=True
    )
    assert with_unscored_rules["split"] == "by_graph"
    assert with_unscored_rules["test_rule_distance_to_the_nearest_unscored_training_graph"][1] == 0
    assert with_unscored_rules["unscored_training_rules"] == 2
    assert with_unscored_rules["unscored_training_rule_attempts"] == 7
    assert with_unscored_rules["unscored_training_rule_keys"] == [lion.key, adam.key]
    # copies of the training graphs are unscored training graphs at the distance of the training graphs
    with_copies = latent_guidance.rule_set_record(
        [*train_rules, *test_rules], seed_genomes, train_rules, test_rules, [], 0, False, 2
    )
    assert with_copies["test_rule_distance_to_the_nearest_unscored_training_graph"] == distances
    assert with_copies["unscored_training_rules"] == 0 and with_copies["unscored_training_rule_keys"] == []


def _contents_of(genome):
    """Key, node genes and connection genes of a genome, as text."""
    return (
        genome.key,
        sorted(str(node) for node in genome.nodes.values()),
        sorted(str(connection) for connection in genome.connections.values()),
    )


def test_the_unscored_training_rules_are_new_to_the_vae_distinct_and_the_same_in_every_call(neat_config, seed_genomes):
    random.seed(1)
    rules = latent_guidance.build_rules(neat_config, seed_genomes, 20, 4)
    assert neat_config.genome_config.node_indexer is not None
    random.seed(123)
    state_before, counter_before = random.getstate(), repr(neat_config.genome_config.node_indexer)
    mutants, attempts = latent_guidance.make_unscored_training_rules(
        neat_config, seed_genomes, rules, 12, max_mutations=4, random_seed=2
    )
    # the draws after the call and the node keys of later mutations are those of a run without the call
    assert random.getstate() == state_before
    assert repr(neat_config.genome_config.node_indexer) == counter_before
    assert len(mutants) == 12 and 12 <= attempts <= 20 * 12
    graphs = [latent_guidance.vae_graph(genome) for genome in mutants]
    assert len(set(graphs)) == len(graphs)
    assert not set(graphs) & {latent_guidance.vae_graph(genome) for genome in rules}
    assert not {structure_form(genome) for genome in mutants} & {structure_form(genome) for genome in rules}
    keys = [genome.key for genome in mutants]
    first_key = latent_guidance.UNSCORED_RULE_FIRST_KEY
    assert keys == sorted(keys) and first_key <= keys[0] and keys[-1] == first_key + attempts - 1
    assert not set(keys) & {genome.key for genome in rules}
    # the same mutants from another state of the random module and another node counter
    random.seed(321)
    next(neat_config.genome_config.node_indexer)
    mutants_again, attempts_again = latent_guidance.make_unscored_training_rules(
        neat_config, seed_genomes, rules, 12, max_mutations=4, random_seed=2
    )
    assert attempts_again == attempts
    assert [canonical_form(genome) for genome in mutants_again] == [canonical_form(genome) for genome in mutants]
    assert [latent_guidance.vae_graph(genome) for genome in mutants_again] == graphs
    other_seed, _ = latent_guidance.make_unscored_training_rules(
        neat_config, seed_genomes, rules, 12, max_mutations=4, random_seed=3
    )
    assert [canonical_form(genome) for genome in other_seed] != [canonical_form(genome) for genome in mutants]


def _replay_of_the_unscored_training_rules(
    config, tuned_seeds, rules, count, max_mutations, random_seed, skip_repeated_graphs=True
):
    """The recipe of make_unscored_training_rules written out: the random module seeded with EXTRA_RULE_SEED_BASE
    plus ``random_seed``, keys from UNSCORED_RULE_FIRST_KEY by attempt, a mutant kept when its graph and its
    structure form are new to ``rules`` and, with ``skip_repeated_graphs``, its graph new to the mutants kept
    before it. Returns the mutants and the attempts made."""
    genome_config = latent_guidance.copy_of_the_genome_config(config.genome_config)
    rule_graphs = {latent_guidance.vae_graph(genome) for genome in rules}
    rule_forms = {structure_form(genome) for genome in rules}
    seed_list = list(tuned_seeds.values())
    mutants, mutant_graphs, attempts = [], [], 0
    state_before = random.getstate()
    random.seed(latent_guidance.EXTRA_RULE_SEED_BASE + random_seed)
    try:
        while len(mutants) < count:
            child = copy.deepcopy(random.choice(seed_list))
            child.key = latent_guidance.UNSCORED_RULE_FIRST_KEY + attempts
            attempts += 1
            for _ in range(random.randint(1, max_mutations)):
                child.mutate(genome_config)
            graph = latent_guidance.vae_graph(child)
            if graph in rule_graphs or structure_form(child) in rule_forms:
                continue
            if skip_repeated_graphs and graph in mutant_graphs:
                continue
            mutants.append(child)
            mutant_graphs.append(graph)
    finally:
        random.setstate(state_before)
    return mutants, attempts


def test_the_unscored_training_rules_follow_their_seed_and_skip_a_repeated_graph(neat_config, seed_genomes):
    rules = list(seed_genomes.values())
    # with one mutation each, an attempt among the first 42 repeats the graph of an earlier kept mutant
    with_repeats, _ = _replay_of_the_unscored_training_rules(
        neat_config, seed_genomes, rules, 12, 1, random_seed=1, skip_repeated_graphs=False
    )
    graphs_with_repeats = [latent_guidance.vae_graph(genome) for genome in with_repeats]
    assert len(set(graphs_with_repeats)) < len(graphs_with_repeats)
    mutants, attempts = latent_guidance.make_unscored_training_rules(
        neat_config, seed_genomes, rules, 12, 1, random_seed=1
    )
    replay, replay_attempts = _replay_of_the_unscored_training_rules(
        neat_config, seed_genomes, rules, 12, 1, random_seed=1
    )
    assert attempts == replay_attempts
    assert [_contents_of(genome) for genome in mutants] == [_contents_of(genome) for genome in replay]
    graphs = [latent_guidance.vae_graph(genome) for genome in mutants]
    assert len(set(graphs)) == len(graphs) == 12


def test_the_unscored_training_rules_repeat_their_genes_in_every_call(neat_config, seed_genomes):
    random.seed(1)
    rules = latent_guidance.build_rules(neat_config, seed_genomes, 15, 4)
    first_call = latent_guidance.make_unscored_training_rules(neat_config, seed_genomes, rules, 5, 4, random_seed=0)
    second_call = latent_guidance.make_unscored_training_rules(neat_config, seed_genomes, rules, 5, 4, random_seed=0)
    assert [_contents_of(genome) for genome in first_call[0]] == [_contents_of(genome) for genome in second_call[0]]
    assert first_call[1] == second_call[1]


def test_making_unscored_training_rules_stops_after_twenty_attempts_per_rule(neat_config, seed_genomes, monkeypatch):
    rules = list(seed_genomes.values())
    assert latent_guidance.make_unscored_training_rules(neat_config, seed_genomes, rules, 0, 4, random_seed=2) == (
        [],
        0,
    )
    random.seed(7)
    state_before = random.getstate()
    # every mutant then has the structure form of a scored rule
    monkeypatch.setattr(latent_guidance, "structure_form", lambda genome: "one form")
    with pytest.raises(ValueError, match="^60 attempts gave 0 of the 3 unscored training rules"):
        latent_guidance.make_unscored_training_rules(neat_config, seed_genomes, rules, 3, 4, random_seed=2)
    assert random.getstate() == state_before
    monkeypatch.undo()
    rule_with_a_key_of_the_range = _twin_of(seed_genomes["sgd"], latent_guidance.UNSCORED_RULE_FIRST_KEY + 5)
    with pytest.raises(ValueError, match="a scored rule has a key of the range"):
        latent_guidance.make_unscored_training_rules(
            neat_config, seed_genomes, rules + [rule_with_a_key_of_the_range], 3, 4, random_seed=2
        )


def _structure_decisions_wrong_from_the_logits(model, rules, monkeypatch):
    """Run teacher_forced_summary on ``rules`` and count the wrong stop, node-type and edge decisions of each
    rule from the logits of the decoder's stop and type heads and of its pairwise edge scorer."""
    logits_of_each_rule = []
    decode, pairwise_edge_logits = model.decode, model.decoder._pairwise_edge_logits

    def recording_decode(*arguments, **keyword_arguments):
        logits_of_each_rule.append({"stop": [], "type": [], "edge": []})
        return decode(*arguments, **keyword_arguments)

    def recording_pairwise_edge_logits(earlier_node_embeddings, new_node_embedding):
        edge_logits = pairwise_edge_logits(earlier_node_embeddings, new_node_embedding)
        logits_of_each_rule[-1]["edge"].append(edge_logits.detach().reshape(-1).clone())
        return edge_logits

    monkeypatch.setattr(model, "decode", recording_decode)
    monkeypatch.setattr(model.decoder, "_pairwise_edge_logits", recording_pairwise_edge_logits)
    hooks = [
        model.decoder.stop_head.register_forward_hook(
            lambda module, inputs, output: logits_of_each_rule[-1]["stop"].append(float(output.reshape(-1)[0]))
        ),
        model.decoder.type_head.register_forward_hook(
            lambda module, inputs, output: logits_of_each_rule[-1]["type"].append(output.detach().reshape(-1).clone())
        ),
    ]
    try:
        summary = latent_guidance.teacher_forced_summary(model, rules)
    finally:
        for hook in hooks:
            hook.remove()
    wrong_by_rule = []
    for genome, logits in zip(rules, logits_of_each_rule):
        graph = genome_to_graph_data(genome)
        node_types = graph.node_types.tolist()
        node_count = len(node_types)
        adjacency = torch.zeros(node_count, node_count, dtype=torch.bool)
        adjacency[graph.edge_index[0], graph.edge_index[1]] = True
        # one stop decision after each node and before the first, one type per node, edges into each later node
        assert len(logits["stop"]) == node_count + 1
        assert len(logits["type"]) == node_count == len(logits["edge"]) + 1
        wrong = sum(
            (logit > 0.0) != (emitted_nodes >= node_count) for emitted_nodes, logit in enumerate(logits["stop"])
        )
        wrong += sum(
            int(type_logits.argmax()) != node_type for type_logits, node_type in zip(logits["type"], node_types)
        )
        for target_node, edge_logits in enumerate(logits["edge"], start=1):
            wrong += int(((edge_logits > 0.0) != adjacency[:target_node, target_node]).sum())
        wrong_by_rule.append(int(wrong))
    return summary, wrong_by_rule


def test_structure_decisions_wrong_counts_the_wrong_teacher_forced_decisions_of_each_rule(seed_genomes, monkeypatch):
    torch.manual_seed(0)
    model, _ = latent_guidance.build_vae(latent_dimension=8, learning_rate=1e-3)
    rules = [seed_genomes[name] for name in ("sgd", "momentum", "adam", "lion")]
    summary, wrong_by_rule = _structure_decisions_wrong_from_the_logits(model, rules, monkeypatch)
    assert summary["structure_decisions_wrong_by_rule"] == wrong_by_rule
    assert summary["structure_decisions_wrong"] == sum(wrong_by_rule) > 0  # an untrained model errs
    assert summary["every_structure_decision_right_by_rule"] == [count == 0 for count in wrong_by_rule]


TYPES_THAT_ACT_OTHERWISE_IN_TRAINING_MODE = (
    torch.nn.modules.dropout._DropoutNd,
    torch.nn.modules.batchnorm._NormBase,  # batch and instance normalization
    torch.nn.LayerNorm,
    torch.nn.GroupNorm,
    torch.nn.LocalResponseNorm,
    torch.nn.RMSNorm,
) + tuple(getattr(geometric_normalization, name) for name in geometric_normalization.__all__)


@pytest.mark.parametrize("edge_decoder", ["pairwise", "recurrent"])
@pytest.mark.parametrize("message_passing", ["asynchronous", "attention"])
def test_the_model_holds_no_module_that_acts_otherwise_in_training_mode(seed_genomes, message_passing, edge_decoder):
    """teacher_forced_summary puts the decoder in training mode, in which alone it reads its targets; any other
    difference between the modes would change what it measures."""
    torch.manual_seed(0)
    model, _ = latent_guidance.build_vae(
        latent_dimension=8, learning_rate=1e-3, message_passing=message_passing, edge_decoder=edge_decoder
    )
    for module in model.modules():
        assert not isinstance(module, TYPES_THAT_ACT_OTHERWISE_IN_TRAINING_MODE), type(module).__name__
        dropout = getattr(module, "dropout", 0.0)
        assert not isinstance(dropout, (int, float)) or dropout == 0.0, type(module).__name__
    outputs_of_each_mode = []
    for mode in ("train", "eval"):
        getattr(model, mode)()
        with torch.no_grad():
            latents = []
            for genome in (seed_genomes["sgd"], seed_genomes["adam"]):
                graph = genome_to_graph_data(genome)
                batch_vector = torch.zeros(graph.node_types.numel(), dtype=torch.long)
                latents.append(
                    model.encode(
                        graph.node_types, graph.edge_index, [graph.node_attributes], batch_vector, num_graphs=1
                    )
                )
            means = torch.cat([mean for mean, _ in latents])
            decoded = model.decode(means, sample=False)
            graphs = decoded[0] if isinstance(decoded, tuple) else decoded
            fitness = model.fitness_predictor(means)
        outputs_of_each_mode.append((latents, repr(graphs), fitness))
    (train_latents, train_graphs, train_fitness), (eval_latents, eval_graphs, eval_fitness) = outputs_of_each_mode
    for (train_mean, train_log_variance), (eval_mean, eval_log_variance) in zip(train_latents, eval_latents):
        assert torch.equal(train_mean, eval_mean) and torch.equal(train_log_variance, eval_log_variance)
    assert train_graphs == eval_graphs
    assert all(torch.equal(first, second) for first, second in zip(train_fitness, eval_fitness))


def _trainer_of_three_rules(seed_genomes, standardization):
    torch.manual_seed(0)
    model, trainer = latent_guidance.build_vae(latent_dimension=8, learning_rate=1e-3)
    rules = [seed_genomes[name] for name in ("sgd", "momentum", "adam")]
    trainer.add_data(
        [genome_to_graph_data(genome) for genome in rules],
        [latent_guidance.fitness_dictionary(genome, INVALID_SCORE, standardization) for genome in rules],
        invalid_flags=[True, True, True],
    )
    return model, trainer, rules


@pytest.mark.parametrize("stop_loss_weight, node_count_penalties", [(1.0, (0.0, 0.0, 0.0)), (2.0, (0.5, 0.25, 2.0))])
def test_the_parts_of_the_reconstruction_losses_add_up_to_their_loss_terms(
    seed_genomes, standardization, stop_loss_weight, node_count_penalties
):
    _, trainer, _ = _trainer_of_three_rules(seed_genomes, standardization)
    trainer.decoder_stop_loss_weight = stop_loss_weight
    # teacher forcing decodes the target's number of nodes, so the penalties of missing, excess and empty graphs
    # count nothing in training
    (
        trainer.decoder_missing_node_penalty,
        trainer.decoder_excess_node_penalty,
        trainer.decoder_empty_penalty,
    ) = node_count_penalties
    trainer.add_unscored_graphs([genome_to_graph_data(seed_genomes["lion"])])
    steps = latent_guidance.train_vae(trainer, epochs=3, batch_size=2, kl_weight=0.0, prune=False)
    assert steps == 3 * 2 == trainer.optimizer_steps
    assert len(trainer.loss_part_history) == len(trainer.loss_history) == 3
    assert trainer.graph_count_history == [{"graphs": 4, "graphs_in_the_fitness_loss": 3}] * 3
    for loss_terms, loss_parts in zip(trainer.loss_history, trainer.loss_part_history):
        assert set(loss_parts) == {part for parts in RECONSTRUCTION_LOSS_PARTS.values() for part in parts}
        for term_index, term_name in enumerate(("adjacency_recon", "attribute_recon")):
            assert sum(loss_parts[part] for part in RECONSTRUCTION_LOSS_PARTS[term_name]) == pytest.approx(
                float(loss_terms[term_index]), rel=1e-5, abs=1e-6
            )
        # the teacher-forced losses carry the training; the comparison of 0/1 adjacencies stays near ln 2
        assert loss_parts["teacher_forced_stop_loss"] > 0 and loss_parts["teacher_forced_edge_loss"] > 0
        assert loss_parts["teacher_forced_node_type_loss"] > 0 and loss_parts["node_count_penalty_term"] == 0.0
        assert 0.5 < loss_parts["hard_edge_comparison_term"] < 1.0


def test_the_comparison_terms_of_the_reconstruction_losses_have_no_gradient(seed_genomes, standardization):
    _, trainer, rules = _trainer_of_three_rules(seed_genomes, standardization)
    graphs = [genome_to_graph_data(genome) for genome in rules]
    batch = Batch.from_data_list(graphs)
    shift = torch.tensor(0.5, requires_grad=True)
    decoded_graphs = []
    for graph in graphs:
        node_attributes = [
            {
                name: torch.as_tensor(value, dtype=torch.float).reshape(-1) + shift
                if not isinstance(value, str)
                else value
                for name, value in attributes.items()
            }
            for attributes in graph.node_attributes
        ]
        # the target graph with its last edge left out and every attribute value shifted by a parameter
        decoded_graphs.append(
            {
                "node_types": graph.node_types.tolist(),
                "edge_index": graph.edge_index[:, :-1],
                "node_attributes": node_attributes,
            }
        )
    loss_adjacency, loss_attributes = trainer._compute_reconstruction_losses(
        batch,
        decoded_graphs,
        None,
        group_node_attributes(batch.node_attributes, batch.batch),
        teacher_node_types=group_node_types(batch.node_types, batch.batch, batch.num_graphs),
    )
    parts = trainer.last_reconstruction_loss_parts
    assert parts["hard_edge_comparison_term"] > 0 and parts["attribute_value_comparison_term"] > 0
    assert float(loss_adjacency) == pytest.approx(parts["hard_edge_comparison_term"])
    assert float(loss_attributes) == pytest.approx(parts["attribute_value_comparison_term"])
    assert not loss_adjacency.requires_grad and not loss_attributes.requires_grad


def test_the_node_count_penalties_and_the_weighted_teacher_forced_losses_are_parts_of_the_loss_terms(
    seed_genomes, standardization
):
    _, trainer, rules = _trainer_of_three_rules(seed_genomes, standardization)
    trainer.decoder_missing_node_penalty, trainer.decoder_excess_node_penalty = 0.5, 0.25
    trainer.decoder_empty_penalty, trainer.decoder_stop_loss_weight = 2.0, 2.0
    graphs = [genome_to_graph_data(genome) for genome in rules]
    batch = Batch.from_data_list(graphs)
    sgd_graph, momentum_graph, adam_graph = graphs
    kept = sgd_graph.node_types.numel() - 1
    sgd_edges = sgd_graph.edge_index
    decoded_graphs = [
        # sgd without its last node
        {
            "node_types": sgd_graph.node_types.tolist()[:kept],
            "edge_index": sgd_edges[:, (sgd_edges < kept).all(dim=0)],
            "node_attributes": list(sgd_graph.node_attributes)[:kept],
        },
        # momentum with a node more
        {
            "node_types": momentum_graph.node_types.tolist() + momentum_graph.node_types.tolist()[-1:],
            "edge_index": momentum_graph.edge_index,
            "node_attributes": list(momentum_graph.node_attributes) + [{}],
        },
        # nothing for adam
        {"node_types": [], "edge_index": torch.zeros((2, 0), dtype=torch.long), "node_attributes": []},
    ]
    decoder_aux = {
        "node_tokens": 4,
        "node_loss": torch.tensor(2.0),
        "edge_tokens": 5,
        "edge_loss": torch.tensor(1.5),
        "attribute_tokens": 2,
        "loss": torch.tensor(1.0),
        "attr_value_tokens": 4,
        "attr_value_loss": torch.tensor(2.0),
        "attr_dim_tokens": 1,
        "attr_dim_loss": torch.tensor(0.25),
        "node_type_tokens": 10,
        "node_type_loss": torch.tensor(3.0),
    }
    target_attributes = group_node_attributes(batch.node_attributes, batch.batch)
    target_node_types = group_node_types(batch.node_types, batch.batch, batch.num_graphs)
    for decoded, penalty_sum in (
        # one missing node, one excess node, an empty graph whose nodes are all missing
        (decoded_graphs, 0.5 * 1 + 0.25 * 1 + 0.5 * adam_graph.node_types.numel() + 2.0 * 1),
        # nothing decoded: the empty penalty once
        ([], 3 * 2.0),
    ):
        loss_adjacency, loss_attributes = trainer._compute_reconstruction_losses(
            batch,
            decoded,
            decoder_aux,
            target_attributes,
            teacher_node_types=target_node_types,
            teacher_force_weight=0.5,
        )
        parts = trainer.last_reconstruction_loss_parts
        assert parts["node_count_penalty_term"] == pytest.approx(penalty_sum / 3)
        assert parts["teacher_forced_stop_loss"] == pytest.approx(2.0 * 2.0 / 4)
        assert parts["teacher_forced_edge_loss"] == pytest.approx(1.5 / 5)
        assert parts["teacher_forced_attribute_name_loss"] == pytest.approx(0.5 * 1.0 / 2)
        assert parts["teacher_forced_attribute_value_loss"] == pytest.approx(0.5 * 2.0 / 4)
        assert parts["teacher_forced_attribute_dimension_loss"] == pytest.approx(0.5 * 0.25 / 1)
        assert parts["teacher_forced_node_type_loss"] == pytest.approx(0.5 * 3.0 / 10)
        for loss_term, term_name in ((loss_adjacency, "adjacency_recon"), (loss_attributes, "attribute_recon")):
            assert float(loss_term) == pytest.approx(sum(parts[part] for part in RECONSTRUCTION_LOSS_PARTS[term_name]))


def test_latent_separation_names_the_rules_that_share_a_latent():
    latents = torch.tensor([[0.0, 0.0], [0.01, 0.0], [1.0, 0.0]])
    separation = latent_guidance.latent_separation(latents, ["adagrad", "rmsprop", "sgd"])
    assert separation["rules"] == 3
    assert separation["closest_pair"] == ["adagrad", "rmsprop"]
    assert separation["median_distance_between_two_rules"] == pytest.approx(0.99)
    assert separation["smallest_distance_relative_to_median"] == pytest.approx(0.01 / 0.99)
    assert separation["nearest_rule"]["sgd"]["rule"] == "rmsprop"
    assert separation["nearest_rule"]["sgd"]["distance_relative_to_median"] == pytest.approx(1.0)
    assert latent_guidance.latent_separation(latents[:1], ["adagrad"]) == {"rules": 1}
    # rules that all share one latent: the distances are reported as they are, not divided by zero
    same_latent = latent_guidance.latent_separation(torch.zeros(3, 2), ["a", "b", "c"])
    assert same_latent["smallest_distance_relative_to_median"] == 0.0


def test_node_budget_is_twice_the_largest_rule(seed_genomes):
    rules = [seed_genomes["sgd"], seed_genomes["momentum"]]
    largest = max(int(genome_to_graph_data(genome).node_types.numel()) for genome in rules)
    assert latent_guidance.node_budget(rules) == 2 * largest


@pytest.mark.parametrize("sample", [False, True])
def test_a_node_budget_below_the_smallest_rule_still_gives_every_input_pin_and_pads_no_node(sample, caplog):
    """``--max-decoded-nodes`` reaches the decoder as its node budget. Below SMALLEST_NODE_COUNT the node loop of
    GraphDecoder.forward stops early, and the decoder decodes the missing nodes one by one; padding, which adds
    nodes without edges and logs a warning, is then not needed."""
    torch.manual_seed(0)
    model, _ = latent_guidance.build_vae(latent_dimension=8, learning_rate=1e-3)
    model.eval()
    with caplog.at_level(logging.WARNING, logger="search_space_compression"), torch.no_grad():
        decoded = model.decode(torch.zeros(1, 8), sample=sample, max_nodes=2)
    graph = (decoded[0] if isinstance(decoded, tuple) else decoded)[0]
    assert graph["_max_nodes_hit"] is True
    pins = [(attributes.get("pin_role"), attributes.get("pin_slot_index")) for attributes in graph["node_attributes"]]
    assert len(pins) == SMALLEST_NODE_COUNT
    assert pins[: len(INPUT_NAMES)] == [("input", slot) for slot in range(len(INPUT_NAMES))]
    assert "Padding decoder output" not in caplog.text


SMALL_PROBLEM_ARGUMENTS = ["--config-file", str(CONFIG_PATH), "--meta-train-tasks", "1", "--steps", "4"]
EVALUATION_RUN_ARGUMENTS = ["--rules", "12", "--proposals", "2", "--parents", "2", "--max-decoded-nodes", "14"]


class EvaluationRun(NamedTuple):
    returned_summary: dict
    stored_summary: dict
    output_directory: Path
    # (file name, keys of the summary) of every write_partial_summary call, in the order of the calls
    partial_writes: list


@pytest.fixture(scope="module")
def evaluation_summary(tmp_path_factory):
    output_directory = tmp_path_factory.mktemp("latent_guidance")
    arguments = SMALL_PROBLEM_ARGUMENTS + ["--rules", "12", "--epochs", "1", "--proposals", "2", "--parents", "2"]
    arguments += ["--max-decoded-nodes", "14", "--latent-dimension", "8", "--output-dir", str(output_directory)]
    partial_writes = []
    write_partial_summary = latent_guidance.write_partial_summary

    def recording_write_partial_summary(args, summary_file_name, summary):
        partial_writes.append((summary_file_name, list(summary)))
        write_partial_summary(args, summary_file_name, summary)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(latent_guidance, "write_partial_summary", recording_write_partial_summary)
        returned_summary = latent_guidance.main(arguments)
    with open(output_directory / "summary.json") as summary_file:
        return EvaluationRun(returned_summary, json.load(summary_file), output_directory, partial_writes)


def test_evaluation_run_reports_every_section(evaluation_summary):
    returned_summary, stored_summary = evaluation_summary.returned_summary, evaluation_summary.stored_summary
    assert stored_summary["rules"] == returned_summary["rules"]
    rule_counts = stored_summary["rules"]
    assert rule_counts["total"] >= 10 and rule_counts["train"] + rule_counts["test"] == rule_counts["total"]
    assert stored_summary["optimizer_steps"] == rule_counts["train"]  # one pass at batch size 1
    assert stored_summary["active_latent_dimensions"] == 8  # no dimension is pruned unless asked for
    for split_name in ("train", "test"):
        assert stored_summary["teacher_forced_decisions"][split_name]["rules"] == rule_counts[split_name]
        assert stored_summary["reconstruction"][split_name]["rules"] == rule_counts[split_name]
    latent_separation = stored_summary["latent_separation_of_training_rules"]
    assert latent_separation["rules"] == rule_counts["train"]
    assert len(latent_separation["closest_pair"]) == 2 and "nearest_rule" not in latent_separation
    prediction = stored_summary["prediction"]
    assert set(prediction) == {"latent_fitness_head", "ridge_on_six_graph_features"}
    assert prediction["latent_fitness_head"]["test_rules"]["rules"] == rule_counts["test"]


def test_evaluation_run_records_each_rule_each_attribute_name_the_seeds_and_the_encoder(evaluation_summary):
    stored_summary, output_directory = evaluation_summary.stored_summary, evaluation_summary.output_directory
    assert stored_summary["encoder"] == {"message_passing": "asynchronous", "hidden_dimension": 32}
    seeds = stored_summary["seeds"]
    # no --training-seed was given (test_the_training_seed_defaults_to_the_random_seed uses another seed)
    assert seeds["random_seed"] == seeds["training_seed"] == 0
    assert seeds["decoder_seed"] == latent_guidance.derived_seed(0, latent_guidance.DECODER_SEED_PURPOSE)
    # the initial weights of the decoder and the draws of the training come from two different seeds
    assert seeds["seed_of_the_training_run"] != seeds["decoder_seed"]
    for split_name in ("train", "test"):
        teacher_forced = stored_summary["teacher_forced_decisions"][split_name]
        reconstruction = stored_summary["reconstruction"][split_name]
        rule_count = stored_summary["rules"][split_name]
        # one fixed order of the rules for both measures, so that two runs can be compared rule by rule
        assert len(teacher_forced["rule_keys"]) == rule_count
        assert teacher_forced["rule_keys"] == reconstruction["rule_keys"]
        by_rule = teacher_forced["every_structure_decision_right_by_rule"]
        assert len(by_rule) == rule_count
        assert sum(by_rule) == teacher_forced["rules_with_every_structure_decision_right"]
        same_structure = reconstruction["same_structure_by_rule"]
        assert len(same_structure) == rule_count
        assert sum(same_structure) == reconstruction["same_structure_ignoring_constants"]
        for attribute_name, values in teacher_forced["attribute_values_by_name"].items():
            assert attribute_name in latent_guidance.WEIGHT_ATTRIBUTE_NAMES + latent_guidance.COMPUTING_ATTRIBUTE_NAMES
            assert values["values_scored"] >= 0 and values["values_not_scored_for_type_mismatch"] >= 0
            if values["values_scored"]:
                assert 0.0 <= values["share_within_tolerance"] <= 1.0 and values["mean_absolute_error"] >= 0.0
    with open(output_directory / "partial_summary.json") as partial_file:
        partial_summary = json.load(partial_file)
    # rewritten after each stage: the last one before the proposals holds every stage up to the prediction
    for stage in ("teacher_forced_decisions", "reconstruction", "prediction"):
        assert partial_summary[stage] == stored_summary[stage]
    assert "proposal" not in partial_summary
    with open(output_directory / "run_start.json") as run_start_file:
        run_start = json.load(run_start_file)
    # each summary repeats the start time and the git state, so that it can be told from an earlier run's
    assert run_start == {"arguments": stored_summary["arguments"], **stored_summary["run_start"]}
    assert partial_summary["run_start"] == stored_summary["run_start"]
    assert set(stored_summary["run_start"]) == {"start_time", "git_commit", "git_diff_sha256"}
    assert datetime.fromisoformat(stored_summary["run_start"]["start_time"]).utcoffset().total_seconds() == 0


def test_evaluation_run_writes_a_partial_summary_after_each_stage(evaluation_summary):
    keys_added_by_each_write, keys_so_far = [], set()
    for summary_file_name, keys in evaluation_summary.partial_writes:
        assert summary_file_name == latent_guidance.SUMMARY_FILE_NAME
        keys_added_by_each_write.append(set(keys) - keys_so_far)
        keys_so_far = set(keys)
    assert keys_added_by_each_write == [
        {"arguments", "run_start", "seeds", "rules", "seconds"},  # after scoring, before the VAE is built
        {"encoder", "optimizer_steps", "active_latent_dimensions", "final_loss_terms"}  # after training
        | {"final_loss_parts", "training_items"},
        {"teacher_forced_decisions"},
        {"reconstruction", "latent_separation_of_training_rules"},
        {"prediction"},
    ]
    assert set(evaluation_summary.stored_summary) - keys_so_far == {"proposal"}
    assert set(evaluation_summary.stored_summary["seconds"]) == {"scoring_all_rules", "training_the_vae"}


def test_evaluation_run_compares_proposals_with_mutation(evaluation_summary):
    proposal = evaluation_summary.stored_summary["proposal"]
    decoded_arms = [
        "decoded_from_parent_latents",
        "decoded_from_perturbed_parent_latents",
        "decoded_after_descent_on_predicted_value",
        "decoded_from_samples_around_the_training_latents",
    ]
    mutation_arm = proposal["one_mutation_children_of_the_same_parents"]
    assert proposal["parents"] == 2
    assert proposal["decoded_from_parent_latents"]["proposed"] == 2
    for arm_name in decoded_arms[1:]:
        assert proposal[arm_name]["proposed"] == mutation_arm["proposed"] == 2
    for arm_name in decoded_arms + ["one_mutation_children_of_the_same_parents"]:
        arm = proposal[arm_name]
        assert arm["valid_optimizers"] <= arm["readable_as_update_rule"] <= arm["proposed"]
        assert arm["better_than_best_parent"] <= arm["valid_optimizers"]
    assert sum(part["children"] for part in mutation_arm["by_change"].values()) == mutation_arm["proposed"]


@pytest.mark.parametrize("edge_decoder", ["pairwise", "recurrent"])
def test_memorization_run_reports_history_and_reconstruction(tmp_path, monkeypatch, edge_decoder):
    checks_in_each_partial_write = []
    write_partial_summary = latent_guidance.write_partial_summary

    def recording_write_partial_summary(args, summary_file_name, summary):
        checks_in_each_partial_write.append(len(summary["history"]))
        write_partial_summary(args, summary_file_name, summary)

    monkeypatch.setattr(latent_guidance, "write_partial_summary", recording_write_partial_summary)
    arguments = SMALL_PROBLEM_ARGUMENTS + ["--memorize", "1", "--epochs", "2", "--check-every", "1"]
    arguments += ["--latent-dimension", "8", "--edge-decoder", edge_decoder, "--output-dir", str(tmp_path)]
    summary = latent_guidance.main(arguments)
    assert checks_in_each_partial_write == [1, 2]  # written after each check, not once at the end
    assert summary["arguments"]["edge_decoder"] == edge_decoder
    assert summary["rules"] == ["sgd"]
    assert [entry["epochs"] for entry in summary["history"]] == [1, 2]
    assert summary["optimizer_steps"] == 2
    assert summary["reconstruction"]["rules"] == 1
    assert set(summary["rules_with_the_same_structure_after_decoding"]) <= {"sgd"}
    assert summary["latent_separation"] == {"rules": 1}
    assert isinstance(summary["every_rule_came_back_without_repairs"], bool)
    assert set(summary["decoded_rules"]) == {"sgd"}
    assert math.isfinite(summary["seconds_training_the_vae"])
    assert (tmp_path / "memorization.json").exists()
    assert summary["encoder"] == {"message_passing": "asynchronous", "hidden_dimension": 32}
    assert set(summary["seeds"]) == {"random_seed", "training_seed", "decoder_seed", "seed_of_the_training_run"}
    with open(tmp_path / "partial_memorization.json") as partial_file:
        partial_summary = json.load(partial_file)
    assert [entry["epochs"] for entry in partial_summary["history"]] == [1, 2]
    with open(tmp_path / "run_start.json") as run_start_file:
        run_start = json.load(run_start_file)
    assert run_start == {"arguments": summary["arguments"], **summary["run_start"]}
    assert partial_summary["run_start"] == summary["run_start"]


LARGEST_RANDOM_SEED_OF_THE_DEFAULT_FAMILIES = latent_guidance.largest_random_seed(
    latent_guidance.DEFAULT_TRAINING_FAMILIES
)


@pytest.mark.parametrize(
    "refused_option",
    [
        ["--last-learning-rate-fraction", "0"],
        ["--last-learning-rate-fraction", "1.5"],
        ["--last-learning-rate-fraction", "nan"],
        ["--learning-rate", "0"],
        ["--learning-rate", "-0.001"],
        ["--learning-rate", "nan"],
        ["--learning-rate", "inf"],
        ["--encoder-hidden-dimension", "0"],
        ["--training-seed", "-1"],
        ["--training-seed", str(2**32)],
        ["--random-seed", str(2**32)],
        ["--random-seed", str(LARGEST_RANDOM_SEED_OF_THE_DEFAULT_FAMILIES + 1)],
        ["--unscored-training-rules", "-1"],
        ["--unscored-copies-per-training-rule", "-1"],
    ],
    ids=[
        "fraction_0",
        "fraction_1.5",
        "fraction_nan",
        "learning_rate_0",
        "learning_rate_-0.001",
        "learning_rate_nan",
        "learning_rate_inf",
        "hidden_dimension_0",
        "training_seed_-1",
        "training_seed_2**32",
        "random_seed_2**32",
        "random_seed_above_the_largest",
        "unscored_training_rules_-1",
        "unscored_copies_per_training_rule_-1",
    ],
)
def test_main_refuses_an_option_out_of_its_range_before_any_work(tmp_path, capsys, refused_option):
    output_directory = tmp_path / "run"
    # a small run, so that a missing check fails within seconds
    small_run = SMALL_PROBLEM_ARGUMENTS + EVALUATION_RUN_ARGUMENTS + ["--epochs", "1", "--latent-dimension", "8"]
    with pytest.raises(SystemExit) as exit_information:
        latent_guidance.main(small_run + refused_option + ["--output-dir", str(output_directory)])
    assert exit_information.value.code == 2
    error_message = capsys.readouterr().err
    assert refused_option[0] in error_message and "must be" in error_message
    assert not output_directory.exists()


def test_the_largest_random_seed_gives_problem_seeds_that_numpy_takes(tmp_path, monkeypatch):
    families = list(latent_guidance.DEFAULT_TRAINING_FAMILIES)
    largest_random_seed = LARGEST_RANDOM_SEED_OF_THE_DEFAULT_FAMILIES
    seed_bases = (latent_guidance.META_TRAIN_SEED_BASE, latent_guidance.SELECTION_SEED_BASE)
    for seed_base in seed_bases:
        assert len(make_problem_suite(families, 1, seed_base + largest_random_seed)) == len(families)
    with pytest.raises(ValueError):
        make_problem_suite(families, 1, max(seed_bases) + largest_random_seed + 1)
    arguments_of_the_run = []

    def recording_evaluation(args, config, run_start):
        arguments_of_the_run.append(args)
        return {}

    monkeypatch.setattr(latent_guidance, "run_evaluation", recording_evaluation)
    latent_guidance.main(
        SMALL_PROBLEM_ARGUMENTS + ["--random-seed", str(largest_random_seed), "--output-dir", str(tmp_path)]
    )
    assert [args.random_seed for args in arguments_of_the_run] == [largest_random_seed]


def test_the_training_seed_defaults_to_the_random_seed(tmp_path, monkeypatch):
    arguments_of_the_run = []

    def recording_memorization_check(args, config, run_start):
        arguments_of_the_run.append(args)
        return {}

    monkeypatch.setattr(latent_guidance, "run_memorization_check", recording_memorization_check)
    latent_guidance.main(
        SMALL_PROBLEM_ARGUMENTS + ["--memorize", "1", "--random-seed", "3", "--output-dir", str(tmp_path)]
    )
    [args] = arguments_of_the_run
    assert args.random_seed == 3 and args.training_seed == 3


@pytest.mark.parametrize("mode", ["memorize", "evaluate"])
def test_run_start_is_written_before_the_rules_are_scored(tmp_path, monkeypatch, mode):
    def failing_tune_seeds(*arguments, **keyword_arguments):
        raise RuntimeError("tuning the seed rules failed")

    monkeypatch.setattr(latent_guidance, "tune_seeds", failing_tune_seeds)
    run_arguments = ["--memorize", "1"] if mode == "memorize" else EVALUATION_RUN_ARGUMENTS
    with pytest.raises(RuntimeError, match="tuning the seed rules failed"):
        latent_guidance.main(SMALL_PROBLEM_ARGUMENTS + run_arguments + ["--output-dir", str(tmp_path)])
    with open(tmp_path / "run_start.json") as run_start_file:
        assert json.load(run_start_file)["arguments"]["output_dir"] == str(tmp_path)


@pytest.mark.parametrize(
    "failing_stage, keys_of_the_partial_summary",
    [
        ("build_vae", {"arguments", "run_start", "seeds", "rules", "seconds"}),
        (
            "reconstruction_summary",
            {"arguments", "run_start", "seeds", "rules", "seconds", "encoder", "optimizer_steps"}
            | {"active_latent_dimensions", "final_loss_terms", "final_loss_parts", "training_items"}
            | {"teacher_forced_decisions"},
        ),
    ],
)
def test_a_run_that_fails_leaves_the_partial_summary_of_the_stages_before(
    tmp_path, monkeypatch, failing_stage, keys_of_the_partial_summary
):
    def failing(*arguments, **keyword_arguments):
        raise RuntimeError(f"{failing_stage} failed")

    monkeypatch.setattr(latent_guidance, failing_stage, failing)
    with pytest.raises(RuntimeError, match=f"{failing_stage} failed"):
        latent_guidance.main(
            SMALL_PROBLEM_ARGUMENTS
            + EVALUATION_RUN_ARGUMENTS
            + ["--epochs", "1", "--latent-dimension", "8", "--output-dir", str(tmp_path)]
        )
    with open(tmp_path / "partial_summary.json") as partial_file:
        partial_summary = json.load(partial_file)
    assert set(partial_summary) == keys_of_the_partial_summary
    rule_counts = partial_summary["rules"]
    assert rule_counts["total"] >= 10 and rule_counts["train"] + rule_counts["test"] == rule_counts["total"]
    assert partial_summary["seconds"]["scoring_all_rules"] > 0
    assert not (tmp_path / "summary.json").exists()


@pytest.mark.parametrize(
    "option",
    [
        ["--split-by-graph"],
        ["--unscored-training-rules", "1"],
        ["--unscored-copies-per-training-rule", "1"],
        ["--stop-before-training"],
    ],
)
def test_a_memorization_check_refuses_the_options_of_the_evaluation_split(tmp_path, capsys, option):
    output_directory = tmp_path / "run"
    with pytest.raises(SystemExit) as exit_information:
        latent_guidance.main(
            SMALL_PROBLEM_ARGUMENTS + ["--memorize", "1"] + option + ["--output-dir", str(output_directory)]
        )
    assert exit_information.value.code == 2
    assert option[0] in capsys.readouterr().err
    assert not output_directory.exists()


def test_a_run_without_the_new_options_holds_out_a_random_fifth_and_trains_on_the_scored_rules_alone(
    evaluation_summary,
):
    summary = evaluation_summary.stored_summary
    rules = summary["rules"]
    train_count, test_count = rules["train"], rules["test"]
    assert rules["split"] == "random"
    assert rules["unscored_training_rules"] == rules["unscored_training_rule_attempts"] == 0
    assert rules["unscored_training_rule_keys"] == rules["unscored_training_rule_graph_sha256"] == []
    assert rules["test_rule_distance_to_the_nearest_unscored_training_graph"] == [None] * test_count
    assert rules["test_rule_keys"] == summary["teacher_forced_decisions"]["test"]["rule_keys"]
    assert rules["train_rule_keys"] == summary["teacher_forced_decisions"]["train"]["rule_keys"]
    assert len(rules["train_rule_graph_sha256"]) == train_count and len(rules["test_rule_graph_sha256"]) == test_count
    twins = rules["test_rule_has_a_training_graph_twin"]
    assert sum(twins) == rules["test_rules_with_a_training_graph_twin"]
    assert [distance == 0 for distance in rules["test_rule_distance_to_the_nearest_scored_training_graph"]] == twins
    assert summary["training_items"] == {
        "scored": train_count,
        "unscored": 0,
        "graphs_of_the_last_epoch": train_count,
        "graphs_in_the_fitness_loss_of_the_last_epoch": train_count,
    }
    for split_name in ("train", "test"):
        teacher_forced = summary["teacher_forced_decisions"][split_name]
        wrong_by_rule = teacher_forced["structure_decisions_wrong_by_rule"]
        assert sum(wrong_by_rule) == teacher_forced["structure_decisions_wrong"]
        assert [count == 0 for count in wrong_by_rule] == teacher_forced["every_structure_decision_right_by_rule"]
        reconstruction = summary["reconstruction"][split_name]
        assert sum(reconstruction["same_graph_by_rule"]) == reconstruction["same_graph"]
        assert reconstruction["same_graph_without_repairs"] <= reconstruction["same_graph"]
    assert "decoded_as_a_training_graph" not in summary["reconstruction"]["train"]
    decoded_as_a_training_graph = summary["reconstruction"]["test"]["decoded_as_a_training_graph_by_rule"]
    assert sum(decoded_as_a_training_graph) == summary["reconstruction"]["test"]["decoded_as_a_training_graph"]
    loss_parts = summary["final_loss_parts"]
    for term_index, term_name in enumerate(("adjacency_recon", "attribute_recon")):
        assert sum(loss_parts[part] for part in RECONSTRUCTION_LOSS_PARTS[term_name]) == pytest.approx(
            summary["final_loss_terms"][term_index], rel=1e-5, abs=1e-6
        )


def _items_of(trainer, fitness_mask):
    return [item for item in trainer.dataset + trainer.invalid_dataset if float(item.fitness_mask) == fitness_mask]


def _spy_on_the_unscored_rules_and_the_held_out_decodes(monkeypatch):
    """Record the unscored training rules and, for the reconstruction of the held-out rules (the second decoding
    at genome key 500 000), decode the first latent as a copy of the first unscored training rule; returns the
    record, whose ``held_out_decodes`` are the genomes that reconstruction_summary compares."""
    record = {"unscored_rules": [], "held_out_decodes": None}
    make_unscored_training_rules, decode_latents = (
        latent_guidance.make_unscored_training_rules,
        latent_guidance.decode_latents,
    )
    calls_at_the_reconstruction_key = []

    def recording_make_unscored_training_rules(*arguments, **keyword_arguments):
        mutants, attempts = make_unscored_training_rules(*arguments, **keyword_arguments)
        record["unscored_rules"] = list(mutants)
        return mutants, attempts

    def changing_decode_latents(model, latents, genome_config, first_genome_key, *arguments, **keyword_arguments):
        genomes, repair_counts = decode_latents(
            model, latents, genome_config, first_genome_key, *arguments, **keyword_arguments
        )
        if first_genome_key == 500_000:
            calls_at_the_reconstruction_key.append(first_genome_key)
            if len(calls_at_the_reconstruction_key) == 2:
                unscored_rule = copy.deepcopy(record["unscored_rules"][0])
                unscored_rule.key = first_genome_key
                genomes[0], repair_counts[0] = unscored_rule, 0
                record["held_out_decodes"] = list(genomes)
        return genomes, repair_counts

    monkeypatch.setattr(latent_guidance, "make_unscored_training_rules", recording_make_unscored_training_rules)
    monkeypatch.setattr(latent_guidance, "decode_latents", changing_decode_latents)
    return record


def test_a_run_with_unscored_training_items_trains_on_them_without_their_fitness(tmp_path, monkeypatch):
    record = _spy_on_the_builds_and_the_trainings(monkeypatch, tmp_path)
    decodes = _spy_on_the_unscored_rules_and_the_held_out_decodes(monkeypatch)
    summary = latent_guidance.main(
        SMALL_PROBLEM_ARGUMENTS
        + ["--rules", "20", "--proposals", "2", "--parents", "2", "--max-decoded-nodes", "14"]
        + ["--epochs", "2", "--batch-size", "4", "--latent-dimension", "8", "--split-by-graph"]
        + ["--unscored-training-rules", "3", "--unscored-copies-per-training-rule", "1"]
        + ["--output-dir", str(tmp_path)]
    )
    rules = summary["rules"]
    train_count, test_count = rules["train"], rules["test"]
    item_count = 2 * train_count + 3  # each training rule twice, the three unscored rules once
    assert summary["optimizer_steps"] == 2 * math.ceil(item_count / 4)
    [build] = record["builds"]
    assert len(build["rates_of_every_step"]) == summary["optimizer_steps"]
    assert summary["training_items"] == {
        "scored": train_count,
        "unscored": train_count + 3,
        "graphs_of_the_last_epoch": item_count,
        "graphs_in_the_fitness_loss_of_the_last_epoch": train_count,
    }
    trainer = build["trainer"]
    assert trainer.graph_count_history == [{"graphs": item_count, "graphs_in_the_fitness_loss": train_count}] * 2
    # the copies first, one per training rule in the order of the rules; then the unscored training rules
    unscored_items = _items_of(trainer, 0.0)
    copies, unscored_rule_items = unscored_items[:train_count], unscored_items[train_count:]
    assert [
        (item.node_types.tolist(), item.edge_index.tolist(), repr(item.node_attributes)) for item in copies
    ] == build["training_graphs"]
    assert all(torch.equal(item.y, torch.zeros_like(item.y)) for item in unscored_items)
    assert [
        latent_guidance.vae_graph_sha256(latent_guidance.vae_graph_of_data(item)) for item in unscored_rule_items
    ] == rules["unscored_training_rule_graph_sha256"]
    assert len(rules["unscored_training_rule_keys"]) == rules["unscored_training_rules"] == 3
    assert all(training["vocabulary_unchanged"] for training in record["trainings"])
    # no held-out graph among the graphs the VAE trained on
    assert rules["split"] == "by_graph" and rules["test_rules_with_a_training_graph_twin"] == 0
    held_out_graphs = set(rules["test_rule_graph_sha256"])
    assert not held_out_graphs & set(rules["train_rule_graph_sha256"])
    assert not held_out_graphs & set(rules["unscored_training_rule_graph_sha256"])
    distances = rules["test_rule_distance_to_the_nearest_scored_training_graph"]
    unscored_distances = rules["test_rule_distance_to_the_nearest_unscored_training_graph"]
    assert all(distance >= 1 for distance in distances + unscored_distances)
    # the copies are unscored training graphs: none is farther than the nearest scored training graph
    assert all(unscored <= scored for unscored, scored in zip(unscored_distances, distances))
    # the measures stay on the scored rules
    for split_name, rule_count in (("train", train_count), ("test", test_count)):
        assert summary["teacher_forced_decisions"][split_name]["rules"] == rule_count
        assert summary["teacher_forced_decisions"][split_name]["rule_keys"] == rules[f"{split_name}_rule_keys"]
    assert summary["latent_separation_of_training_rules"]["rules"] == train_count
    assert summary["reconstruction"]["test"]["rules"] == test_count
    # a held-out rule decoded as an unscored training rule is decoded as a training graph; the training graphs
    # are those of every item of the trainer, scored or not
    graphs_of_the_items = {
        latent_guidance.vae_graph_of_data(item) for item in trainer.dataset + trainer.invalid_dataset
    }
    decoded_as_a_training_graph = [
        genome is not None and latent_guidance.vae_graph(genome) in graphs_of_the_items
        for genome in decodes["held_out_decodes"]
    ]
    assert decoded_as_a_training_graph[0]
    reconstruction = summary["reconstruction"]["test"]
    assert reconstruction["decoded_as_a_training_graph_by_rule"] == decoded_as_a_training_graph
    assert reconstruction["decoded_as_a_training_graph"] == sum(decoded_as_a_training_graph)


def test_a_run_that_stops_before_training_records_the_rules_and_builds_no_vae(tmp_path, monkeypatch):
    def failing_build_vae(*arguments, **keyword_arguments):
        raise AssertionError("the VAE was built")

    monkeypatch.setattr(latent_guidance, "build_vae", failing_build_vae)
    summary = latent_guidance.main(
        SMALL_PROBLEM_ARGUMENTS
        + EVALUATION_RUN_ARGUMENTS
        + ["--unscored-training-rules", "2", "--stop-before-training", "--output-dir", str(tmp_path)]
    )
    assert set(summary) == {"arguments", "run_start", "seeds", "rules", "seconds"}
    assert summary["rules"]["unscored_training_rules"] == 2 <= summary["rules"]["unscored_training_rule_attempts"]
    with open(tmp_path / "summary.json") as summary_file:
        assert json.load(summary_file)["rules"] == summary["rules"]


class _Unwritable:
    def __str__(self):
        raise RuntimeError("cannot be written")


def test_an_interrupted_write_leaves_the_file_as_it_was_and_no_temporary_file(tmp_path):
    path = tmp_path / "partial_summary.json"
    latent_guidance.write_json(str(path), {"stage": 1})
    with pytest.raises(RuntimeError, match="cannot be written"):
        latent_guidance.write_json(str(path), {"stage": 2, "value": _Unwritable()})
    assert json.loads(path.read_text()) == {"stage": 1}
    assert list(tmp_path.iterdir()) == [path]


def _git(repository, *arguments):
    return subprocess.run(["git", *arguments], cwd=repository, capture_output=True, check=True).stdout


TRACKED_TEXT = "one\n\ntwo\nthree\n" + "".join(f"line {index}\n" for index in range(20))
# A change whose diff differs between the diff algorithms myers and histogram, and one whose diff differs with
# and without the indent heuristic: (text at the commit, text after the change).
TEXTS_OF_A_CHANGE_THAT_THE_ALGORITHM_SHOWS_ITS_OWN_WAY = (
    "c\nc\n{\nc\nb\n}\na\n{\na\nc\n",
    "{\nc\nc\nd\n{\nb\nc\nb\n}\na\n{\na\nc\n",
)
TEXTS_OF_A_CHANGE_THAT_THE_HEURISTIC_SHOWS_ITS_OWN_WAY = ("1\n2\na\n\nb\n3\n4\n", "1\n2\na\n\nb\na\n\nb\n3\n4\n")


@pytest.fixture
def repository_with_one_commit(tmp_path, monkeypatch):
    """A git repository with one commit of tracked.txt, moved.txt, algorithm.txt and heuristic.txt, and git
    settings of neither the user nor the system."""
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    for name in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_CONFIG_COUNT",
        "GIT_DIFF_OPTS",
        "GIT_EXTERNAL_DIFF",
    ):
        monkeypatch.delenv(name, raising=False)
    repository = tmp_path / "repository"
    repository.mkdir()
    _git(repository, "init", "-q")
    (repository / "tracked.txt").write_text(TRACKED_TEXT)
    (repository / "moved.txt").write_text("".join(f"moved {index}\n" for index in range(10)))
    (repository / "algorithm.txt").write_text(TEXTS_OF_A_CHANGE_THAT_THE_ALGORITHM_SHOWS_ITS_OWN_WAY[0])
    (repository / "heuristic.txt").write_text(TEXTS_OF_A_CHANGE_THAT_THE_HEURISTIC_SHOWS_ITS_OWN_WAY[0])
    _git(repository, "add", "tracked.txt", "moved.txt", "algorithm.txt", "heuristic.txt")
    _git(repository, "-c", "user.name=probe", "-c", "user.email=probe@example.invalid", "commit", "-q", "-m", "first")
    return repository


def test_git_state_hashes_the_staged_and_unstaged_changes_of_the_tracked_files(repository_with_one_commit):
    repository = repository_with_one_commit
    commit = _git(repository, "rev-parse", "HEAD").decode().strip()
    assert GIT_STATE_OF_THE_SCRIPT(str(repository)) == {"git_commit": commit, "git_diff_sha256": None}
    (repository / "untracked.txt").write_text("not covered\n")
    assert GIT_STATE_OF_THE_SCRIPT(str(repository)) == {"git_commit": commit, "git_diff_sha256": None}
    (repository / "staged.txt").write_text("staged\n")
    _git(repository, "add", "staged.txt")
    with_the_staged_file = GIT_STATE_OF_THE_SCRIPT(str(repository))
    assert with_the_staged_file["git_commit"] == commit and with_the_staged_file["git_diff_sha256"] is not None
    (repository / "tracked.txt").write_text(TRACKED_TEXT.replace("two", "TWO"))
    with_both_changes = GIT_STATE_OF_THE_SCRIPT(str(repository))
    assert with_both_changes["git_diff_sha256"] != with_the_staged_file["git_diff_sha256"]
    # what git diff prints with the settings of git itself and full object names
    expected_diff = _git(repository, "diff", "--full-index", "HEAD")
    assert with_both_changes["git_diff_sha256"] == hashlib.sha256(expected_diff).hexdigest()
    # the content of a binary file is covered, not only that it changed
    hashes_with_a_binary_file = []
    for content in (bytes(range(256)), bytes(reversed(range(256)))):
        (repository / "data.bin").write_bytes(content)
        _git(repository, "add", "data.bin")
        hashes_with_a_binary_file.append(GIT_STATE_OF_THE_SCRIPT(str(repository))["git_diff_sha256"])
    assert hashes_with_a_binary_file[0] != hashes_with_a_binary_file[1]


def test_git_state_does_not_depend_on_the_git_settings_that_its_diff_options_fix(
    repository_with_one_commit, tmp_path, monkeypatch
):
    repository = repository_with_one_commit
    # two changes 17 lines apart, a rename, a file name that git quotes, the changes of the two texts, and a
    # binary file (it holds NUL bytes)
    (repository / "tracked.txt").write_text(TRACKED_TEXT.replace("two", "TWO").replace("line 15", "line fifteen"))
    _git(repository, "mv", "moved.txt", "renamed.txt")
    (repository / "naïve.txt").write_text("a file name that git quotes\n")
    _git(repository, "add", "naïve.txt")
    (repository / "algorithm.txt").write_text(TEXTS_OF_A_CHANGE_THAT_THE_ALGORITHM_SHOWS_ITS_OWN_WAY[1])
    (repository / "heuristic.txt").write_text(TEXTS_OF_A_CHANGE_THAT_THE_HEURISTIC_SHOWS_ITS_OWN_WAY[1])
    (repository / "data.bin").write_bytes(bytes(index % 7 for index in range(4096)))
    _git(repository, "add", "data.bin")
    hash_with_the_settings_of_git = GIT_STATE_OF_THE_SCRIPT(str(repository))["git_diff_sha256"]
    (tmp_path / "order").write_text("tracked.txt\n")
    (tmp_path / "attributes").write_text("*.txt diff=numbered\n")
    settings_that_change_git_diff = {
        "diff.noprefix": "true",
        "diff.mnemonicPrefix": "true",
        "color.ui": "always",
        "core.abbrev": "12",
        "core.compression": "0",
        "diff.algorithm": "histogram",
        "diff.indentHeuristic": "false",
        "diff.context": "10",
        "diff.interHunkContext": "20",
        "diff.external": "echo",
        "diff.renames": "false",
        "diff.orderFile": str(tmp_path / "order"),
        "diff.suppressBlankEmpty": "true",
        "core.quotePath": "false",
        "core.attributesFile": str(tmp_path / "attributes"),
        "diff.numbered.textconv": "cat -n",
    }
    monkeypatch.setenv("GIT_CONFIG_COUNT", str(len(settings_that_change_git_diff)))
    for index, (key, value) in enumerate(settings_that_change_git_diff.items()):
        monkeypatch.setenv(f"GIT_CONFIG_KEY_{index}", key)
        monkeypatch.setenv(f"GIT_CONFIG_VALUE_{index}", value)
    monkeypatch.setenv("GIT_DIFF_OPTS", "--unified=10")
    monkeypatch.setenv("GIT_EXTERNAL_DIFF", "echo")
    assert hashlib.sha256(_git(repository, "diff", "HEAD")).hexdigest() != hash_with_the_settings_of_git
    assert GIT_STATE_OF_THE_SCRIPT(str(repository))["git_diff_sha256"] == hash_with_the_settings_of_git


def test_git_state_leaves_the_index_of_the_repository_alone(repository_with_one_commit):
    repository = repository_with_one_commit
    index_before = (repository / ".git" / "index").read_bytes()
    # a new modification time with the same content: git diff would write the refreshed time into the index
    status = os.stat(repository / "tracked.txt")
    os.utime(repository / "tracked.txt", ns=(status.st_atime_ns, status.st_mtime_ns + 10_000_000_000))
    GIT_STATE_OF_THE_SCRIPT(str(repository))
    assert (repository / ".git" / "index").read_bytes() == index_before


def test_git_state_of_a_directory_that_is_not_the_top_of_a_repository_is_unknown(repository_with_one_commit, tmp_path):
    # an untracked copy of code inside a repository: git would give it the commit of that repository
    copy_inside_the_repository = repository_with_one_commit / "copy"
    copy_inside_the_repository.mkdir()
    (copy_inside_the_repository / "code.py").write_text("print('copy')\n")
    outside_any_repository = tmp_path / "outside"
    outside_any_repository.mkdir()
    for directory in (copy_inside_the_repository, outside_any_repository):
        assert GIT_STATE_OF_THE_SCRIPT(str(directory)) == {"git_commit": None, "git_diff_sha256": None}


def _spy_on_the_builds_and_the_trainings(monkeypatch, output_directory):
    """Record what build_vae built and what each train_vae call found; returns the record."""
    record = {"builds": [], "trainings": []}
    build_vae, train_vae = latent_guidance.build_vae, latent_guidance.train_vae

    def recording_build_vae(*arguments, **keyword_arguments):
        model, trainer = build_vae(*arguments, **keyword_arguments)
        record["builds"].append(
            {
                "model": model,
                "trainer": trainer,
                "initial_decoder": copy.deepcopy(model.decoder.state_dict()),
                "initial_encoder": copy.deepcopy(model.graph_encoder.state_dict()),
                "rates_of_every_step": _record_the_rates_of_every_optimizer_step(trainer),
                "generator_state_at_every_step": _record_the_generator_state_at_every_optimizer_step(trainer),
                "training_graphs": _record_the_training_graphs(trainer),
            }
        )
        return model, trainer

    def recording_train_vae(trainer, *arguments, **keyword_arguments):
        vocabulary_before = dict(trainer.model.shared_attr_vocab.name_to_index)
        training = {
            "run_start_written": (output_directory / "run_start.json").exists(),
            "learning_rate_schedule": trainer.learning_rate_schedule,
            "generator_states": (random.getstate(), np.random.get_state(), torch.get_rng_state().clone()),
        }
        record["trainings"].append(training)
        optimizer_steps = train_vae(trainer, *arguments, **keyword_arguments)
        training["vocabulary_unchanged"] = trainer.model.shared_attr_vocab.name_to_index == vocabulary_before
        return optimizer_steps

    monkeypatch.setattr(latent_guidance, "build_vae", recording_build_vae)
    monkeypatch.setattr(latent_guidance, "train_vae", recording_train_vae)
    return record


def _record_the_generator_state_at_every_optimizer_step(trainer):
    generator_states = []
    step_of_the_optimizer = trainer.optimizer.step

    def recording_step(*arguments, **keyword_arguments):
        generator_states.append(torch.get_rng_state().clone())
        return step_of_the_optimizer(*arguments, **keyword_arguments)

    trainer.optimizer.step = recording_step
    return generator_states


def _record_the_training_graphs(trainer):
    training_graphs = []
    add_data = trainer.add_data

    def recording_add_data(graphs, *arguments, **keyword_arguments):
        training_graphs.extend(
            (graph.node_types.tolist(), graph.edge_index.tolist(), repr(graph.node_attributes)) for graph in graphs
        )
        return add_data(graphs, *arguments, **keyword_arguments)

    trainer.add_data = recording_add_data
    return training_graphs


@pytest.mark.parametrize("mode", ["memorize", "evaluate"])
def test_both_runs_hand_the_encoder_and_the_decay_to_the_model_and_the_trainer(tmp_path, monkeypatch, mode):
    record = _spy_on_the_builds_and_the_trainings(monkeypatch, tmp_path)
    if mode == "memorize":
        run_arguments = ["--memorize", "1", "--epochs", "4", "--check-every", "2"]
    else:
        run_arguments = EVALUATION_RUN_ARGUMENTS + ["--epochs", "4"]
    summary = latent_guidance.main(
        SMALL_PROBLEM_ARGUMENTS
        + run_arguments
        + ["--latent-dimension", "8", "--learning-rate", "0.01", "--last-learning-rate-fraction", "0.1"]
        + ["--message-passing", "attention", "--encoder-hidden-dimension", "12", "--output-dir", str(tmp_path)]
    )
    [build] = record["builds"]
    assert build["model"].graph_encoder.message_passing == "attention"
    assert build["model"].graph_encoder.lin_mu.in_features == 12
    assert summary["encoder"] == {"message_passing": "attention", "hidden_dimension": 12}
    assert record["trainings"] and all(training["run_start_written"] for training in record["trainings"])
    assert all(training["vocabulary_unchanged"] for training in record["trainings"])
    for training in record["trainings"]:
        schedule = training["learning_rate_schedule"]
        assert schedule is build["trainer"].learning_rate_schedule
        assert [schedule(epoch) for epoch in range(4)] == pytest.approx(
            [0.01 * 0.1 ** (epoch / 3) for epoch in range(4)]
        )
    rates_of_every_step = [rates[0] for rates in build["rates_of_every_step"]]
    steps_per_epoch = len(rates_of_every_step) // 4
    assert rates_of_every_step == pytest.approx(
        [0.01 * 0.1 ** (epoch / 3) for epoch in range(4) for _ in range(steps_per_epoch)]
    )


@pytest.mark.parametrize("mode", ["memorize", "evaluate"])
def test_two_training_seeds_train_on_the_same_rules_from_different_starts(tmp_path, monkeypatch, mode):
    if mode == "memorize":
        run_arguments = ["--memorize", "3", "--epochs", "1", "--check-every", "1"]
    else:
        run_arguments = EVALUATION_RUN_ARGUMENTS + ["--epochs", "1"]
    builds = []
    for training_seed in ("1", "2"):
        record = _spy_on_the_builds_and_the_trainings(monkeypatch, tmp_path / training_seed)
        summary = latent_guidance.main(
            SMALL_PROBLEM_ARGUMENTS
            + run_arguments
            + ["--latent-dimension", "8", "--random-seed", "3", "--training-seed", training_seed]
            + ["--output-dir", str(tmp_path / training_seed)]
        )
        assert summary["seeds"]["random_seed"] == 3 and summary["seeds"]["training_seed"] == int(training_seed)
        builds.append(record["builds"][0])
    first_run, second_run = builds
    assert first_run["training_graphs"] and first_run["training_graphs"] == second_run["training_graphs"]
    # The attribute vocabulary, which the encoder and the decoder share, is drawn before the decoder seed is
    # set and would make any two encoders and decoders differ; their own weights have to differ too.
    assert not _parameters_are_equal(
        _without_the_shared_vocabulary(first_run["initial_encoder"]),
        _without_the_shared_vocabulary(second_run["initial_encoder"]),
    )
    assert not _parameters_are_equal(
        _without_the_shared_vocabulary(first_run["initial_decoder"]),
        _without_the_shared_vocabulary(second_run["initial_decoder"]),
    )
    # batch order and noise follow the training seed from the first step on
    first_steps, second_steps = first_run["generator_state_at_every_step"], second_run["generator_state_at_every_step"]
    assert first_steps and second_steps and not torch.equal(first_steps[0], second_steps[0])


def _without_the_shared_vocabulary(state):
    return {name: tensor for name, tensor in state.items() if "shared_attr_vocab" not in name}


def _generator_states_after_seeding(seed):
    latent_guidance.seed_every_generator(seed)
    return random.getstate(), np.random.get_state(), torch.get_rng_state().clone()


def _generator_states_are_equal(first_states, second_states):
    (first_random, first_numpy, first_torch), (second_random, second_numpy, second_torch) = first_states, second_states
    return (
        first_random == second_random
        and all(np.array_equal(first, second) for first, second in zip(first_numpy, second_numpy))
        and torch.equal(first_torch, second_torch)
    )


@pytest.mark.parametrize("mode", ["memorize", "evaluate"])
def test_one_training_seed_gives_two_encoders_the_same_decoder_batch_order_and_noise(tmp_path, monkeypatch, mode):
    if mode == "memorize":
        run_arguments = ["--memorize", "3", "--epochs", "2", "--check-every", "2"]
    else:
        run_arguments = EVALUATION_RUN_ARGUMENTS + ["--epochs", "2"]
    builds, optimizer_steps_of_each_run = [], []
    seed_of_the_training_run = latent_guidance.derived_seed(5, latent_guidance.TRAINING_SEED_PURPOSE)
    for message_passing in ("attention", "asynchronous"):
        record = _spy_on_the_builds_and_the_trainings(monkeypatch, tmp_path / message_passing)
        summary = latent_guidance.main(
            SMALL_PROBLEM_ARGUMENTS
            + run_arguments
            + ["--latent-dimension", "8", "--message-passing", message_passing, "--training-seed", "5"]
            + ["--output-dir", str(tmp_path / message_passing)]
        )
        builds.append(record["builds"][0])
        optimizer_steps_of_each_run.append(summary["optimizer_steps"])
        # training starts right after the generators are seeded with the seed derived for it
        assert _generator_states_are_equal(
            record["trainings"][0]["generator_states"], _generator_states_after_seeding(seed_of_the_training_run)
        )
        # A string that training registers in the attribute vocabulary would draw its embedding row from
        # torch's generator at a step that depends on the predictions of the model.
        assert all(training["vocabulary_unchanged"] for training in record["trainings"])
    attention_run, asynchronous_run = builds
    assert _parameters_are_equal(attention_run["initial_decoder"], asynchronous_run["initial_decoder"])
    # the generator is in the same state at every optimizer step, so batches and noise are drawn alike
    attention_states, asynchronous_states = (
        attention_run["generator_state_at_every_step"],
        asynchronous_run["generator_state_at_every_step"],
    )
    assert len(attention_states) == len(asynchronous_states) == optimizer_steps_of_each_run[0] > 0
    assert optimizer_steps_of_each_run[0] == optimizer_steps_of_each_run[1]
    if mode == "memorize":
        assert len(attention_states) == 6  # 3 rules, batch size 1, 2 epochs
    assert all(torch.equal(first, second) for first, second in zip(attention_states, asynchronous_states))
