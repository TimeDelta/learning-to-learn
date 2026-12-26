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

from update_rule_evaluation import INVALID_SCORE, LOG_RATIO_CAP, FamilyStandardization, RuleEvaluator
from update_rule_graph import INPUT_NAMES, UpdateRuleGenome, build_seed_genomes
from update_rule_problems import make_problem_suite
from update_rule_vae_bridge import SMALLEST_NODE_COUNT, genome_to_graph_data, graph_to_genome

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
    latent_guidance.train_vae(trainer, len(rules), epochs=1, batch_size=2, kl_weight=0.0, prune=False)
    assert learning_rates_at_the_optimizer_steps == [1e-3]  # without a schedule the optimizer's rate stays

    trainer.learning_rate_schedule = lambda epochs_trained_so_far: 0.1 / epochs_trained_so_far
    # Two calls: the schedule counts the epochs of all calls, here the one above too.
    latent_guidance.train_vae(trainer, len(rules), epochs=2, batch_size=2, kl_weight=0.0, prune=False)
    latent_guidance.train_vae(trainer, len(rules), epochs=1, batch_size=2, kl_weight=0.0, prune=False)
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
    latent_guidance.train_vae(trainer, len(rules), epochs=2, batch_size=1, kl_weight=0.0, prune=False)
    assert rates_of_every_step == [[0.1, 0.1], [0.1, 0.1], [0.05, 0.05], [0.05, 0.05]]


def test_resetting_the_kl_scheduler_does_not_reset_the_epochs_of_the_learning_rate_schedule(
    seed_genomes, standardization
):
    rules, trainer = _trainer_of_two_rules(seed_genomes, standardization)
    rates_of_every_step = _record_the_rates_of_every_optimizer_step(trainer)
    trainer.learning_rate_schedule = lambda epochs_trained_so_far: 0.1 / (1 + epochs_trained_so_far)
    latent_guidance.train_vae(trainer, len(rules), epochs=2, batch_size=2, kl_weight=0.0, prune=False)
    trainer.configure_kl_scheduler(None, reset_state=True)
    latent_guidance.train_vae(trainer, len(rules), epochs=1, batch_size=2, kl_weight=0.0, prune=False)
    assert [rates[0] for rates in rates_of_every_step] == pytest.approx([0.1, 0.05, 0.1 / 3])
    assert trainer.epochs_trained == 3


@pytest.mark.parametrize("refused_rate", [-1e-3, float("nan"), float("inf")])
def test_a_schedule_that_gives_a_negative_or_not_finite_rate_is_refused(seed_genomes, standardization, refused_rate):
    rules, trainer = _trainer_of_two_rules(seed_genomes, standardization)
    trainer.learning_rate_schedule = lambda epochs_trained_so_far: refused_rate
    with pytest.raises(ValueError, match="learning rate must be finite and not negative"):
        latent_guidance.train_vae(trainer, len(rules), epochs=1, batch_size=2, kl_weight=0.0, prune=False)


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
        {"encoder", "optimizer_steps", "active_latent_dimensions", "final_loss_terms"},  # after training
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
            | {"active_latent_dimensions", "final_loss_terms", "teacher_forced_decisions"},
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
