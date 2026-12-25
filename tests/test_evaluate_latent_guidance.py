import copy
import importlib.util
import json
import math
import random
import warnings
from pathlib import Path

import neat
import numpy as np
import pytest
import torch

from update_rule_evaluation import INVALID_SCORE, LOG_RATIO_CAP, FamilyStandardization, RuleEvaluator
from update_rule_graph import UpdateRuleGenome, build_seed_genomes
from update_rule_problems import make_problem_suite
from update_rule_vae_bridge import genome_to_graph_data, graph_to_genome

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


SMALL_PROBLEM_ARGUMENTS = ["--config-file", str(CONFIG_PATH), "--meta-train-tasks", "1", "--steps", "4"]


@pytest.fixture(scope="module")
def evaluation_summary(tmp_path_factory):
    output_directory = tmp_path_factory.mktemp("latent_guidance")
    arguments = SMALL_PROBLEM_ARGUMENTS + ["--rules", "12", "--epochs", "1", "--proposals", "2", "--parents", "2"]
    arguments += ["--max-decoded-nodes", "14", "--latent-dimension", "8", "--output-dir", str(output_directory)]
    returned_summary = latent_guidance.main(arguments)
    with open(output_directory / "summary.json") as summary_file:
        return returned_summary, json.load(summary_file)


def test_evaluation_run_reports_every_section(evaluation_summary):
    returned_summary, stored_summary = evaluation_summary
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


def test_evaluation_run_compares_proposals_with_mutation(evaluation_summary):
    proposal = evaluation_summary[1]["proposal"]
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
def test_memorization_run_reports_history_and_reconstruction(tmp_path, edge_decoder):
    arguments = SMALL_PROBLEM_ARGUMENTS + ["--memorize", "1", "--epochs", "2", "--check-every", "1"]
    arguments += ["--latent-dimension", "8", "--edge-decoder", edge_decoder, "--output-dir", str(tmp_path)]
    summary = latent_guidance.main(arguments)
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
