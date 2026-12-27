"""Tests of update_rule_records.py: the JSON records of genomes, scores and problems that evolve_update_rules.py
writes to candidates.json.gz and protocol.json and that scripts/explore_failed_selections.py writes to its record."""

from __future__ import annotations

import ast
import copy
import gzip
import json
import math
import pickle
import random

import numpy as np
import pytest
import torch
from conftest import REPOSITORY_ROOT
from update_rule_test_helpers import load_update_rule_config

import evolve_update_rules
import update_rule_records
from evolve_update_rules import json_ready, per_problem_score_vector, problem_digest, selection_value
from update_rule_evaluation import INVALID_SCORE, SCORE_FIELDS, TENSOR_FUNCTION_SETS, rule_content_key, score_rule
from update_rule_graph import (
    SEED_RECORD_ATTRIBUTES,
    UPDATE_SCALE_ATTRIBUTE,
    build_seed_genomes,
    describe_update_rule,
    rule_complexity,
    scale_learning_rate,
    scale_update,
    structure_signature,
)
from update_rule_problems import PROBLEM_FAMILIES, make_problem_suite
from update_rule_records import (
    LEAST_SQUARES,
    SCORE_RECORD_KEYS,
    TEACHER_STUDENT,
    content_key_sha256,
    genome_from_record,
    genome_record,
    problem_descriptors,
    rule_score_from_record,
    score_record,
    structure_signature_sha256,
)

EXPLORATION_RULES = REPOSITORY_ROOT / "results" / "update_rules_exploration" / "rules.json.gz"
EXPLORATION_NEW_SEARCHES = REPOSITORY_ROOT / "results" / "update_rules_exploration" / "new_searches"
SCORING_STEPS = 5


@pytest.fixture(scope="module")
def genome_config():
    return load_update_rule_config().genome_config


def _handed_over_genomes(genome_config):
    """One genome of every kind that a method hands over to selection, by kind."""
    seeds = build_seed_genomes(genome_config)
    grid_candidate = scale_learning_rate(seeds["adam"], 0.3)
    grid_candidate.seed_name = "adam"
    grid_candidate.learning_rate_factor = 0.3
    (trial,) = [
        genome
        for name, genome in build_seed_genomes(
            genome_config,
            learning_rates={"rmsprop": 0.004},
            hyperparameters={"rmsprop": {"decay": 0.8, "epsilon": 1e-7}},
        ).items()
        if name == "rmsprop"
    ]
    trial.seed_name = "rmsprop"
    random.seed(7)
    mutated = copy.deepcopy(seeds["momentum"])
    for _ in range(8):
        mutated.mutate(genome_config)
    mutated.fitness = 0.75
    with_disabled_connection = copy.deepcopy(seeds["nesterov"])
    next(iter(with_disabled_connection.connections.values())).enabled = False
    return {
        "grid candidate": grid_candidate,
        "random-search trial": trial,
        "mutated genome with a fitness": mutated,
        "retuned update scale": scale_update(seeds["lion"], 0.5),
        "disabled connection": with_disabled_connection,
    }


def _attributes(genome):
    return {name: getattr(genome, name) for name in (*SEED_RECORD_ATTRIBUTES, UPDATE_SCALE_ATTRIBUTE)}


def test_every_kind_of_handed_over_genome_survives_its_json_record(genome_config):
    for kind, genome in _handed_over_genomes(genome_config).items():
        record = genome_record(genome)
        assert tuple(record) == update_rule_records.GENOME_RECORD_KEYS, kind
        assert json.loads(json.dumps(record, allow_nan=False)) == record, kind
        rebuilt = genome_from_record(record)
        assert genome_record(rebuilt) == record, kind
        assert describe_update_rule(rebuilt) == describe_update_rule(genome), kind
        assert rule_content_key(rebuilt) == rule_content_key(genome), kind
        assert structure_signature(rebuilt) == structure_signature(genome), kind
        assert rule_complexity(rebuilt) == rule_complexity(genome), kind
        for name in (*SEED_RECORD_ATTRIBUTES, UPDATE_SCALE_ATTRIBUTE):
            assert hasattr(rebuilt, name) == hasattr(genome, name), (kind, name)
            if hasattr(genome, name):
                assert getattr(rebuilt, name) == getattr(genome, name), (kind, name)
        assert content_key_sha256(rebuilt) == content_key_sha256(genome), kind
        assert structure_signature_sha256(rebuilt) == structure_signature_sha256(genome), kind
    kinds = _handed_over_genomes(genome_config)
    assert genome_record(kinds["mutated genome with a fitness"])["fitness"] == 0.75
    retuned_attributes = genome_record(kinds["retuned update scale"])["attributes"]
    assert retuned_attributes["update_scale"] == 0.5 and retuned_attributes["seed_name"] == "lion"
    assert genome_record(kinds["grid candidate"])["attributes"]["learning_rate_factor"] == 0.3
    assert not all(connection[3] for connection in genome_record(kinds["disabled connection"])["connections"])


def test_genome_record_refuses_an_unknown_attribute_and_a_fitness_that_json_cannot_hold(genome_config):
    seed = build_seed_genomes(genome_config)["sgd"]
    with_unknown_attribute = copy.deepcopy(seed)
    with_unknown_attribute.note = "not a recorded attribute"
    with pytest.raises(ValueError, match="attributes that genome_record does not know"):
        genome_record(with_unknown_attribute)
    with_infinite_fitness = copy.deepcopy(seed)
    with_infinite_fitness.fitness = float("inf")
    with pytest.raises(ValueError):
        genome_record(with_infinite_fitness)


def _same_number(first, second) -> bool:
    return (math.isnan(first) and math.isnan(second)) or first == second


def _same_family_means(first, second) -> bool:
    return list(first) == list(second) and all(
        list(first[family]) == list(second[family])
        and all(_same_number(first[family][name], second[family][name]) for name in first[family])
        for family in first
    )


def test_a_score_record_holds_the_score_as_scored_and_rebuilds_it(genome_config):
    problems = make_problem_suite([TEACHER_STUDENT, LEAST_SQUARES], 2, 7005)
    seeds = build_seed_genomes(genome_config)
    scores = {
        "tuned seed": score_rule(seeds["adam"], TENSOR_FUNCTION_SETS, problems, SCORING_STEPS),
        "diverging rule": score_rule(
            scale_learning_rate(seeds["sgd"], 1.0e6), TENSOR_FUNCTION_SETS, problems, SCORING_STEPS
        ),
        "rule that changes no parameter": score_rule(
            scale_update(seeds["sgd"], 0.0), TENSOR_FUNCTION_SETS, problems, SCORING_STEPS
        ),
        "rule that cannot be run": INVALID_SCORE,
    }
    assert scores["tuned seed"].valid and any(scores["diverging rule"].per_problem_diverged)
    # it ends at the initial validation loss, a log ratio of exactly 0, which is not above it: the rule is invalid
    # only because it does not lower the validation loss on average
    unchanged = scores["rule that changes no parameter"]
    assert unchanged.per_problem_final_validation_log_ratio == [0.0] * len(problems)
    assert not unchanged.valid and not any(unchanged.per_problem_diverged)
    assert score_record(unchanged, 0.0)["per_problem_ends_above_initial_validation_loss"] == [False] * len(problems)
    for kind, score in scores.items():
        value = selection_value(score, "final_validation")
        record = score_record(score, value)
        assert tuple(record) == SCORE_RECORD_KEYS, kind
        read_back = json.loads(json.dumps(json_ready(record), allow_nan=False))
        rebuilt = rule_score_from_record(read_back)
        assert rebuilt.valid == score.valid, kind
        assert per_problem_score_vector(rebuilt) == per_problem_score_vector(score), kind
        assert rebuilt.per_problem_diverged == score.per_problem_diverged, kind
        assert _same_family_means(rebuilt.family_means, score.family_means), kind
        for field_name in SCORE_FIELDS:
            assert _same_number(getattr(rebuilt, field_name), getattr(score, field_name)), (kind, field_name)
        assert _same_number(selection_value(rebuilt, "final_validation"), value), kind
        assert read_back["selection_value"] == value, kind
        assert read_back["per_problem_ends_above_initial_validation_loss"] == [
            ratio > 0.0 for ratio in score.per_problem_final_validation_log_ratio
        ], kind
    invalid_record = score_record(INVALID_SCORE, 1.0)
    assert invalid_record["family_means"] == {} and invalid_record["per_problem_diverged"] == []
    assert all(values == [] for values in invalid_record["per_problem_log_ratios"].values())
    assert invalid_record["per_problem_ends_above_initial_validation_loss"] == []


def _random_states():
    return pickle.dumps((random.getstate(), np.random.get_state())), torch.get_rng_state()


def test_problem_descriptors_change_no_problem_and_no_random_state():
    problems = make_problem_suite(list(PROBLEM_FAMILIES), 2, 7006)
    pickles = [pickle.dumps(problem) for problem in problems]
    digests = [problem_digest(problem) for problem in problems]
    python_and_numpy_states, torch_state = _random_states()
    threads = torch.get_num_threads()
    descriptors = problem_descriptors(problems)
    assert _random_states()[0] == python_and_numpy_states and torch.equal(_random_states()[1], torch_state)
    assert torch.get_num_threads() == threads
    assert [pickle.dumps(problem) for problem in problems] == pickles
    assert [problem_digest(problem) for problem in problems] == digests
    assert all(parameter.grad is None for problem in problems for parameter in problem.model.parameters())
    assert len(descriptors) == len(problems)
    count_by_family = {}
    for problem, descriptor in zip(problems, descriptors):
        assert descriptor["family"] == problem.family
        assert descriptor["index_in_family"] == count_by_family.get(problem.family, 0)
        count_by_family[problem.family] = descriptor["index_in_family"] + 1
        assert descriptor["initial_validation_loss"] == problem.validation_loss(problem.initial_flat_parameters)
        if "input_dimension" in problem.details:
            assert descriptor["input_dimension"] == problem.details["input_dimension"]
        if problem.family == TEACHER_STUDENT:
            assert math.isfinite(descriptor["initial_validation_hessian_largest_eigenvalue"])
        else:
            assert "initial_validation_hessian_largest_eigenvalue" not in descriptor
        if problem.family == LEAST_SQUARES:
            assert descriptor["dimension"] == problem.details["dimension"]
            assert descriptor["training_loss_largest_hessian_eigenvalue"] == float(
                problem.details["training_loss_largest_hessian_eigenvalue"]
            )
    assert count_by_family == {family: 2 for family in PROBLEM_FAMILIES}
    json.dumps(descriptors, allow_nan=False)


def test_the_records_and_digests_are_those_of_the_committed_exploration_record():
    """Every genome of the exploration's export of the selected rules (rules.json.gz) and every candidate of its new
    searches (new_searches/*.json.gz), as the exploration wrote them with these functions before they moved here."""
    export = json.loads(gzip.decompress(EXPLORATION_RULES.read_bytes()))
    rule_count = 0
    for run in export["runs"]:
        assert run["rules"], run["run"]
        for rule_name, entry in run["rules"].items():
            genome = genome_from_record(entry["genome"])
            assert genome_record(genome) == entry["genome"], (run["run"], rule_name)
            assert content_key_sha256(genome) == entry["content_key_sha256"], (run["run"], rule_name)
            assert describe_update_rule(genome) == entry["rule"], (run["run"], rule_name)
            rule_count += 1
    new_search_paths = sorted(EXPLORATION_NEW_SEARCHES.glob("*.json.gz"))
    candidate_count = 0
    for path in new_search_paths:
        new_search = json.loads(gzip.decompress(path.read_bytes()))
        assert new_search["candidates"], path.name
        for entry in new_search["candidates"]:
            genome = genome_from_record(entry["genome"])
            assert genome_record(genome) == entry["genome"], (path.name, entry["index"])
            assert structure_signature_sha256(genome) == entry["structure_signature_sha256"], (
                path.name,
                entry["index"],
            )
            assert describe_update_rule(genome) == entry["rule"], (path.name, entry["index"])
            assert rule_complexity(genome) == entry["complexity"], (path.name, entry["index"])
            candidate_count += 1
    # the counts of the record: 23 runs with 506 selected rules, and 20 new searches with 200 candidates
    assert (len(export["runs"]), rule_count, len(new_search_paths), candidate_count) == (23, 506, 20, 200)


def test_the_module_imports_neither_the_search_nor_a_script():
    tree = ast.parse((REPOSITORY_ROOT / "update_rule_records.py").read_text(encoding="utf-8"))
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert imported == {
        "copy",
        "hashlib",
        "math",
        "collections",
        "typing",
        "torch",
        "neat.genes",
        "update_rule_evaluation",
        "update_rule_graph",
        "update_rule_problems",
    }
    assert evolve_update_rules.genome_record is genome_record
