"""Tests of a whole run of evolve_update_rules.py: the files it writes, the order of its stages and the controls.

Most tests read the shared small run (``small_update_rule_run`` in conftest.py, arguments in
``SMALL_UPDATE_RULE_RUN_ARGUMENTS``): task seed and search seed 3, a population of 12, 24 rules per search, 5
and 8 steps, 1 meta-training, 1 selection, 2 held-out and 1 retuning problem per family and 4 candidates per
method.
"""

import argparse
import copy
import gzip
import json
import os
import pickle
import random
import re
import shlex
import shutil
import subprocess

import numpy as np
import pytest
import torch
import yaml
from conftest import SMALL_UPDATE_RULE_RUN_ARGUMENTS, load_script

import evolve_update_rules
import update_rule_evaluation
import update_rule_records
from evolve_update_rules import (
    CANDIDATE_KEYS,
    CANDIDATE_METHOD_KEYS,
    CANDIDATES_FILE_NAME,
    CANDIDATES_KEYS,
    FAILED_SELECTION_REASON,
    FILE_NAMES_BEFORE_THE_HELD_OUT_PROBLEMS,
    HELD_OUT_SEED_BASE,
    LARGEST_TASK_SEED,
    META_TRAIN_SEED_BASE,
    PER_PROBLEM_FILE_NAME,
    PER_PROBLEM_KEYS,
    PRIMARY_LEVEL,
    PROTOCOL_FILE_NAME,
    PROTOCOL_KEYS,
    RETUNING_SEED_BASE,
    RULES_FILE_NAME,
    RUN_FILE_NAMES,
    SEARCH_MODES,
    SELECTION_FILE_NAME,
    SELECTION_KEYS,
    SELECTION_SEED_BASE,
    SUMMARY_FILE_NAME,
    SUMMARY_KEYS,
    TASK_SEED_UPPER_BOUND,
    MetaTrainingSearches,
    ScoredRule,
    build_argument_parser,
    candidate_records_by_method,
    check_horizons,
    code_differences,
    code_expectation,
    code_state,
    draw_problem_sets,
    file_sha256,
    git_state,
    is_structurally_new,
    json_ready,
    load_neat_config,
    loaded_source_files,
    main,
    per_problem_score_vector,
    prepare_output_directory,
    primary_analysis_result,
    primary_analysis_specification,
    problem_digest,
    problem_families_by_set,
    protocol_arguments,
    resolve_arguments,
    selection_value,
)
from update_rule_evaluation import (
    SCORE_FIELDS,
    CodeChangedDuringRun,
    FamilyStandardization,
    RuleEvaluator,
    RuleScore,
    rule_content_key,
)
from update_rule_graph import (
    SEED_HYPERPARAMETER_RANGES,
    SEED_RULES,
    build_seed_genomes,
    describe_update_rule,
    rule_complexity,
    scale_learning_rate,
    scale_update,
    structure_signature,
    update_scale_of,
)
from update_rule_problems import (
    FAMILY_SEED_OFFSETS,
    PROBLEM_FAMILIES,
    STREAMING_POOL_STEPS,
    make_problem_suite,
    make_problems,
)
from update_rule_records import (
    SCORE_RECORD_KEYS,
    content_key_sha256,
    genome_from_record,
    genome_record,
    problem_descriptors,
    rule_score_from_record,
    structure_signature_sha256,
)
from update_rule_statistics import compare_candidate_with_baseline, holm_adjusted_p_values
from utility import REPOSITORY_ROOT

TASK_SEED = 3
POPULATION_SIZE = 12
RULES_PER_SEARCH = 24
SELECTION_CANDIDATES = 4
STEPS, LONG_HORIZON_STEPS = 5, 8
TRAINING_FAMILIES = ["teacher_student_streaming", "least_squares"]
HELD_OUT_FAMILIES = ["mixture_classification_streaming", "noisy_regression_full_batch"]
ALL_RULE_NAMES = set(SEED_RULES) | {name + "_random_search" for name in SEED_RULES} | {"evolved", "constants_only"}
UPDATE_RULE_MODULES = [
    "evolve_update_rules.py",
    "update_rule_evaluation.py",
    "update_rule_graph.py",
    "update_rule_problems.py",
    "update_rule_records.py",
    "update_rule_statistics.py",
]


def _reject_constant(name):
    raise AssertionError(f"the file holds the non-standard constant {name}")


def _read_json(path):
    with open(path) as handle:
        return json.load(handle, parse_constant=_reject_constant)


def _read_gzipped_json(path):
    with gzip.open(path, "rt") as handle:
        return json.load(handle, parse_constant=_reject_constant)


@pytest.fixture(scope="module")
def run_files(small_update_rule_run):
    directory = small_update_rule_run.output_directory
    with open(directory / RULES_FILE_NAME, "rb") as handle:
        rules = pickle.load(handle)
    return {
        "protocol": _read_json(directory / PROTOCOL_FILE_NAME),
        "selection": _read_json(directory / SELECTION_FILE_NAME),
        "summary": _read_json(directory / SUMMARY_FILE_NAME),
        "per_problem": _read_gzipped_json(directory / PER_PROBLEM_FILE_NAME),
        "candidates": _read_gzipped_json(directory / CANDIDATES_FILE_NAME),
        "rules": rules,
    }


@pytest.fixture(scope="module")
def seed_signatures():
    return {structure_signature(seed) for seed in build_seed_genomes(load_neat_config().genome_config).values()}


def _problem_set_of_every_digest(protocol):
    return {
        digest: set_name
        for set_name, record in protocol["problem_sets"].items()
        for digest in record["problem_digests"]
    }


def _problem_sets_of_event(event, protocol):
    problem_set_by_digest = _problem_set_of_every_digest(protocol)
    return {problem_set_by_digest[digest] for digest in event.problem_digests}


def _all_comparisons(summary):
    comparisons = dict(summary["comparison"])
    for family, family_comparison in summary["comparison_update_scale_retuned"].items():
        for horizon_name, horizon_comparison in family_comparison.items():
            comparisons[f"{horizon_name} retuned on {family}"] = horizon_comparison
    return comparisons


def _all_tests(comparison):
    """Every test of the comparison, those reported separately included."""
    for key in ("tests", "tests_reported_separately"):
        for candidate_name, candidate_tests in comparison[key].items():
            for family, family_tests in candidate_tests.items():
                for field_name, tests_of_field in family_tests.items():
                    for other_name, test in tests_of_field.items():
                        yield candidate_name, family, field_name, other_name, test


def _holm_families(comparison):
    """(key, candidate, family, score field) -> the tests of that Holm family, for both kinds of tests."""
    families = {}
    for key in ("tests", "tests_reported_separately"):
        for candidate_name, candidate_tests in comparison[key].items():
            for family, family_tests in candidate_tests.items():
                for field_name, tests_of_field in family_tests.items():
                    families[(key, candidate_name, family, field_name)] = tests_of_field
    return families


# --------------------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------------------
def test_the_files_have_the_documented_top_level_keys_and_the_summary_repeats_protocol_and_selection(run_files):
    assert tuple(run_files["protocol"]) == PROTOCOL_KEYS
    assert tuple(run_files["selection"]) == SELECTION_KEYS
    assert tuple(run_files["summary"]) == SUMMARY_KEYS
    assert run_files["summary"]["protocol"] == run_files["protocol"]
    assert run_files["summary"]["selection"] == run_files["selection"]
    assert set(run_files["per_problem"]) == {"comparison", "comparison_update_scale_retuned"}
    for comparison in run_files["per_problem"]["comparison"].values():
        assert tuple(comparison) == PER_PROBLEM_KEYS
    for family_comparison in run_files["per_problem"]["comparison_update_scale_retuned"].values():
        for comparison in family_comparison.values():
            assert tuple(comparison) == PER_PROBLEM_KEYS
    assert tuple(run_files["candidates"]) == CANDIDATES_KEYS
    for method in run_files["candidates"]["methods"].values():
        assert tuple(method) == CANDIDATE_METHOD_KEYS
        for candidate in method["candidates"]:
            assert tuple(candidate) == CANDIDATE_KEYS
            assert tuple(candidate["meta_training"]) == tuple(candidate["selection"]) == SCORE_RECORD_KEYS


# The hyperparameter names of the seed rules: keys of ``hyperparameters`` records.
HYPERPARAMETER_NAMES = {"learning_rate"} | {
    name for ranges_of_seed_rule in SEED_HYPERPARAMETER_RANGES.values() for name in ranges_of_seed_rule
}


def _is_a_data_key(key, rule_names):
    """Keys that are values (rule, family, field, mode, comparison, file and hyperparameter names, numbers and
    digests), not names of entries that the docstring has to name."""
    if key in rule_names or key in PROBLEM_FAMILIES or key in SCORE_FIELDS or key in SEARCH_MODES:
        return True
    if key in HYPERPARAMETER_NAMES or key.endswith(".py") or key in RUN_FILE_NAMES:
        return True
    if re.fullmatch(r"held_out_\d+_steps", key) or re.fullmatch(r"[0-9a-f]{64}", key):
        return True
    try:
        float(key)
    except ValueError:
        return False
    return True


def _undocumented_keys(record, rule_names, documented_names, path, found):
    if isinstance(record, dict):
        for key, value in record.items():
            if key not in documented_names and not _is_a_data_key(key, rule_names):
                found.setdefault(key, path)
            _undocumented_keys(value, rule_names, documented_names, f"{path}/{key}", found)
    elif isinstance(record, list):
        for value in record:
            _undocumented_keys(value, rule_names, documented_names, f"{path}[]", found)
    return found


def test_the_module_docstring_names_every_key_that_the_files_hold(run_files):
    documented_names = set(re.findall(r"``([A-Za-z_][A-Za-z0-9_]*)``", evolve_update_rules.__doc__))
    rule_names = set(run_files["rules"])
    undocumented = {}
    for file_name in ("protocol", "selection", "summary", "per_problem", "candidates"):
        for key, path in _undocumented_keys(run_files[file_name], rule_names, documented_names, file_name, {}).items():
            undocumented.setdefault(key, path)
    arguments = set(run_files["protocol"]["arguments"])
    undocumented = {key: path for key, path in undocumented.items() if not path.endswith("/arguments")}
    assert not undocumented, f"keys that the module docstring does not name, with where they are: {undocumented}"
    # the arguments are recorded under the names of the argument parser
    assert arguments - {"output_directory_name", "config_file_name"} <= set(
        vars(build_argument_parser().parse_args([]))
    )


def test_the_files_hold_only_numbers_that_json_defines(small_update_rule_run):
    directory = small_update_rule_run.output_directory
    for file_name in (PROTOCOL_FILE_NAME, SELECTION_FILE_NAME, SUMMARY_FILE_NAME):
        _read_json(directory / file_name)  # refuses NaN and infinity
    for file_name in (PER_PROBLEM_FILE_NAME, CANDIDATES_FILE_NAME):
        _read_gzipped_json(directory / file_name)


def test_the_protocol_records_the_arguments_without_paths(run_files, small_update_rule_run):
    arguments = run_files["protocol"]["arguments"]
    assert "output_dir" not in arguments and "config_file" not in arguments
    assert arguments["output_directory_name"] == small_update_rule_run.output_directory.name
    assert arguments["config_file_name"] == "neat-config-update-rules"
    assert not [value for value in arguments.values() if isinstance(value, str) and os.sep in value]
    assert (arguments["task_seed"], arguments["search_seed"]) == (TASK_SEED, TASK_SEED)
    assert arguments["rules_per_search"] == RULES_PER_SEARCH and arguments["population_size"] == POPULATION_SIZE
    assert run_files["protocol"]["largest_generation_count"] == 10 * RULES_PER_SEARCH // POPULATION_SIZE


def test_the_protocol_records_the_code_that_the_run_loaded(run_files):
    code = run_files["protocol"]["code"]
    assert set(UPDATE_RULE_MODULES) <= set(code["source_file_sha256"])
    assert not [path for path in code["source_file_sha256"] if path.startswith("tests")]
    for relative_path, sha256 in code["source_file_sha256"].items():
        assert sha256 == file_sha256(REPOSITORY_ROOT / relative_path), relative_path
    assert code["config_file_sha256"] == file_sha256(REPOSITORY_ROOT / "neat-config-update-rules")
    assert code["config_text"] == (REPOSITORY_ROOT / "neat-config-update-rules").read_text()
    assert set(code) >= {"git_commit", "git_changed_tracked_files", "git_untracked_files"}
    summary = run_files["summary"]
    assert summary["code_changed_during_run"] is False and summary["code_differences"] == []
    assert summary["code_at_end"] == code


def test_the_protocol_records_the_environment_without_a_path(run_files):
    environment = run_files["protocol"]["environment"]
    assert set(environment) == {
        "python",
        "torch",
        "numpy",
        "scipy",
        "neat_python",
        "platform",
        "neat_python_commit",
        "torch_cpu_capability",
        "torch_blas_info",
        "torch_lapack_info",
        "torch_mkl_version",
        "torch_mkldnn_version",
        "numpy_blas_name",
        "numpy_blas_version",
        "instruction_set_variables",
        "thread_count_variables",
        "cpu_model",
        "cpu_instruction_set_flags",
    }
    assert environment["torch_cpu_capability"] == torch.backends.cpu.get_cpu_capability()
    assert list(environment["instruction_set_variables"]) == list(evolve_update_rules.INSTRUCTION_SET_VARIABLES)
    assert list(environment["thread_count_variables"]) == list(evolve_update_rules.THREAD_COUNT_VARIABLES)
    for name, value in {**environment["instruction_set_variables"], **environment["thread_count_variables"]}.items():
        assert value == os.environ.get(name), name
    texts = [value for value in environment.values() if isinstance(value, str)]
    texts += [flag for flag in environment["cpu_instruction_set_flags"] or []]
    assert not [text for text in texts if "/" in text or str(REPOSITORY_ROOT) in text or text.startswith("~")]


def test_the_environment_record_keeps_the_entries_of_the_build_and_the_processor_and_no_path():
    config_text = (
        "PyTorch built with:\n"
        "  - Intel(R) oneAPI Math Kernel Library Version 2024.2-Product Build 20240605\n"
        "  - Intel(R) MKL-DNN v3.13.3\n"
        "  - Build settings: BLAS_INFO=mkl, CXX_COMPILER=/opt/compiler/bin/c++, LAPACK_INFO=mkl, TORCH_VERSION=2,\n"
    )
    assert evolve_update_rules.torch_build_description(config_text) == {
        "torch_blas_info": "mkl",
        "torch_lapack_info": "mkl",
        "torch_mkl_version": "Intel(R) oneAPI Math Kernel Library Version 2024.2-Product Build 20240605",
        "torch_mkldnn_version": "Intel(R) MKL-DNN v3.13.3",
    }
    with_paths = "  - Intel(R) Math Kernel Library in /opt/intel\n  - Build settings: BLAS_INFO=/opt/blas, \n"
    assert set(evolve_update_rules.torch_build_description(with_paths).values()) == {None}
    cpuinfo_text = (
        "processor\t: 0\nmodel name\t: A processor of the test\nflags\t\t: fpu sse sse2 ssse3 avx2 fma amx_tile lm\n\n"
        "processor\t: 1\nmodel name\t: Another processor\nflags\t\t: fpu avx512f\n"
    )
    assert evolve_update_rules.cpu_description(cpuinfo_text) == {
        "cpu_model": "A processor of the test",
        "cpu_instruction_set_flags": ["amx_tile", "avx2", "fma", "sse", "sse2", "ssse3"],
    }
    assert evolve_update_rules.cpu_description(None) == {"cpu_model": None, "cpu_instruction_set_flags": None}


# --------------------------------------------------------------------------------------------------
# Problem sets and the order of the stages
# --------------------------------------------------------------------------------------------------
def test_the_four_problem_sets_are_drawn_from_their_own_seeds(small_update_rule_run, run_files):
    assert [seed for _, _, seed in small_update_rule_run.problem_suite_calls] == [1003, 500003, 2000003, 3000003]
    assert [families for families, _, _ in small_update_rule_run.problem_suite_calls] == [
        TRAINING_FAMILIES,
        TRAINING_FAMILIES,
        TRAINING_FAMILIES + HELD_OUT_FAMILIES,
        HELD_OUT_FAMILIES,
    ]
    problem_sets = run_files["protocol"]["problem_sets"]
    assert list(problem_sets) == ["meta_training", "selection", "held_out", "retuning"]
    for (_, problems_per_family, seed), problems, record in zip(
        small_update_rule_run.problem_suite_calls, small_update_rule_run.problem_suite_results, problem_sets.values()
    ):
        # the file holds the seeds and problems of the calls, not numbers rebuilt from the constants
        assert record["seed"] == seed and record["problems_per_family"] == problems_per_family
        assert record["problem_digests"] == [problem_digest(problem) for problem in problems]


def test_the_four_problem_sets_share_no_problem(run_files):
    digests_by_set = {
        name: set(record["problem_digests"]) for name, record in run_files["protocol"]["problem_sets"].items()
    }
    for first, second in [("meta_training", "selection"), ("meta_training", "held_out"), ("selection", "held_out")]:
        assert not digests_by_set[first] & digests_by_set[second], (first, second)
    assert not digests_by_set["retuning"] & digests_by_set["held_out"]
    assert sum(len(record["problem_digests"]) for record in run_files["protocol"]["problem_sets"].values()) == (
        2 + 2 + 2 * 4 + 2
    )


def test_the_protocol_is_written_before_the_first_rule_is_scored(small_update_rule_run):
    first_event = small_update_rule_run.scoring_events[0]
    assert first_event.run_files_present == (PROTOCOL_FILE_NAME,)


def test_no_held_out_problem_is_scored_before_selection_and_rules_files_exist(small_update_rule_run, run_files):
    held_out_digests = set(run_files["protocol"]["problem_sets"]["held_out"]["problem_digests"])
    held_out_events = [
        event for event in small_update_rule_run.scoring_events if held_out_digests & set(event.problem_digests)
    ]
    assert held_out_events
    for event in held_out_events:
        assert {PROTOCOL_FILE_NAME, SELECTION_FILE_NAME, RULES_FILE_NAME, CANDIDATES_FILE_NAME} <= set(
            event.run_files_present
        )
        assert SUMMARY_FILE_NAME not in event.run_files_present


def test_each_stage_scores_the_problem_set_and_the_horizon_that_the_protocol_assigns_to_it(
    small_update_rule_run, run_files
):
    stages = []
    for event in small_update_rule_run.scoring_events:
        (problem_set,) = _problem_sets_of_event(event, run_files["protocol"])  # one set per batch
        stage = (problem_set, event.steps)
        if not stages or stages[-1] != stage:
            stages.append(stage)
    held_out_family_stages = [("retuning", STEPS), ("retuning", LONG_HORIZON_STEPS)]
    held_out_family_stages += [("held_out", STEPS), ("held_out", LONG_HORIZON_STEPS)]
    assert stages == [
        ("meta_training", STEPS),  # seed-rule tuning, random search and both evolutions
        ("selection", STEPS),  # selection
        # the check of the selected rules at the long horizon: training families, then held-out families
        ("selection", LONG_HORIZON_STEPS),
        ("retuning", LONG_HORIZON_STEPS),
        ("held_out", STEPS),
        ("held_out", LONG_HORIZON_STEPS),
        *held_out_family_stages,
        *held_out_family_stages,
    ]


# --------------------------------------------------------------------------------------------------
# Searches
# --------------------------------------------------------------------------------------------------
def test_the_random_search_and_both_evolutions_run_the_same_number_of_rules(run_files):
    summary = run_files["summary"]
    assert summary["random_search"]["rule_budget"] == summary["random_search"]["rules_run"] == RULES_PER_SEARCH
    assert sum(record["rules_run"] for record in summary["random_search"]["by_seed_rule"].values()) == RULES_PER_SEARCH
    assert set(summary["evolutions"]) == {"evolved", "constants_only"}
    for evolution in summary["evolutions"].values():
        assert evolution["rule_budget"] == evolution["rules_run"] == RULES_PER_SEARCH
        assert evolution["budget_reached"] is True
        assert evolution["rules_run_on_the_shared_evaluator"] <= evolution["rules_run"]
        assert sum(generation["new_rule_count"] for generation in evolution["history"]) == RULES_PER_SEARCH


def test_every_generation_is_one_species_and_is_scored_while_the_budget_lasts(run_files):
    for evolution in run_files["summary"]["evolutions"].values():
        history = evolution["history"]
        assert [generation["generation"] for generation in history] == list(range(evolution["generation_count"]))
        rules_run_so_far = 0
        for generation in history:
            assert generation["species_sizes"] == [POPULATION_SIZE]
            assert generation["population_size"] == POPULATION_SIZE
            assert generation["scored_genome_count"] + generation["unscored_genome_count"] == POPULATION_SIZE
            rules_run_so_far += generation["new_rule_count"]
            assert generation["rules_run_so_far"] == rules_run_so_far
        assert history[0]["new_rule_count"] == POPULATION_SIZE  # ten seed rules unchanged and two children
        assert all(generation["unscored_genome_count"] == 0 for generation in history[:-1])


def test_the_constants_only_evolution_keeps_the_structure_of_the_seed_rules(run_files, seed_signatures):
    evolution = run_files["summary"]["evolutions"]["constants_only"]
    assert all(generation["structurally_new_valid_genome_count"] == 0 for generation in evolution["history"])
    assert evolution["rule_is_structurally_new"] is False
    assert structure_signature(run_files["rules"]["constants_only"]) in seed_signatures


def test_structural_novelty_in_the_files_agrees_with_the_pickled_rules(run_files, seed_signatures):
    for name, rule in run_files["rules"].items():
        assert run_files["selection"]["methods"][name]["is_structurally_new"] == is_structurally_new(
            rule, seed_signatures
        ), name
    for name, evolution in run_files["summary"]["evolutions"].items():
        assert evolution["rule_is_structurally_new"] == run_files["selection"]["methods"][name]["is_structurally_new"]


# --------------------------------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------------------------------
def test_every_method_hands_over_at_most_the_same_number_of_candidates_and_each_is_scored(run_files):
    methods = run_files["selection"]["methods"]
    assert set(methods) == ALL_RULE_NAMES
    for name, record in methods.items():
        assert 1 <= record["candidate_count"] <= SELECTION_CANDIDATES, name
        assert (
            len(record["selection_values"]) == len(record["valid_on_selection_problems"]) == record["candidate_count"]
        )
        assert record["distinct_score_count_on_selection_problems"] <= record["candidate_count"]
        assert record["valid_candidate_count"] == sum(record["valid_on_selection_problems"])
        assert record["no_candidate_valid"] == (record["valid_candidate_count"] == 0)
        if not record["no_candidate_valid"]:
            assert record["valid_on_selection_problems"][record["selected_candidate_index"]]
            valid_values = [
                value
                for value, valid in zip(record["selection_values"], record["valid_on_selection_problems"])
                if valid
            ]
            assert record["selected_selection_value"] == min(valid_values)
    # the learning-rate grid hands over as many candidates as the evolutions, not a number of its own
    for name in SEED_RULES:
        assert methods[name]["candidate_count"] == SELECTION_CANDIDATES
        assert run_files["summary"]["seed_rule_tuning"][name]["candidate_count_handed_to_selection"] == (
            SELECTION_CANDIDATES
        )
    for name in ("evolved", "constants_only"):
        assert methods[name]["candidate_count"] == SELECTION_CANDIDATES
        assert methods[name]["distinct_score_count_on_selection_problems"] == SELECTION_CANDIDATES


def test_the_best_tuned_seed_rule_is_the_tuned_rule_with_the_lowest_selection_value(run_files):
    selection = run_files["selection"]
    tuned_names = list(SEED_RULES) + [name + "_random_search" for name in SEED_RULES]
    valid_names = [name for name in tuned_names if not selection["methods"][name]["no_candidate_valid"]]
    best = min(valid_names, key=lambda name: selection["methods"][name]["selected_selection_value"])
    assert selection["best_tuned_seed"]["rule"] == best
    assert selection["best_tuned_seed"]["rules_considered"] == tuned_names
    assert selection["primary_candidate"] == {"rule": "evolved", "available": True, "valid_on_selection_problems": True}


def test_the_selected_rules_are_checked_at_the_long_horizon_before_the_held_out_problems(run_files):
    check = run_files["selection"]["long_horizon_check"]
    assert check["steps"] == LONG_HORIZON_STEPS and check["problem_set"] == "selection"
    assert set(check["rules"]) == ALL_RULE_NAMES and check["families"] == TRAINING_FAMILIES
    assert check["rules_not_valid"] == [name for name, record in check["rules"].items() if not record["valid"]]
    for name, record in check["rules"].items():
        assert record["valid"] is all(record["valid_by_family"].values())
    rules_not_valid = set(check["rules_not_valid"])
    rules_not_valid |= set(run_files["selection"]["long_horizon_check_on_retuning_problems"]["rules_not_valid"])
    long_comparison = run_files["summary"]["comparison"][f"held_out_{LONG_HORIZON_STEPS}_steps"]
    assert long_comparison["rules_not_valid_before_held_out_scoring"] == [
        name for name in long_comparison["rules"] if name in rules_not_valid
    ]
    for name, rule_row in long_comparison["rules"].items():
        assert rule_row["valid_before_held_out_scoring"] == (name not in rules_not_valid)
    short_comparison = run_files["summary"]["comparison"][f"held_out_{STEPS}_steps"]
    assert short_comparison["rules_not_valid_before_held_out_scoring"] == [
        name for name, record in run_files["selection"]["methods"].items() if record["no_candidate_valid"]
    ]


# --------------------------------------------------------------------------------------------------
# Comparisons
# --------------------------------------------------------------------------------------------------
def test_every_comparison_runs_at_the_horizon_that_its_name_states(run_files):
    summary = run_files["summary"]
    expected_names = {f"held_out_{STEPS}_steps", f"held_out_{LONG_HORIZON_STEPS}_steps"}
    assert set(summary["comparison"]) == expected_names
    assert set(summary["comparison_update_scale_retuned"]) == set(HELD_OUT_FAMILIES)
    for family_comparison in summary["comparison_update_scale_retuned"].values():
        assert set(family_comparison) == expected_names
    for name, comparison in _all_comparisons(summary).items():
        assert f"held_out_{comparison['steps']}_steps" == name.split()[0]


def test_comparisons_are_made_within_families_and_have_no_pooled_group(run_files):
    summary = run_files["summary"]
    for comparison in summary["comparison"].values():
        assert comparison["families"] == TRAINING_FAMILIES + HELD_OUT_FAMILIES
        assert comparison["claim_families"] == TRAINING_FAMILIES
        for candidate_tests in comparison["tests"].values():
            assert set(candidate_tests) == set(comparison["families"])
    for family, family_comparison in summary["comparison_update_scale_retuned"].items():
        for comparison in family_comparison.values():
            assert comparison["families"] == [family] and comparison["claim_families"] == [family]


def test_the_tests_are_those_of_the_per_problem_values_in_the_compressed_file(run_files):
    summary_comparison = run_files["summary"]["comparison"][f"held_out_{STEPS}_steps"]
    per_problem = run_files["per_problem"]["comparison"][f"held_out_{STEPS}_steps"]
    problem_families = per_problem["problem_families"]
    assert len(problem_families) == 2 * len(TRAINING_FAMILIES + HELD_OUT_FAMILIES)
    indices = [index for index, family in enumerate(problem_families) if family == "least_squares"]
    field_name = "final_validation_log_ratio"
    candidate_values = [per_problem["per_problem_log_ratios"]["evolved"][field_name][index] for index in indices]
    for other_name in ("sgd", "constants_only"):
        other_values = [per_problem["per_problem_log_ratios"][other_name][field_name][index] for index in indices]
        stored = dict(summary_comparison["tests"]["evolved"]["least_squares"][field_name][other_name])
        for added_key in (
            "discordant_count_candidate_ends_above_initial",
            "discordant_count_other_ends_above_initial",
            "holm_adjusted_one_sided_p_candidate_lower",
            "holm_family_size",
        ):
            stored.pop(added_key)
        recomputed = json.loads(
            json.dumps(evolve_update_rules.json_ready(compare_candidate_with_baseline(candidate_values, other_values)))
        )
        assert stored == recomputed


def test_every_test_carries_its_holm_adjustment_over_the_other_rules_of_its_kind(run_files):
    for comparison_name, comparison in _all_comparisons(run_files["summary"]).items():
        other_rules_by_test_family = {}
        for (key, candidate_name, family, field_name), tests_of_field in _holm_families(comparison).items():
            tests = list(tests_of_field.values())
            expected = holm_adjusted_p_values(
                [test["signed_rank_test"]["one_sided_p_candidate_lower"] for test in tests]
            )
            assert [test["holm_adjusted_one_sided_p_candidate_lower"] for test in tests] == pytest.approx(expected)
            assert all(test["holm_family_size"] == len(tests) for test in tests)
            other_rules = other_rules_by_test_family.setdefault((candidate_name, family, field_name), [])
            other_rules += list(tests_of_field)
        # the tests and those reported separately together hold every other rule once
        for (candidate_name, family, field_name), other_rules in other_rules_by_test_family.items():
            assert sorted(other_rules) == sorted(ALL_RULE_NAMES - {candidate_name}), (
                comparison_name,
                family,
                field_name,
            )


def test_at_the_long_horizon_the_rules_that_failed_the_check_in_a_family_are_tested_apart_there(run_files):
    summary = run_files["summary"]
    separately_reported_test_count = 0
    for comparison_name, comparison in _all_comparisons(summary).items():
        if comparison["steps"] != LONG_HORIZON_STEPS:
            # at the training horizon rules are only marked
            assert comparison["tests_reported_separately"] == {} and comparison["claims_not_made"] == {}
            continue
        for candidate_name, family, field_name, other_name, test in _all_tests(comparison):
            rule_rows = comparison["rules"]
            failed_here = [
                rule_rows[name]["by_family"][family]["valid_before_held_out_scoring"] is False
                for name in (candidate_name, other_name)
            ]
            in_tests = other_name in comparison["tests"][candidate_name].get(family, {}).get(field_name, {})
            assert in_tests is not any(failed_here), (comparison_name, candidate_name, family, other_name)
            separately_reported_test_count += not in_tests
        for candidate_name, claims in comparison["claims_over_families"].items():
            for field_name, claims_of_field in claims.items():
                for other_name in claims_of_field:
                    for family in comparison["claim_families"]:
                        assert comparison["rules"][other_name]["by_family"][family]["valid_before_held_out_scoring"]
            for field_name, claim in comparison["every_tuned_seed"][candidate_name].items():
                assert set(claim["tuned_seeds"]) <= set(claims[field_name])
        for candidate_name, reason in comparison["claims_not_made"].items():
            assert comparison["claims_over_families"][candidate_name] == {}
            assert any(family in reason for family in comparison["claim_families"])
    # the small run has rules that fail the check at the long horizon, so the test above is not empty
    assert separately_reported_test_count > 0


def test_the_as_selected_rules_are_checked_at_the_long_horizon_in_the_held_out_families_too(run_files):
    selection, summary = run_files["selection"], run_files["summary"]
    check = selection["long_horizon_check_on_retuning_problems"]
    assert check["steps"] == LONG_HORIZON_STEPS and check["problem_set"] == "retuning"
    assert check["families"] == HELD_OUT_FAMILIES and set(check["rules"]) == ALL_RULE_NAMES
    long_comparison = summary["comparison"][f"held_out_{LONG_HORIZON_STEPS}_steps"]
    assert long_comparison["families_not_checked_before_held_out_scoring"] == []
    rules_not_valid_by_family = {
        **selection["long_horizon_check"]["rules_not_valid_by_family"],
        **check["rules_not_valid_by_family"],
    }
    for name, rule_row in long_comparison["rules"].items():
        for family, family_row in rule_row["by_family"].items():
            assert family_row["valid_before_held_out_scoring"] is (name not in rules_not_valid_by_family[family])
    short_comparison = summary["comparison"][f"held_out_{STEPS}_steps"]
    assert short_comparison["families_not_checked_before_held_out_scoring"] == HELD_OUT_FAMILIES
    for rule_row in short_comparison["rules"].values():
        for family in HELD_OUT_FAMILIES:
            assert rule_row["by_family"][family]["valid_before_held_out_scoring"] is None


def test_the_printed_comparison_names_the_hodges_lehmann_flag_with_the_smallest_share_of_problems_lower(
    run_files, capsys
):
    comparison = run_files["summary"]["comparison"][f"held_out_{STEPS}_steps"]
    field_name = "final_validation_log_ratio"
    claim = comparison["every_tuned_seed"]["evolved"][field_name]
    smallest_share_lower = min(
        comparison["tests"]["evolved"][family][field_name][name]["share_of_problems_candidate_lower"]
        for name in claim["tuned_seeds"]
        for family in claim["families"]
    )
    evolve_update_rules._print_comparison("Held-out problems", comparison, "final_validation", ["evolved"])
    printed = capsys.readouterr().out
    flag = claim["hodges_lehmann_estimate_below_zero_against_every_tuned_seed_in_every_family"]
    assert (
        "evolved: Hodges-Lehmann estimate (pseudo-median of the differences) below zero against every tuned seed"
        f" rule ({len(claim['tuned_seeds'])} rules) in every family of {', '.join(TRAINING_FAMILIES)}:"
        f" {'yes' if flag else 'no'}; smallest share of problems on which it is lower {smallest_share_lower:.2f};"
    ) in printed
    assert "typical problem" not in printed


def test_the_retuned_comparison_scores_every_rule_at_its_retuned_update_scale(run_files):
    summary = run_files["summary"]
    factors = []
    for family, family_comparison in summary["comparison_update_scale_retuned"].items():
        retuning_by_rule = summary["update_scale_retuning"][family]["rules"]
        assert set(retuning_by_rule) == ALL_RULE_NAMES
        for comparison in family_comparison.values():
            for name, rule_row in comparison["rules"].items():
                assert rule_row["update_scale"] == retuning_by_rule[name]["best_update_scale_factor"], (family, name)
                factors.append(rule_row["update_scale"])
    # the selected rules have scale 1, so the check means something only where a factor differs from 1
    assert any(factor != 1.0 for factor in factors)
    assert all(update_scale_of(rule) == 1.0 for rule in run_files["rules"].values())


def test_the_retuned_rules_are_checked_at_the_long_horizon_on_the_retuning_problems(run_files):
    summary = run_files["summary"]
    for family, retuning in summary["update_scale_retuning"].items():
        check = retuning["long_horizon_check"]
        assert check["steps"] == LONG_HORIZON_STEPS and check["problem_set"] == "retuning"
        long_comparison = summary["comparison_update_scale_retuned"][family][f"held_out_{LONG_HORIZON_STEPS}_steps"]
        assert long_comparison["rules_not_valid_before_held_out_scoring"] == check["rules_not_valid"]


def test_failures_are_counted_per_rule_and_family_and_discordant_pairs_per_test(run_files):
    comparison_name = f"held_out_{STEPS}_steps"
    summary_comparison = run_files["summary"]["comparison"][comparison_name]
    per_problem = run_files["per_problem"]["comparison"][comparison_name]
    problem_families = per_problem["problem_families"]
    for name, rule_row in summary_comparison["rules"].items():
        final_values = per_problem["per_problem_log_ratios"][name]["final_validation_log_ratio"]
        for family, family_row in rule_row["by_family"].items():
            indices = [index for index, problem_family in enumerate(problem_families) if problem_family == family]
            assert family_row["problem_count"] == len(indices)
            assert family_row["diverged_problem_count"] == sum(
                per_problem["per_problem_diverged"][name][i] for i in indices
            )
            assert family_row["problem_count_ending_above_initial_validation_loss"] == sum(
                final_values[index] > 0.0 for index in indices
            )
    for candidate_name, family, field_name, other_name, test in _all_tests(summary_comparison):
        indices = [index for index, problem_family in enumerate(problem_families) if problem_family == family]
        candidate_above = [
            per_problem["per_problem_log_ratios"][candidate_name]["final_validation_log_ratio"][index] > 0.0
            for index in indices
        ]
        other_above = [
            per_problem["per_problem_log_ratios"][other_name]["final_validation_log_ratio"][index] > 0.0
            for index in indices
        ]
        assert test["discordant_count_candidate_ends_above_initial"] == sum(
            first and not second for first, second in zip(candidate_above, other_above)
        )
        assert test["discordant_count_other_ends_above_initial"] == sum(
            second and not first for first, second in zip(candidate_above, other_above)
        )


# --------------------------------------------------------------------------------------------------
# Primary analysis
# --------------------------------------------------------------------------------------------------
def test_the_protocol_fixes_the_primary_analysis_from_the_arguments(run_files):
    assert run_files["protocol"]["primary_analysis"] == primary_analysis_specification(
        TRAINING_FAMILIES, STEPS, "final_validation", ["structure_and_constants", "constants_only"]
    )


def test_the_primary_analysis_combines_the_families_by_the_largest_p_and_adjusts_the_two_claims(run_files):
    summary, selection = run_files["summary"], run_files["selection"]
    primary = summary["primary_analysis"]
    assert primary["available"] is True and primary["comparison"] == f"held_out_{STEPS}_steps"
    tests = summary["comparison"][primary["comparison"]]["tests"]["evolved"]
    comparators = {
        "lower_than_the_best_tuned_seed": selection["best_tuned_seed"]["rule"],
        "lower_than_constants_only": "constants_only",
    }
    assert list(primary["claims"]) == list(comparators)
    for claim_name, comparator in comparators.items():
        claim = primary["claims"][claim_name]
        assert claim["comparator"] == comparator and claim["available"] is True
        per_family_p = [
            tests[family]["final_validation_log_ratio"][comparator]["signed_rank_test"]["one_sided_p_candidate_lower"]
            for family in TRAINING_FAMILIES
        ]
        assert [claim["by_family"][family]["one_sided_p_candidate_lower"] for family in TRAINING_FAMILIES] == (
            per_family_p
        )
        assert claim["intersection_union_p_value"] == max(per_family_p)
    adjusted = holm_adjusted_p_values([claim["intersection_union_p_value"] for claim in primary["claims"].values()])
    assert [claim["holm_adjusted_p_value"] for claim in primary["claims"].values()] == pytest.approx(adjusted)
    for claim in primary["claims"].values():
        assert claim["holds_at_level"] == (claim["holm_adjusted_p_value"] <= 0.05)


# --------------------------------------------------------------------------------------------------
# The records of the handed-over candidates and of the problems
# --------------------------------------------------------------------------------------------------
def test_the_candidates_file_is_written_after_selection_and_before_the_held_out_problems(
    small_update_rule_run, run_files
):
    held_out_digests = set(run_files["protocol"]["problem_sets"]["held_out"]["problem_digests"])
    events = small_update_rule_run.scoring_events
    first_held_out_index = next(
        index for index, event in enumerate(events) if held_out_digests & set(event.problem_digests)
    )
    # the selection and the check at the long horizon come before the first held-out problem
    assert first_held_out_index > 1
    assert not [event for event in events[:first_held_out_index] if CANDIDATES_FILE_NAME in event.run_files_present]
    assert all(CANDIDATES_FILE_NAME in event.run_files_present for event in events[first_held_out_index:])


def _rebuilt_genome(candidate):
    return genome_from_record(candidate["genome"])


def _recorded_score_vector(score_record):
    return tuple(tuple(score_record["per_problem_log_ratios"][field_name]) for field_name in SCORE_FIELDS)


def test_the_candidates_file_holds_every_handed_over_candidate_in_hand_over_order(run_files):
    candidates, selection, protocol = run_files["candidates"], run_files["selection"], run_files["protocol"]
    assert list(candidates["methods"]) == list(selection["methods"])
    assert candidates["selection_problem_set"] == selection["selection_problem_set"] == "selection"
    assert candidates["problem_families_by_set"] == {
        set_name: [descriptor["family"] for descriptor in protocol["problem_descriptors"][set_name]]
        for set_name in ("meta_training", "selection")
    }
    problem_count_by_set = {
        set_name: len(protocol["problem_sets"][set_name]["problem_digests"])
        for set_name in ("meta_training", "selection")
    }
    for name, record in selection["methods"].items():
        method = candidates["methods"][name]
        method_candidates = method["candidates"]
        assert len(method_candidates) == record["candidate_count"], name
        assert [candidate["index"] for candidate in method_candidates] == list(range(record["candidate_count"]))
        for key in ("method", "seed_rule", "search_mode", "selected_candidate_index"):
            assert method[key] == record[key], (name, key)
        assert [candidate["selection"]["selection_value"] for candidate in method_candidates] == record[
            "selection_values"
        ]
        assert [candidate["selection"]["valid"] for candidate in method_candidates] == record[
            "valid_on_selection_problems"
        ]
        assert (
            len({candidate["structure_signature_sha256"] for candidate in method_candidates})
            == record["distinct_structure_count"]
        )
        assert (
            len({_recorded_score_vector(candidate["selection"]) for candidate in method_candidates})
            == record["distinct_score_count_on_selection_problems"]
        )
        selected = method_candidates[record["selected_candidate_index"]]
        assert rule_content_key(_rebuilt_genome(selected)) == rule_content_key(run_files["rules"][name]), name
        for key in ("rule", "complexity", "is_structurally_new"):
            assert selected[key] == record[key], (name, key)
        for candidate in method_candidates:
            genome = _rebuilt_genome(candidate)
            assert candidate["content_key_sha256"] == content_key_sha256(genome)
            assert candidate["structure_signature_sha256"] == structure_signature_sha256(genome)
            assert candidate["content_key"] == json_ready(rule_content_key(genome))
            assert candidate["structure_signature"] == json_ready(structure_signature(genome))
            for set_name, problem_count in problem_count_by_set.items():
                score_record = candidate[set_name]
                lengths = {len(values) for values in score_record["per_problem_log_ratios"].values()}
                lengths |= {len(score_record["per_problem_diverged"])}
                lengths |= {len(score_record["per_problem_ends_above_initial_validation_loss"])}
                assert lengths == {problem_count}, (name, set_name)


def test_the_candidates_file_names_the_sha256_of_protocol_selection_and_rules(small_update_rule_run, run_files):
    directory = small_update_rule_run.output_directory
    candidates = run_files["candidates"]
    assert candidates["protocol_json_sha256"] == file_sha256(directory / PROTOCOL_FILE_NAME)
    assert candidates["selection_json_sha256"] == file_sha256(directory / SELECTION_FILE_NAME)
    assert candidates["rules_pkl_sha256"] == file_sha256(directory / RULES_FILE_NAME)
    assert candidates["recording_error"] is None
    assert run_files["protocol"]["problem_descriptors_error"] is None
    assert run_files["summary"]["file_sha256_before_the_held_out_problems"] == {
        name: file_sha256(directory / name) for name in FILE_NAMES_BEFORE_THE_HELD_OUT_PROBLEMS
    }
    assert list(FILE_NAMES_BEFORE_THE_HELD_OUT_PROBLEMS) == [
        PROTOCOL_FILE_NAME,
        SELECTION_FILE_NAME,
        RULES_FILE_NAME,
        CANDIDATES_FILE_NAME,
    ]


def _number_or_nan(value):
    return float("nan") if value is None else value


def test_the_meta_training_records_are_the_values_the_searches_ranked_by(run_files):
    methods, summary = run_files["candidates"]["methods"], run_files["summary"]
    for name in SEED_RULES:
        tuning = summary["seed_rule_tuning"][name]
        factors = sorted(float(factor) for factor in tuning["selection_value_by_factor"])
        for candidate in methods[name]["candidates"]:
            factor = candidate["genome"]["attributes"]["learning_rate_factor"]
            assert candidate["meta_training"]["selection_value"] == tuning["selection_value_by_factor"][str(factor)]
            assert sum(candidate["meta_training"]["per_problem_diverged"]) == (
                tuning["diverged_problem_count_by_factor"][str(factor)]
            )
            assert candidate["order_of_appearance"] == factors.index(factor)
        random_search_name = name + "_random_search"
        if random_search_name in methods:
            random_search = summary["random_search"]["by_seed_rule"][name]
            random_search_candidates = methods[random_search_name]["candidates"]
            assert random_search_candidates[0]["meta_training"]["selection_value"] == (
                random_search["best_selection_value_on_meta_training"]
            )
            for candidate in random_search_candidates:
                if candidate["order_of_appearance"] == 0:
                    assert candidate["meta_training"]["selection_value"] == random_search["grid_tuned_selection_value"]
    for name in ("evolved", "constants_only"):
        history = summary["evolutions"][name]["history"]
        best_values = [generation["best_selection_value"] for generation in history]
        assert methods[name]["candidates"][0]["meta_training"]["selection_value"] == min(
            value for value in best_values if value is not None
        )
        assert all(candidate["meta_training"]["valid"] for candidate in methods[name]["candidates"])
    weighting = run_files["selection"]["fixed_weighting"]
    standardization = FamilyStandardization(
        center={
            family: {key: _number_or_nan(value) for key, value in means.items()}
            for family, means in weighting["center"].items()
        },
        scale={
            family: {key: _number_or_nan(value) for key, value in means.items()}
            for family, means in weighting["scale"].items()
        },
    )
    objective = run_files["protocol"]["arguments"]["selection_objective"]
    for method in methods.values():
        for candidate in method["candidates"]:
            for set_name in ("meta_training", "selection"):
                rebuilt = rule_score_from_record(candidate[set_name])
                assert selection_value(rebuilt, objective, standardization) == candidate[set_name]["selection_value"]


def test_the_recorded_validity_follows_from_the_recorded_outcomes(run_files):
    for name, method in run_files["candidates"]["methods"].items():
        for candidate in method["candidates"]:
            for set_name in ("meta_training", "selection"):
                record = candidate[set_name]
                final_validation = record["per_problem_log_ratios"]["final_validation_log_ratio"]
                assert record["per_problem_ends_above_initial_validation_loss"] == [
                    value > 0.0 for value in final_validation
                ]
                assert record["per_problem_diverged"], (name, set_name)
                assert record["valid"] == (
                    not any(record["per_problem_diverged"])
                    and not any(record["per_problem_ends_above_initial_validation_loss"])
                    and all(means["final_validation_log_ratio"] < 0.0 for means in record["family_means"].values())
                ), (name, set_name)
                assert per_problem_score_vector(rule_score_from_record(record)) == _recorded_score_vector(record)


def test_the_protocol_describes_every_drawn_problem_in_the_order_of_its_digests(run_files):
    protocol = run_files["protocol"]
    assert list(protocol["problem_descriptors"]) == list(protocol["problem_sets"])
    for set_name, record in protocol["problem_sets"].items():
        descriptors = protocol["problem_descriptors"][set_name]
        assert len(descriptors) == len(record["problem_digests"]), set_name
        count = record["problems_per_family"]
        assert [descriptor["family"] for descriptor in descriptors] == [
            family for family in record["families"] for _ in range(count)
        ]
        assert [descriptor["index_in_family"] for descriptor in descriptors] == [
            index for _ in record["families"] for index in range(count)
        ]
    arguments = protocol["arguments"]
    redrawn = draw_problem_sets(
        arguments["training_families"],
        arguments["held_out_families"],
        arguments["meta_training_problems"],
        arguments["selection_problems"],
        arguments["held_out_problems"],
        arguments["retuning_problems"],
        protocol["task_seed"],
    )
    assert protocol["problem_descriptors"] == json_ready(
        {set_name: problem_descriptors(problem_set.problems) for set_name, problem_set in redrawn.items()}
    )


def test_every_recorded_candidate_has_the_outcomes_of_its_own_genome(run_files):
    """Every genome of candidates.json.gz, built again from its record and scored again on the meta-training problems
    and on the selection problems, has the per-problem outcomes and the validity of its own two score records."""
    protocol, candidates = run_files["protocol"], run_files["candidates"]
    arguments = protocol["arguments"]
    problem_sets = draw_problem_sets(
        arguments["training_families"],
        arguments["held_out_families"],
        arguments["meta_training_problems"],
        arguments["selection_problems"],
        arguments["held_out_problems"],
        arguments["retuning_problems"],
        protocol["task_seed"],
    )
    entries = [
        (name, candidate) for name, method in candidates["methods"].items() for candidate in method["candidates"]
    ]
    genomes = [genome_from_record(candidate["genome"]) for _, candidate in entries]
    for record_name, set_name in (
        ("meta_training", "meta_training"),
        ("selection", candidates["selection_problem_set"]),
    ):
        problems = problem_sets[set_name].problems
        assert [problem_digest(problem) for problem in problems] == protocol["problem_sets"][set_name][
            "problem_digests"
        ]
        with RuleEvaluator(problems, arguments["steps"], 1, arguments["scoring_path"]) as evaluator:
            scores = evaluator.score_many(genomes)
        for (name, candidate), score in zip(entries, scores):
            record = candidate[record_name]
            place = (name, candidate["index"], record_name)
            assert per_problem_score_vector(score) == _recorded_score_vector(record), place
            assert score.per_problem_diverged == record["per_problem_diverged"], place
            assert score.valid == record["valid"], place


def test_problem_families_by_set_gives_the_families_of_each_set_in_the_order_of_its_problems():
    def problem_set(families):
        return argparse.Namespace(problems=[argparse.Namespace(family=family) for family in families])

    teacher_student, least_squares = TRAINING_FAMILIES
    problem_sets = {
        "meta_training": problem_set([teacher_student, teacher_student, least_squares]),
        "selection": problem_set([least_squares, teacher_student]),
        "held_out": problem_set([least_squares]),
    }
    assert problem_families_by_set(problem_sets, "selection") == {
        "meta_training": [teacher_student, teacher_student, least_squares],
        "selection": [least_squares, teacher_student],
    }
    assert list(problem_families_by_set(problem_sets, "selection")) == ["meta_training", "selection"]
    assert problem_families_by_set(problem_sets, "meta_training") == {
        "meta_training": [teacher_student, teacher_student, least_squares]
    }


def _score_of_two_problems(offset, valid=True):
    """A score on two problems in which every value depends on ``offset``."""
    return RuleScore(
        valid=valid,
        final_validation_log_ratio=-1.5 - offset,
        training_area_log_ratio=-offset,
        per_problem_final_validation_log_ratio=[-1.0 - offset, -2.0 - offset],
        per_problem_training_area_log_ratio=[-offset, -2.0 * offset],
        validation_area_log_ratio=-3.0 * offset,
        final_training_log_ratio=-4.0 * offset,
        per_problem_validation_area_log_ratio=[-3.0 * offset, -5.0 * offset],
        per_problem_final_training_log_ratio=[-4.0 * offset, -6.0 * offset],
        per_problem_diverged=[False, not valid],
        family_means={"least_squares": {field_name: -offset for field_name in SCORE_FIELDS}},
    )


def test_the_record_of_each_handed_over_candidate_holds_its_own_genome_and_its_own_scores(seed_signatures):
    """candidate_records_by_method on three methods, one of each kind, whose candidates differ in every recorded
    value: entry i of a method holds the genome, the order and the meta-training score of scored rule i and selection
    score i. The orders of the random search are trial indexes that differ from the candidates' indexes."""
    seeds = build_seed_genomes(load_neat_config().genome_config)
    grid_candidates = []
    for factor in (0.3, 1.0, 3.0):
        genome = scale_learning_rate(seeds["adam"], factor)
        genome.seed_name, genome.learning_rate_factor = "adam", factor
        grid_candidates.append(genome)
    evolution_candidates = [scale_update(seeds[name], 0.5) for name in ("sgd", "momentum", "rmsprop")]
    random_search_candidates = [scale_update(seeds["momentum"], factor) for factor in (0.2, 0.7, 1.3)]
    handed_over = {
        "adam": [
            ScoredRule(0.1 * index, 2 - index, genome, _score_of_two_problems(index))
            for index, genome in enumerate(grid_candidates)
        ],
        "evolved": [
            ScoredRule(1.0 + index, 7 * index + 3, genome, _score_of_two_problems(10 + index, valid=index != 2))
            for index, genome in enumerate(evolution_candidates)
        ],
        # trial indexes as orders (evolve_update_rules.random_search), unlike the indexes 0, 1 and 2
        "momentum_random_search": [
            ScoredRule(2.0 + index, trial_index, genome, _score_of_two_problems(30 + index))
            for index, (trial_index, genome) in enumerate(zip((6, 4, 5), random_search_candidates))
        ],
    }
    selection_scores = {
        name: [_score_of_two_problems(20 + 3 * place + index) for index in range(3)]
        for place, name in enumerate(handed_over)
    }
    method_records = {
        "adam": {
            "method": "learning_rate_grid",
            "seed_rule": "adam",
            "search_mode": None,
            "selected_candidate_index": 1,
            "selection_values": [5.0, 4.0, 6.0],
        },
        "evolved": {
            "method": "evolution",
            "seed_rule": None,
            "search_mode": "structure_and_constants",
            "selected_candidate_index": 2,
            "selection_values": [9.0, 8.5, 8.0],
        },
        "momentum_random_search": {
            "method": "random_search",
            "seed_rule": "momentum",
            "search_mode": None,
            "selected_candidate_index": 0,
            "selection_values": [7.0, 7.5, 7.25],
        },
    }

    def searches(candidates_by_rule_name, handed_over_by_rule_name):
        return MetaTrainingSearches(
            seed_tuning=None,
            random_search=None,
            evolution_records={},
            candidates_by_rule_name=candidates_by_rule_name,
            method_by_rule_name={
                "adam": ("learning_rate_grid", "adam"),
                "evolved": ("evolution", None),
                "momentum_random_search": ("random_search", "momentum"),
            },
            handed_over_by_rule_name=handed_over_by_rule_name,
        )

    candidates = {
        name: [scored_rule.genome for scored_rule in scored_rules] for name, scored_rules in handed_over.items()
    }
    methods = candidate_records_by_method(
        searches(candidates, handed_over), selection_scores, method_records, seed_signatures
    )
    assert list(methods) == ["adam", "evolved", "momentum_random_search"]
    for name, method in methods.items():
        method_record = method_records[name]
        assert tuple(method) == CANDIDATE_METHOD_KEYS
        for key in ("method", "seed_rule", "search_mode", "selected_candidate_index"):
            assert method[key] == method_record[key], (name, key)
        assert [candidate["index"] for candidate in method["candidates"]] == [0, 1, 2]
        for index, (candidate, scored_rule) in enumerate(zip(method["candidates"], handed_over[name])):
            genome, place = scored_rule.genome, (name, index)
            assert tuple(candidate) == CANDIDATE_KEYS, place
            assert candidate["order_of_appearance"] == scored_rule.order_of_appearance, place
            assert candidate["genome"] == genome_record(genome), place
            assert candidate["rule"] == describe_update_rule(genome), place
            assert candidate["complexity"] == rule_complexity(genome), place
            assert candidate["is_structurally_new"] == is_structurally_new(genome, seed_signatures), place
            assert candidate["structure_signature"] == structure_signature(genome), place
            assert candidate["structure_signature_sha256"] == structure_signature_sha256(genome), place
            assert candidate["content_key"] == rule_content_key(genome), place
            assert candidate["content_key_sha256"] == content_key_sha256(genome), place
            meta_training_record = update_rule_records.score_record(scored_rule.score, scored_rule.selection_value)
            assert candidate["meta_training"] == meta_training_record, place
            selection_value_of_candidate = method_record["selection_values"][index]
            selection_record = update_rule_records.score_record(
                selection_scores[name][index], selection_value_of_candidate
            )
            assert candidate["selection"] == selection_record, place
    # no two candidates share one of these values, so an entry that held a value of another candidate fails above
    for key in ("order_of_appearance", "genome", "rule", "content_key_sha256", "meta_training", "selection"):
        values = [json.dumps(candidate[key]) for method in methods.values() for candidate in method["candidates"]]
        assert len(set(values)) == len(values) == 9, key

    with pytest.raises(RuntimeError, match="adam: the kept scored rules are not the candidates in their order"):
        candidate_records_by_method(
            searches({**candidates, "adam": candidates["adam"][::-1]}, handed_over),
            selection_scores,
            method_records,
            seed_signatures,
        )
    with pytest.raises(RuntimeError, match="evolved: 2 kept scored rules, 3 candidates, 3 selection scores and 3"):
        candidate_records_by_method(
            searches(candidates, {**handed_over, "evolved": handed_over["evolved"][:2]}),
            selection_scores,
            method_records,
            seed_signatures,
        )


# --------------------------------------------------------------------------------------------------
# Process state
# --------------------------------------------------------------------------------------------------
def test_a_run_inside_the_test_process_leaves_logging_threads_and_random_states_as_they_were(small_update_rule_run):
    assert small_update_rule_run.root_logger_handlers_added == []
    threads_before, threads_after = small_update_rule_run.torch_threads_before_and_after
    assert threads_before == threads_after
    assert small_update_rule_run.random_states_unchanged


# --------------------------------------------------------------------------------------------------
# A run without the structure search
# --------------------------------------------------------------------------------------------------
def test_a_run_without_the_structure_search_says_in_both_files_that_it_has_no_primary_analysis(tmp_path):
    output_directory = tmp_path / "constants_only_run"
    arguments = ["--search-modes", "constants_only", "--population-size", "10", "--generations", "1"]
    arguments += ["--steps", "3", "--long-horizon-steps", "3", "--meta-training-problems", "1"]
    arguments += ["--selection-problems", "0", "--held-out-problems", "1", "--retuning-problems", "0"]
    arguments += ["--held-out-families", "--selection-candidates", "1", "--output-dir", str(output_directory)]
    summary = main(arguments)
    protocol = _read_json(output_directory / PROTOCOL_FILE_NAME)
    specification = protocol["primary_analysis"]
    assert specification["candidate_is_run"] is False
    assert "structure_and_constants" in specification["reason_without_candidate"]
    assert summary["primary_analysis"]["available"] is False
    assert summary["primary_analysis"]["reason"] == specification["reason_without_candidate"]
    selection = _read_json(output_directory / SELECTION_FILE_NAME)
    assert selection["primary_candidate"]["available"] is False
    # without selection problems the meta-training problems take their place, and the long horizon equals the
    # training horizon, so there is no long-horizon check; without held-out families there is no retuning
    assert selection["selection_problem_set"] == "meta_training" and selection["long_horizon_check"] is None
    assert summary["comparison_update_scale_retuned"] == {} and set(summary["comparison"]) == {"held_out_3_steps"}
    assert set(summary["evolutions"]) == {"constants_only"}


# --------------------------------------------------------------------------------------------------
# Problem sets
# --------------------------------------------------------------------------------------------------
def test_draw_problem_sets_draws_each_set_from_its_seed_base_plus_the_task_seed():
    problem_sets = draw_problem_sets(TRAINING_FAMILIES, ["mixture_classification_streaming"], 1, 2, 1, 1, task_seed=7)
    assert {name: problem_set.seed for name, problem_set in problem_sets.items()} == {
        "meta_training": META_TRAIN_SEED_BASE + 7,
        "selection": SELECTION_SEED_BASE + 7,
        "held_out": HELD_OUT_SEED_BASE + 7,
        "retuning": RETUNING_SEED_BASE + 7,
    }
    assert problem_sets["held_out"].families == TRAINING_FAMILIES + ["mixture_classification_streaming"]
    assert problem_sets["retuning"].families == ["mixture_classification_streaming"]
    expected = make_problem_suite(TRAINING_FAMILIES, 2, SELECTION_SEED_BASE + 7)
    assert [problem_digest(problem) for problem in problem_sets["selection"].problems] == [
        problem_digest(problem) for problem in expected
    ]
    record = problem_sets["held_out"].record()
    assert record["seed_by_family"] == {
        family: HELD_OUT_SEED_BASE + 7 + FAMILY_SEED_OFFSETS[family] for family in problem_sets["held_out"].families
    }
    assert len(record["problem_digests"]) == 3
    assert problem_sets["held_out"].problems_of_family("least_squares")[0].family == "least_squares"
    without_selection = draw_problem_sets(TRAINING_FAMILIES, [], 1, 0, 1, 0, task_seed=7)
    assert without_selection["selection"].problems == [] and without_selection["retuning"].problems == []


def test_problem_digest_changes_with_the_validation_data():
    problem = make_problems(1, random_seed=21, family="least_squares")[0]
    changed = copy.copy(problem)
    changed.validation_inputs = problem.validation_inputs.clone()
    changed.validation_inputs[0, 0] += 1.0
    assert problem_digest(changed) != problem_digest(problem)
    assert problem_digest(copy.copy(problem)) == problem_digest(problem)


def _with_the_first_element_changed(tensor):
    changed = tensor.clone()
    changed.view(-1)[0] += 1
    return changed


def _with_another_activation(model):
    changed = copy.deepcopy(model)
    changed[1] = torch.nn.ReLU()
    return changed


# field of a problem -> a change of its value
PROBLEM_FIELD_CHANGES = {
    "train_inputs": _with_the_first_element_changed,
    "train_targets": _with_the_first_element_changed,
    "validation_inputs": _with_the_first_element_changed,
    "validation_targets": _with_the_first_element_changed,
    "initial_flat_parameters": _with_the_first_element_changed,
    "model": _with_another_activation,
    "family": lambda family: "least_squares",
    "loss_name": lambda loss_name: "mean_squared_error",
    "batch_size": lambda batch_size: batch_size + 1,
}


@pytest.mark.parametrize("field_name", sorted(PROBLEM_FIELD_CHANGES))
def test_problem_digest_changes_with_every_field_that_enters_a_score(field_name):
    problem = make_problems(1, random_seed=21, family="mixture_classification_streaming")[0]
    changed = copy.deepcopy(problem)
    setattr(changed, field_name, PROBLEM_FIELD_CHANGES[field_name](getattr(problem, field_name)))
    assert problem_digest(changed) != problem_digest(problem)
    assert problem_digest(copy.deepcopy(problem)) == problem_digest(problem)


def test_problem_digest_changes_with_the_shape_or_the_dtype_of_the_same_bytes():
    problem = make_problems(1, random_seed=21, family="least_squares")[0]
    reshaped = copy.copy(problem)
    reshaped.train_inputs = problem.train_inputs.reshape(-1, 1)
    retyped = copy.copy(problem)
    retyped.train_inputs = problem.train_inputs.view(torch.int32)
    assert reshaped.train_inputs.numpy().tobytes() == problem.train_inputs.numpy().tobytes()
    assert retyped.train_inputs.numpy().tobytes() == problem.train_inputs.numpy().tobytes()
    assert len({problem_digest(problem), problem_digest(reshaped), problem_digest(retyped)}) == 3


def test_a_problem_drawn_twice_has_the_same_digest():
    first_draw = draw_problem_sets(TRAINING_FAMILIES, HELD_OUT_FAMILIES, 1, 1, 1, 1, task_seed=7)
    second_draw = draw_problem_sets(TRAINING_FAMILIES, HELD_OUT_FAMILIES, 1, 1, 1, 1, task_seed=7)
    for name, problem_set in first_draw.items():
        assert [problem_digest(problem) for problem in problem_set.problems] == [
            problem_digest(problem) for problem in second_draw[name].problems
        ], name


# --------------------------------------------------------------------------------------------------
# Code version
# --------------------------------------------------------------------------------------------------
def _git(repository, *arguments):
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *arguments],
        cwd=repository,
        check=True,
        capture_output=True,
    )


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_git_state_lists_changed_tracked_files_and_untracked_files(tmp_path):
    repository = tmp_path / "repository"
    repository.mkdir()
    _git(repository, "init", "-q")
    (repository / "tracked.py").write_text("value = 1\n")
    _git(repository, "add", "tracked.py")
    _git(repository, "commit", "-q", "-m", "first")
    clean = git_state(str(repository))
    assert len(clean["git_commit"]) == 40
    assert clean["git_changed_tracked_files"] == [] and clean["git_untracked_files"] == []
    (repository / "tracked.py").write_text("value = 2\n")
    (repository / "new_module.py").write_text("value = 3\n")
    changed = git_state(str(repository))
    assert changed["git_changed_tracked_files"] == ["tracked.py"]
    assert changed["git_untracked_files"] == ["new_module.py"]
    assert code_differences(clean, changed) == ["git_changed_tracked_files"]
    outside = tmp_path / "not_a_repository"
    outside.mkdir()
    assert git_state(str(outside)) == {"git_commit": None, "git_changed_tracked_files": [], "git_untracked_files": []}


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_git_state_does_not_list_the_seed_optimizers_that_the_removed_torchscript_pipeline_built(tmp_path):
    """Checkouts that built the seed optimizers of the TorchScript pipeline keep these files after the pipeline was
    removed; the .gitignore of the repository keeps them out of the untracked files that every run records."""
    repository = tmp_path / "repository"
    repository.mkdir()
    _git(repository, "init", "-q")
    shutil.copyfile(os.path.join(evolve_update_rules.REPOSITORY_DIRECTORY, ".gitignore"), repository / ".gitignore")
    _git(repository, "add", ".gitignore")
    _git(repository, "commit", "-q", "-m", "first")
    built_seed_optimizer = repository / "computation_graphs" / "optimizers" / "adam_backprop.pt"
    built_seed_optimizer.parent.mkdir(parents=True)
    built_seed_optimizer.write_bytes(b"")
    assert git_state(str(repository))["git_untracked_files"] == []


def test_code_state_holds_the_sha256_of_the_named_source_files_and_of_the_config(tmp_path):
    (tmp_path / "module.py").write_text("value = 1\n")
    config_file = tmp_path / "config"
    config_file.write_text("[NEAT]\npop_size = 3\n")
    state = code_state(str(config_file), ["module.py", "missing.py"], repository_directory=str(tmp_path))
    assert state["source_file_sha256"] == {"module.py": file_sha256(tmp_path / "module.py"), "missing.py": None}
    assert state["config_file_sha256"] == file_sha256(config_file)
    assert state["config_text"] == "[NEAT]\npop_size = 3\n"
    (tmp_path / "module.py").write_text("value = 2\n")
    later = code_state(str(config_file), ["module.py", "missing.py"], repository_directory=str(tmp_path))
    assert code_differences(state, later) == ["source_file_sha256: module.py"]


def test_new_untracked_files_alone_are_not_a_change_of_the_code():
    start = {
        "git_commit": "0" * 40,
        "git_changed_tracked_files": [],
        "git_untracked_files": [],
        "source_file_sha256": {"evolve_update_rules.py": "1" * 64},
        "config_file_sha256": "2" * 64,
    }
    end = dict(start, git_untracked_files=["results/run_1/protocol.json", "results/run_1/rules.pkl"])
    assert code_differences(start, end) == []
    assert code_differences(start, dict(end, git_commit="3" * 40)) == ["git_commit"]


# The smallest run of the script: one family, no held-out family, no selection or retuning problems.
SMALLEST_RUN_ARGUMENTS = ["--population-size", "10", "--generations", "1", "--steps", "3", "--long-horizon-steps"]
SMALLEST_RUN_ARGUMENTS += ["3", "--training-families", "least_squares", "--meta-training-problems", "1"]
SMALLEST_RUN_ARGUMENTS += ["--selection-problems", "0", "--held-out-problems", "1", "--retuning-problems", "0"]
SMALLEST_RUN_ARGUMENTS += ["--held-out-families", "--selection-candidates", "1", "--workers", "1"]


# --------------------------------------------------------------------------------------------------
# Recording never stops a run and changes no value of it
# --------------------------------------------------------------------------------------------------
def _files_of_the_run(directory):
    """The bytes of selection.json and rules.pkl, the parsed protocol.json and summary.json and the decompressed
    per-problem file of the run in ``directory``."""
    return {
        "selection": (directory / SELECTION_FILE_NAME).read_bytes(),
        "rules": (directory / RULES_FILE_NAME).read_bytes(),
        "per_problem": gzip.decompress((directory / PER_PROBLEM_FILE_NAME).read_bytes()),
        "protocol": _read_json(directory / PROTOCOL_FILE_NAME),
        "summary": _read_json(directory / SUMMARY_FILE_NAME),
    }


def _without_keys(value, removed_keys):
    """A copy of ``value`` without the entries named ``removed_keys``, at any depth."""
    if isinstance(value, dict):
        return {key: _without_keys(item, removed_keys) for key, item in value.items() if key not in removed_keys}
    if isinstance(value, list):
        return [_without_keys(item, removed_keys) for item in value]
    return value


def test_a_run_whose_problems_cannot_be_described_records_the_error_and_writes_every_other_file_as_before(
    tmp_path, monkeypatch
):
    reference_directory, failing_directory = tmp_path / "reference" / "run", tmp_path / "failing" / "run"
    main(SMALLEST_RUN_ARGUMENTS + ["--output-dir", str(reference_directory)])

    def describing_fails(problems):
        raise RuntimeError("the descriptors fail in this test")

    monkeypatch.setattr(evolve_update_rules, "problem_descriptors", describing_fails)
    summary = main(SMALLEST_RUN_ARGUMENTS + ["--output-dir", str(failing_directory)])
    assert sorted(path.name for path in failing_directory.iterdir()) == sorted(RUN_FILE_NAMES)
    reference, failing = _files_of_the_run(reference_directory), _files_of_the_run(failing_directory)
    for name in ("selection", "rules", "per_problem"):
        assert failing[name] == reference[name], name
    protocol = failing["protocol"]
    assert tuple(protocol) == PROTOCOL_KEYS
    assert protocol["problem_descriptors"] is None
    assert protocol["problem_descriptors_error"] == "RuntimeError: the descriptors fail in this test"
    assert reference["protocol"]["problem_descriptors_error"] is None
    descriptor_keys = {"problem_descriptors", "problem_descriptors_error"}
    assert _without_keys(protocol, descriptor_keys) == _without_keys(reference["protocol"], descriptor_keys)
    assert summary["protocol"] == protocol
    removed = {"seconds", "code_at_end", "file_sha256_before_the_held_out_problems", *descriptor_keys}
    assert _without_keys(failing["summary"], removed) == _without_keys(reference["summary"], removed)
    candidates = _read_gzipped_json(failing_directory / CANDIDATES_FILE_NAME)
    assert candidates["recording_error"] is None
    assert candidates["methods"] == _read_gzipped_json(reference_directory / CANDIDATES_FILE_NAME)["methods"]


RECORDING_FAILS = "RuntimeError: the record fails in this test"


def test_a_run_whose_candidates_cannot_be_recorded_writes_the_error_and_every_other_file_as_before(
    tmp_path, monkeypatch, caplog
):
    reference_directory, failing_directory = tmp_path / "reference" / "run", tmp_path / "failing" / "run"
    main(SMALLEST_RUN_ARGUMENTS + ["--output-dir", str(reference_directory)])

    def recording_fails(*arguments, **keyword_arguments):
        raise RuntimeError("the record fails in this test")

    monkeypatch.setattr(evolve_update_rules, "candidate_records_by_method", recording_fails)
    with caplog.at_level("WARNING", logger="evolve_update_rules"):
        summary = main(SMALLEST_RUN_ARGUMENTS + ["--output-dir", str(failing_directory)])
    assert [record.getMessage() for record in caplog.records if CANDIDATES_FILE_NAME in record.getMessage()] == [
        f"the candidates could not be recorded; {CANDIDATES_FILE_NAME} holds the error: {RECORDING_FAILS}"
    ]
    assert sorted(path.name for path in failing_directory.iterdir()) == sorted(RUN_FILE_NAMES)
    reference, failing = _files_of_the_run(reference_directory), _files_of_the_run(failing_directory)
    for name in ("selection", "rules", "per_problem"):
        assert failing[name] == reference[name], name
    assert failing["protocol"] == reference["protocol"]
    removed = {"seconds", "code_at_end", "file_sha256_before_the_held_out_problems"}
    assert _without_keys(failing["summary"], removed) == _without_keys(reference["summary"], removed)
    candidates = _read_gzipped_json(failing_directory / CANDIDATES_FILE_NAME)
    assert tuple(candidates) == CANDIDATES_KEYS
    assert candidates["recording_error"] == RECORDING_FAILS
    assert candidates["methods"] == {}
    for key, file_name in evolve_update_rules.FILE_NAME_BY_CANDIDATES_SHA256_KEY.items():
        assert candidates[key] == file_sha256(failing_directory / file_name), key
    assert candidates["selection_problem_set"] == "meta_training"
    assert candidates["problem_families_by_set"] == {"meta_training": ["least_squares"]}
    assert summary["file_sha256_before_the_held_out_problems"][CANDIDATES_FILE_NAME] == file_sha256(
        failing_directory / CANDIDATES_FILE_NAME
    )


def test_a_run_that_cannot_write_its_candidates_file_goes_on_without_it(tmp_path, monkeypatch, caplog):
    def writing_fails_after_a_part(path, value):
        with open(path, "wb") as handle:
            handle.write(b"\x1f\x8b a part of the file")
        raise OSError("the disk is full in this test")

    monkeypatch.setattr(evolve_update_rules, "write_gzipped_json", writing_fails_after_a_part)
    directory = tmp_path / "run"
    with caplog.at_level("WARNING", logger="evolve_update_rules"):
        summary = main(SMALLEST_RUN_ARGUMENTS + ["--output-dir", str(directory)])
    # one warning, which says that the run goes on without the file and names both errors: no warning says that the
    # file holds the error
    disk_full = "OSError: the disk is full in this test"
    assert [record.getMessage() for record in caplog.records if CANDIDATES_FILE_NAME in record.getMessage()] == [
        f"the candidates could not be recorded ({disk_full}) and {CANDIDATES_FILE_NAME} could not be written, the run"
        f" goes on without it: {disk_full}"
    ]
    assert sorted(path.name for path in directory.iterdir()) == sorted(set(RUN_FILE_NAMES) - {CANDIDATES_FILE_NAME})
    assert summary["file_sha256_before_the_held_out_problems"] == {
        PROTOCOL_FILE_NAME: file_sha256(directory / PROTOCOL_FILE_NAME),
        SELECTION_FILE_NAME: file_sha256(directory / SELECTION_FILE_NAME),
        RULES_FILE_NAME: file_sha256(directory / RULES_FILE_NAME),
        CANDIDATES_FILE_NAME: None,
    }


@pytest.fixture(scope="module")
def smallest_run(tmp_path_factory):
    """The directory of a run with SMALLEST_RUN_ARGUMENTS and the records as they are."""
    directory = tmp_path_factory.mktemp("smallest_run") / "run"
    main(SMALLEST_RUN_ARGUMENTS + ["--output-dir", str(directory)])
    return directory


@pytest.mark.parametrize("unreadable_file", [PROTOCOL_FILE_NAME, RULES_FILE_NAME])
def test_a_run_that_cannot_read_one_of_its_files_records_the_other_entries_and_the_copy_tool_accepts_its_sha256(
    unreadable_file, smallest_run, tmp_path, monkeypatch
):
    """The first SHA-256 that the run computes of ``unreadable_file`` raises PermissionError: the candidates file holds
    the error and every other entry it can compute, and nothing else of the run changes."""
    unreadable = []

    def file_cannot_be_read_once(path):
        if os.path.basename(path) == unreadable_file and not unreadable:
            unreadable.append(path)
            raise PermissionError(13, "Permission denied", str(path))
        return file_sha256(path)

    monkeypatch.setattr(evolve_update_rules, "file_sha256", file_cannot_be_read_once)
    directory = tmp_path / "run"
    main(SMALLEST_RUN_ARGUMENTS + ["--output-dir", str(directory)])
    assert unreadable == [os.path.join(str(directory), unreadable_file)]
    assert sorted(path.name for path in directory.iterdir()) == sorted(RUN_FILE_NAMES)
    reference, run = _files_of_the_run(smallest_run), _files_of_the_run(directory)
    for name in ("selection", "rules", "per_problem", "protocol"):
        assert run[name] == reference[name], name
    candidates = _read_gzipped_json(directory / CANDIDATES_FILE_NAME)
    sha256_by_key = {
        key: None if file_name == unreadable_file else file_sha256(directory / file_name)
        for key, file_name in evolve_update_rules.FILE_NAME_BY_CANDIDATES_SHA256_KEY.items()
    }
    assert candidates == {
        **sha256_by_key,
        # the path of the file is replaced by its last component
        "recording_error": f"PermissionError: [Errno 13] Permission denied: '{unreadable_file}'",
        "selection_problem_set": "meta_training",
        "problem_families_by_set": {"meta_training": ["least_squares"]},
        "methods": {},
    }
    originals = {name: (directory / name).read_bytes() for name in (PROTOCOL_FILE_NAME, SELECTION_FILE_NAME)}
    assert load_script("copy_run_files").candidates_file_refusals(candidates, originals, directory) == []


def test_a_recorded_error_that_named_the_output_directory_holds_no_path_and_the_copy_tool_accepts_its_sha256(
    tmp_path, monkeypatch
):
    directory = tmp_path / "run"

    def recording_fails(*arguments, **keyword_arguments):
        raise FileNotFoundError(2, "No such file or directory", str(directory / "scratch" / "genomes.json"))

    monkeypatch.setattr(evolve_update_rules, "candidate_records_by_method", recording_fails)
    main(SMALLEST_RUN_ARGUMENTS + ["--output-dir", str(directory)])
    candidates = _read_gzipped_json(directory / CANDIDATES_FILE_NAME)
    assert candidates["recording_error"] == "FileNotFoundError: [Errno 2] No such file or directory: 'genomes.json'"
    originals = {name: (directory / name).read_bytes() for name in (PROTOCOL_FILE_NAME, SELECTION_FILE_NAME)}
    assert load_script("copy_run_files").candidates_file_refusals(candidates, originals, directory) == []


def _raising(name, error):
    """Make the function ``name`` of evolve_update_rules.py raise ``error``."""

    def make_it_raise(monkeypatch):
        def raising(*arguments, **keyword_arguments):
            raise error

        monkeypatch.setattr(evolve_update_rules, name, raising)

    return make_it_raise


def _with_a_candidate_record_that_json_cannot_hold(monkeypatch):
    candidate_record = evolve_update_rules.candidate_record
    monkeypatch.setattr(
        evolve_update_rules, "candidate_record", lambda *arguments: dict(candidate_record(*arguments), rule={"a set"})
    )


# a failure of a record, the file that records its error and the text of the error
RECORD_FAILURES = {
    "a_missing_descriptor": (
        _raising("problem_descriptors", KeyError("input_dimension")),
        PROTOCOL_FILE_NAME,
        "KeyError: 'input_dimension'",
    ),
    "a_descriptor_that_cannot_be_computed": (
        _raising("problem_descriptors", ValueError("the eigenvalue is not finite")),
        PROTOCOL_FILE_NAME,
        "ValueError: the eigenvalue is not finite",
    ),
    "a_descriptor_error_that_names_a_path": (
        _raising("problem_descriptors", OSError("cannot read /srv/problems/least_squares/details.json")),
        PROTOCOL_FILE_NAME,
        "OSError: cannot read details.json",
    ),
    "a_genome_that_cannot_be_recorded": (
        _raising("genome_record", ValueError("an attribute that the record does not know")),
        CANDIDATES_FILE_NAME,
        "ValueError: an attribute that the record does not know",
    ),
    "a_score_that_cannot_be_recorded": (
        _raising("score_record", TypeError("a score without per-problem values")),
        CANDIDATES_FILE_NAME,
        "TypeError: a score without per-problem values",
    ),
    "a_record_that_json_cannot_hold": (
        _with_a_candidate_record_that_json_cannot_hold,
        CANDIDATES_FILE_NAME,
        "TypeError: Object of type set is not JSON serializable",
    ),
}


@pytest.mark.parametrize(
    "make_it_fail, recording_file, error_text", RECORD_FAILURES.values(), ids=list(RECORD_FAILURES)
)
def test_an_error_of_any_type_in_a_record_is_recorded_and_changes_no_other_file(
    make_it_fail, recording_file, error_text, smallest_run, tmp_path, monkeypatch
):
    make_it_fail(monkeypatch)
    directory = tmp_path / "run"
    main(SMALLEST_RUN_ARGUMENTS + ["--output-dir", str(directory)])
    assert sorted(path.name for path in directory.iterdir()) == sorted(RUN_FILE_NAMES)
    reference, run = _files_of_the_run(smallest_run), _files_of_the_run(directory)
    for name in ("selection", "rules", "per_problem"):
        assert run[name] == reference[name], name
    descriptor_keys = {"problem_descriptors", "problem_descriptors_error"}
    assert _without_keys(run["protocol"], descriptor_keys) == _without_keys(reference["protocol"], descriptor_keys)
    candidates = _read_gzipped_json(directory / CANDIDATES_FILE_NAME)
    reference_candidates = _read_gzipped_json(smallest_run / CANDIDATES_FILE_NAME)
    if recording_file == PROTOCOL_FILE_NAME:
        assert (run["protocol"]["problem_descriptors"], run["protocol"]["problem_descriptors_error"]) == (
            None,
            error_text,
        )
        assert candidates["recording_error"] is None
        assert candidates["methods"] == reference_candidates["methods"]
    else:
        assert run["protocol"] == reference["protocol"]
        assert (candidates["recording_error"], candidates["methods"]) == (error_text, {})
        assert _without_keys(candidates, {"recording_error", "methods"}) == _without_keys(
            reference_candidates, {"recording_error", "methods"}
        )


def test_an_error_text_holds_no_absolute_path(tmp_path, monkeypatch):
    """_error_text replaces every absolute path by its last component, and by "~" one whose last component is the user
    name, the last component of the home directory; scripts/copy_run_files.py refuses a text with such a path."""
    home = tmp_path / "someone"
    monkeypatch.setenv("HOME", str(home))
    error_text = evolve_update_rules._error_text
    missing = FileNotFoundError(2, "No such file or directory", "/srv/runs/run_1/protocol.json")
    assert error_text(missing) == "FileNotFoundError: [Errno 2] No such file or directory: 'protocol.json'"
    assert error_text(PermissionError(13, "Permission denied", str(home))) == (
        "PermissionError: [Errno 13] Permission denied: '~'"
    )
    paths = f"{home}/runs/run_1/x.json.gz, //srv/someone/ and /srv/someone.d at file:///srv/a"
    assert error_text(OSError(f"cannot write {paths}")) == "OSError: cannot write x.json.gz, ~ and someone.d at file:a"
    assert error_text(ValueError("a ratio of 3/4 and the key a/b")) == "ValueError: a ratio of 3/4 and the key a/b"
    assert error_text(KeyError("input_dimension")) == "KeyError: 'input_dimension'"
    named_absolute_path = load_script("copy_run_files").NAMED_ABSOLUTE_PATH
    # the last two: a last component that holds the user name before a ':' or a ','
    for text in (
        str(home),
        f"'{home}/x'",
        f"x://{home}",
        "~/x",
        "(/x)",
        "a /b",
        "/",
        "/srv/someone:",
        "/srv/someone, a",
    ):
        replaced = error_text(OSError(text))
        assert named_absolute_path.search(replaced) is None, (text, replaced)
        assert "someone" not in replaced, (text, replaced)


def _small_run_in_this_process(output_directory):
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    main(SMALL_UPDATE_RULE_RUN_ARGUMENTS + ["--output-dir", str(output_directory)])
    return _files_of_the_run(output_directory)


def test_the_new_records_change_no_value_of_the_run(small_update_rule_run, tmp_path, monkeypatch):
    """The small run made again in this process, first as it is (the control: a second run in one process gives the
    same files) and then without the problem descriptors and the candidates file, gives the files of the small run,
    apart from the descriptors, the SHA-256 of the files and the times."""
    leaf_name = small_update_rule_run.output_directory.name
    small_run = _files_of_the_run(small_update_rule_run.output_directory)
    control = _small_run_in_this_process(tmp_path / "control" / leaf_name)
    for name in ("selection", "rules", "per_problem", "protocol"):
        assert control[name] == small_run[name], name
    assert _without_keys(control["summary"], {"seconds"}) == _without_keys(small_run["summary"], {"seconds"})
    assert (tmp_path / "control" / leaf_name / CANDIDATES_FILE_NAME).read_bytes() == (
        small_update_rule_run.output_directory / CANDIDATES_FILE_NAME
    ).read_bytes()
    monkeypatch.setattr(evolve_update_rules, "problem_descriptors", lambda problems: [])
    monkeypatch.setattr(evolve_update_rules, "_write_candidates_file", lambda *arguments: None)
    without_records = _small_run_in_this_process(tmp_path / "without_records" / leaf_name)
    assert not (tmp_path / "without_records" / leaf_name / CANDIDATES_FILE_NAME).exists()
    for name in ("selection", "rules", "per_problem"):
        assert without_records[name] == small_run[name], name
    removed = {"seconds", "problem_descriptors", "file_sha256_before_the_held_out_problems"}
    assert _without_keys(without_records["protocol"], removed) == _without_keys(small_run["protocol"], removed)
    assert _without_keys(without_records["summary"], removed) == _without_keys(small_run["summary"], removed)
    assert without_records["protocol"]["problem_descriptors"] == {
        name: [] for name in small_run["protocol"]["problem_sets"]
    }


def test_a_run_whose_checkout_only_gains_untracked_files_reports_that_its_code_did_not_change(tmp_path, monkeypatch):
    """A run with --output-dir inside the checkout adds its own files to the untracked files of git."""
    untracked_files_at_start_and_at_end = iter([[], ["results/run_1/protocol.json", "results/run_1/rules.pkl"]])

    def git_state_of_a_checkout_that_gains_the_run_files(repository_directory=None):
        return {
            "git_commit": "0" * 40,
            "git_changed_tracked_files": [],
            "git_untracked_files": next(untracked_files_at_start_and_at_end),
        }

    monkeypatch.setattr(evolve_update_rules, "git_state", git_state_of_a_checkout_that_gains_the_run_files)
    summary = main(SMALLEST_RUN_ARGUMENTS + ["--output-dir", str(tmp_path / "run_1")])
    assert summary["protocol"]["code"]["git_untracked_files"] == []
    assert summary["code_at_end"]["git_untracked_files"] == ["results/run_1/protocol.json", "results/run_1/rules.pkl"]
    assert summary["code_changed_during_run"] is False and summary["code_differences"] == []


def test_a_run_expects_the_code_of_its_start_record_until_it_returns_or_raises(tmp_path, monkeypatch):
    expected_during_the_run = []

    class EvaluatorThatRecordsTheExpectedCode(RuleEvaluator):
        def __init__(self, *arguments, **keyword_arguments):
            expected_during_the_run.append(update_rule_evaluation.expected_code())
            super().__init__(*arguments, **keyword_arguments)

    monkeypatch.setattr(evolve_update_rules, "RuleEvaluator", EvaluatorThatRecordsTheExpectedCode)
    summary = main(SMALLEST_RUN_ARGUMENTS + ["--output-dir", str(tmp_path / "returns")])
    assert expected_during_the_run
    assert all(code == code_expectation(summary["protocol"]["code"]) for code in expected_during_the_run)
    assert update_rule_evaluation.expected_code() is None

    # A NEAT config changed after the start record stops the run at its next load, in the evolution.
    config_file = tmp_path / "neat-config-update-rules"
    shutil.copyfile(evolve_update_rules.DEFAULT_CONFIG_FILE, config_file)
    real_tune_seeds = evolve_update_rules.tune_seeds

    def tune_seeds_and_change_the_config(*arguments, **keyword_arguments):
        config_file.write_text(config_file.read_text() + "# a comment added during the run\n")
        return real_tune_seeds(*arguments, **keyword_arguments)

    monkeypatch.setattr(evolve_update_rules, "tune_seeds", tune_seeds_and_change_the_config)
    expected_during_the_run.clear()
    with pytest.raises(CodeChangedDuringRun, match="the NEAT config .*neat-config-update-rules has the SHA-256"):
        main(SMALLEST_RUN_ARGUMENTS + ["--output-dir", str(tmp_path / "raises"), "--config-file", str(config_file)])
    assert expected_during_the_run and all(code is not None for code in expected_during_the_run)
    assert update_rule_evaluation.expected_code() is None


def test_loaded_source_files_are_the_repository_modules_of_this_process_without_the_tests():
    source_files = loaded_source_files()
    assert set(UPDATE_RULE_MODULES) <= set(source_files)
    assert not [path for path in source_files if path.startswith("tests/")]


def test_protocol_arguments_keep_only_the_base_names_of_the_two_paths():
    parser = build_argument_parser()
    args = parser.parse_args(["--output-dir", os.path.join(os.sep, "some", "where", "run_3", "")])
    args.config_file = os.path.join(os.sep, "elsewhere", "neat-config-update-rules")
    recorded = protocol_arguments(args)
    assert "output_dir" not in recorded and "config_file" not in recorded
    assert recorded["output_directory_name"] == "run_3"
    assert recorded["config_file_name"] == "neat-config-update-rules"


# --------------------------------------------------------------------------------------------------
# Arguments
# --------------------------------------------------------------------------------------------------
def _resolved(arguments):
    parser = build_argument_parser()
    return resolve_arguments(parser, parser.parse_args(arguments))


def test_the_default_arguments_are_those_of_the_protocol():
    args = _resolved([])
    assert args.training_families == ["teacher_student_streaming", "least_squares"]
    assert args.held_out_families == ["mixture_classification_streaming", "noisy_regression_full_batch"]
    assert args.search_modes == ["structure_and_constants", "constants_only"]
    assert (args.population_size, args.generations, args.rules_per_search) == (60, 40, 2400)
    assert (args.steps, args.long_horizon_steps) == (30, 150)
    assert (args.meta_training_problems, args.selection_problems, args.held_out_problems, args.retuning_problems) == (
        8,
        16,
        40,
        8,
    )
    assert args.selection_candidates == 10 and args.selection_objective == "final_validation"
    assert (args.task_seed, args.search_seed, args.workers) == (0, 0, 1)
    assert args.output_dir == os.path.join("artifacts", "update_rules", "task_seed_0_search_seed_0")
    assert os.path.isabs(args.config_file) and os.path.basename(args.config_file) == "neat-config-update-rules"


def _commands_of_the_ci_workflow_that_run_the_script():
    """The arguments of every ``python evolve_update_rules.py ...`` command in the steps of the CI workflow."""
    workflow = yaml.safe_load((REPOSITORY_ROOT / ".github" / "workflows" / "ci.yml").read_text())
    argument_lists = []
    for job in workflow["jobs"].values():
        for step in job["steps"]:
            words = shlex.split(step.get("run", ""))
            for position in range(1, len(words)):
                if words[position] == "evolve_update_rules.py" and words[position - 1] == "python":
                    argument_lists.append(words[position + 1 :])
    return argument_lists


def test_the_small_run_of_the_ci_workflow_passes_only_arguments_that_the_script_accepts(tmp_path):
    argument_lists = _commands_of_the_ci_workflow_that_run_the_script()
    assert len(argument_lists) == 1
    arguments = argument_lists[0]
    output_position = arguments.index("--output-dir") + 1
    arguments[output_position] = str(tmp_path / "ci_small_run")
    args = _resolved(arguments)
    assert (args.steps, args.long_horizon_steps, args.held_out_problems) == (5, 8, 3)


def test_the_old_flag_names_are_kept_as_aliases():
    args = _resolved(["--task-families", "least_squares", "--meta-train-tasks", "2", "--selection-tasks", "3"])
    assert args.training_families == ["least_squares"]
    assert (args.meta_training_problems, args.selection_problems) == (2, 3)
    args = _resolved(["--held-out-tasks", "4", "--retuning-tasks", "5"])
    assert (args.held_out_problems, args.retuning_problems) == (4, 5)


def test_the_default_output_directory_differs_for_every_pair_of_seeds():
    assert _resolved(["--task-seed", "1", "--search-seed", "2"]).output_dir == os.path.join(
        "artifacts", "update_rules", "task_seed_1_search_seed_2"
    )
    assert _resolved(["--random-seed", "5"]).output_dir == os.path.join(
        "artifacts", "update_rules", "task_seed_5_search_seed_5"
    )


@pytest.mark.parametrize(
    "arguments, message",
    [
        (
            [
                "--training-families",
                "teacher_student_streaming",
                "least_squares",
                "--held-out-families",
                "least_squares",
            ],
            "both training and held-out",
        ),
        (["--training-families", "least_squares", "least_squares"], "more than once"),
        (["--held-out-families", "noisy_regression_full_batch", "noisy_regression_full_batch"], "more than once"),
        (["--search-modes", "constants_only", "constants_only"], "more than once"),
        (["--task-seed", str(TASK_SEED_UPPER_BOUND)], "--task-seed"),
        (["--task-seed", "-1"], "--task-seed"),
        (["--search-seed", str(2**32)], "--search-seed"),
        (["--search-seed", "-1"], "--search-seed"),
        (["--steps", "0"], "--steps"),
        (["--long-horizon-steps", "0"], "--long-horizon-steps"),
        (["--meta-training-problems", "0"], "--meta-training-problems"),
        (["--selection-problems", "-1"], "--selection-problems"),
        (["--held-out-problems", "0"], "--held-out-problems"),
        (["--held-out-problems", "1001"], "--held-out-problems must be at most 1000"),
        (["--retuning-problems", "-1"], "--retuning-problems"),
        (["--generations", "0"], "--generations"),
        (["--selection-candidates", "0"], "--selection-candidates"),
        (["--workers", "0"], "--workers"),
        (["--population-size", "9"], "seed rules once"),
        (["--population-size", "12", "--rules-per-search", "11"], "--rules-per-search"),
        (["--config-file", "no_such_config_file"], "--config-file"),
    ],
)
def test_resolve_arguments_refuses_an_argument_that_breaks_the_protocol(arguments, message, capsys):
    with pytest.raises(SystemExit):
        _resolved(arguments)
    assert message in capsys.readouterr().err


def test_the_largest_number_of_held_out_problems_is_the_largest_sample_of_the_exact_signed_rank_test():
    assert evolve_update_rules.LARGEST_SAMPLE_SIZE_FOR_EXACT_DISTRIBUTION == 1000
    assert _resolved(["--held-out-problems", "1000"]).held_out_problems == 1000
    with pytest.raises(ValueError, match="1001 values"):
        compare_candidate_with_baseline([0.0] * 1000 + [-1.0], [0.0] * 1001)


def test_the_largest_task_seed_keeps_the_meta_training_seeds_below_the_selection_seeds():
    assert LARGEST_TASK_SEED == TASK_SEED_UPPER_BOUND - 1 == SELECTION_SEED_BASE - META_TRAIN_SEED_BASE - 1
    assert _resolved(["--task-seed", str(LARGEST_TASK_SEED)]).task_seed == LARGEST_TASK_SEED


def test_an_output_directory_with_files_of_a_run_is_refused_unless_overwriting_is_asked_for(tmp_path, capsys):
    output_directory = tmp_path / "earlier_run"
    output_directory.mkdir()
    (output_directory / PROTOCOL_FILE_NAME).write_text("{}")
    with pytest.raises(SystemExit):
        _resolved(["--output-dir", str(output_directory)])
    assert "--overwrite-output-dir" in capsys.readouterr().err
    assert _resolved(["--output-dir", str(output_directory), "--overwrite-output-dir"]).overwrite_output_dir


def test_genome_files_of_an_earlier_version_are_refused_unless_overwriting_is_asked_for_and_then_named(
    tmp_path, capsys, caplog
):
    output_directory = tmp_path / "run_of_an_earlier_version"
    output_directory.mkdir()
    for name in ("notes.txt", "best_genome.pkl", "best_genome_constants_only.pkl"):
        (output_directory / name).write_text("x")
    with pytest.raises(SystemExit):
        _resolved(["--output-dir", str(output_directory)])
    assert "best_genome.pkl, best_genome_constants_only.pkl of an earlier run" in capsys.readouterr().err
    assert sorted(os.listdir(output_directory)) == ["best_genome.pkl", "best_genome_constants_only.pkl", "notes.txt"]
    args = _resolved(["--output-dir", str(output_directory), "--overwrite-output-dir"])
    with caplog.at_level("WARNING", logger="evolve_update_rules"):
        prepare_output_directory(args.output_dir)
    assert sorted(os.listdir(output_directory)) == ["notes.txt"]
    assert "removed best_genome.pkl, best_genome_constants_only.pkl of an earlier run" in caplog.text


def test_prepare_output_directory_removes_the_files_of_an_earlier_run_and_keeps_other_files(tmp_path):
    output_directory = tmp_path / "earlier_run"
    output_directory.mkdir()
    for name in list(RUN_FILE_NAMES) + ["best_genome.pkl", "best_genome_constants_only.pkl", "notes.txt"]:
        (output_directory / name).write_text("x")
    prepare_output_directory(str(output_directory))
    assert sorted(os.listdir(output_directory)) == ["notes.txt"]
    prepare_output_directory(str(tmp_path / "new" / "directory"))
    assert (tmp_path / "new" / "directory").is_dir()


def test_a_horizon_beyond_the_streaming_pool_is_refused_before_any_file_is_written(tmp_path, capsys):
    output_directory = tmp_path / "run"
    arguments = ["--long-horizon-steps", str(STREAMING_POOL_STEPS + 1), "--meta-training-problems", "1"]
    arguments += ["--selection-problems", "1", "--held-out-problems", "1", "--retuning-problems", "1"]
    with pytest.raises(SystemExit):
        main(arguments + ["--output-dir", str(output_directory)])
    assert "--long-horizon-steps" in capsys.readouterr().err
    assert not output_directory.exists()


def test_check_horizons_allows_long_horizons_on_full_batch_problems_only():
    parser = build_argument_parser()
    full_batch_problems = make_problems(1, random_seed=22, family="least_squares")
    streaming_problems = make_problems(1, random_seed=22, family="teacher_student_streaming")
    long_horizons = argparse.Namespace(steps=STREAMING_POOL_STEPS, long_horizon_steps=10 * STREAMING_POOL_STEPS)
    check_horizons(parser, long_horizons, full_batch_problems)
    check_horizons(parser, argparse.Namespace(steps=5, long_horizon_steps=STREAMING_POOL_STEPS), streaming_problems)
    with pytest.raises(SystemExit):
        check_horizons(parser, long_horizons, full_batch_problems + streaming_problems)


# --------------------------------------------------------------------------------------------------
# Primary analysis
# --------------------------------------------------------------------------------------------------
def test_the_primary_analysis_names_candidate_comparators_test_null_hypothesis_direction_level_and_multiplicity():
    specification = primary_analysis_specification(TRAINING_FAMILIES, 30, "final_validation", SEARCH_MODES)
    assert (
        specification["candidate"] == "evolved" and specification["candidate_search_mode"] == "structure_and_constants"
    )
    assert specification["candidate_is_run"] is True and specification["reason_without_candidate"] is None
    assert specification["comparison"] == "held_out_30_steps" and specification["horizon_steps"] == 30
    assert specification["families"] == TRAINING_FAMILIES
    assert specification["score_field"] == "final_validation_log_ratio" and specification["level"] == 0.05
    assert [claim["comparator"] for claim in specification["claims"]] == ["best_tuned_seed", "constants_only"]
    assert all(claim["comparator_is_run"] for claim in specification["claims"])
    for key in ("test", "null_hypothesis", "direction", "estimate", "combination_over_families", "multiplicity"):
        assert specification[key]
    assert "symmetric about zero" in specification["null_hypothesis"]
    assert "pseudo-median" in specification["null_hypothesis"]
    assert "fewer than half of the problems" in specification["null_hypothesis"]
    assert "one-sided" in specification["direction"] and "Holm" in specification["multiplicity"]
    assert "largest per-family p-value" in specification["combination_over_families"]
    assert (
        primary_analysis_specification(TRAINING_FAMILIES, 30, "training_area", SEARCH_MODES)["score_field"]
        == "training_area_log_ratio"
    )


def test_a_one_sided_test_can_reject_while_the_candidate_is_lower_on_fewer_than_half_of_the_problems():
    """The case that the null hypothesis of the protocol warns of: skewed differences whose pseudo-median is
    below zero while their median is above zero."""
    differences = [0.1] * 22 + [-1.0] * 18
    test = compare_candidate_with_baseline(differences, [0.0] * len(differences))
    assert test["share_of_problems_candidate_lower"] == pytest.approx(0.45)
    assert test["hodges_lehmann"]["estimate"] == pytest.approx(-0.45)
    assert test["signed_rank_test"]["one_sided_p_candidate_lower"] < PRIMARY_LEVEL


def test_the_primary_analysis_of_a_run_without_one_of_the_two_evolutions_says_so():
    without_candidate = primary_analysis_specification(TRAINING_FAMILIES, 30, "final_validation", ["constants_only"])
    assert without_candidate["candidate_is_run"] is False
    assert "structure_and_constants" in without_candidate["reason_without_candidate"]
    without_control = primary_analysis_specification(
        TRAINING_FAMILIES, 30, "final_validation", ["structure_and_constants"]
    )
    assert without_control["candidate_is_run"] is True
    assert [claim["comparator_is_run"] for claim in without_control["claims"]] == [True, False]


def _test_with(one_sided_p_value, estimate):
    """A stored test with the entries that the primary analysis reads."""
    return {
        "problems": 10,
        "signed_rank_test": {"one_sided_p_candidate_lower": one_sided_p_value},
        "hodges_lehmann": {"estimate": estimate},
        "share_of_problems_candidate_lower": 0.7,
        "candidate_lower_on_problems": 7,
        "candidate_higher_on_problems": 3,
        "candidate_equal_on_problems": 0,
        "discordant_count_candidate_ends_above_initial": 1,
        "discordant_count_other_ends_above_initial": 2,
    }


def _comparison_with(tests_by_family_and_comparator):
    return {
        "tests": {
            "evolved": {
                family: {"final_validation_log_ratio": tests_of_family}
                for family, tests_of_family in tests_by_family_and_comparator.items()
            }
        }
    }


def _no_candidate_valid(flag):
    return {"no_candidate_valid": flag}


def test_the_primary_analysis_takes_the_largest_p_over_families_and_adjusts_the_two_claims_by_holm():
    specification = primary_analysis_specification(TRAINING_FAMILIES, 30, "final_validation", SEARCH_MODES)
    comparison = _comparison_with(
        {
            "teacher_student_streaming": {
                "adam_random_search": _test_with(0.01, -0.2),
                "constants_only": _test_with(0.03, -0.1),
            },
            "least_squares": {"adam_random_search": _test_with(0.02, -0.3), "constants_only": _test_with(0.2, 0.1)},
        }
    )
    selection_records = {
        "evolved": _no_candidate_valid(False),
        "adam_random_search": _no_candidate_valid(False),
        "constants_only": _no_candidate_valid(True),
    }
    result = primary_analysis_result(specification, comparison, "adam_random_search", selection_records)
    assert result["available"] is True and result["candidate_valid_on_selection_problems"] is True
    against_tuned_seed = result["claims"]["lower_than_the_best_tuned_seed"]
    against_control = result["claims"]["lower_than_constants_only"]
    assert against_tuned_seed["comparator"] == "adam_random_search"
    assert (
        against_tuned_seed["intersection_union_p_value"] == 0.02
        and against_control["intersection_union_p_value"] == 0.2
    )
    # Holm over the two claims: 2 x 0.02 and 1 x 0.2
    assert against_tuned_seed["holm_adjusted_p_value"] == pytest.approx(0.04)
    assert against_control["holm_adjusted_p_value"] == pytest.approx(0.2)
    assert against_tuned_seed["holds_at_level"] is True and against_control["holds_at_level"] is False
    assert against_tuned_seed["hodges_lehmann_estimate_below_zero_in_every_family"] is True
    assert against_control["hodges_lehmann_estimate_below_zero_in_every_family"] is False
    assert against_control["comparator_valid_on_selection_problems"] is False
    assert against_tuned_seed["by_family"]["least_squares"]["discordant_count_comparator_ends_above_initial"] == 2


def _primary_analysis_without_constants_only(candidate_failed_selection):
    specification = primary_analysis_specification(
        TRAINING_FAMILIES, 30, "final_validation", ["structure_and_constants"]
    )
    comparison = _comparison_with({family: {"sgd": _test_with(0.02, -0.3)} for family in TRAINING_FAMILIES})
    selection_records = {"evolved": _no_candidate_valid(candidate_failed_selection), "sgd": _no_candidate_valid(False)}
    return primary_analysis_result(specification, comparison, "sgd", selection_records)


def test_a_primary_claim_that_cannot_be_made_counts_with_p_value_1():
    result = _primary_analysis_without_constants_only(candidate_failed_selection=False)
    assert result["candidate_valid_on_selection_problems"] is True
    assert result["claims"]["lower_than_constants_only"]["available"] is False
    assert [claim["holm_adjusted_p_value"] for claim in result["claims"].values()] == pytest.approx([0.04, 1.0])
    assert result["claims"]["lower_than_the_best_tuned_seed"]["holds_at_level"] is True
    assert result["claims"]["lower_than_the_best_tuned_seed"]["reason_it_does_not_hold"] is None
    assert result["claims"]["lower_than_constants_only"]["holds_at_level"] is False
    assert result["claims"]["lower_than_constants_only"]["reason_it_does_not_hold"].startswith("not available")


def test_no_primary_claim_holds_in_a_run_whose_structure_search_failed_selection(capsys):
    result = _primary_analysis_without_constants_only(candidate_failed_selection=True)
    assert result["candidate_valid_on_selection_problems"] is False
    against_tuned_seed = result["claims"]["lower_than_the_best_tuned_seed"]
    # the tests are still made and reported, with the p-values of the run that did not fail selection
    assert against_tuned_seed["available"] is True
    assert against_tuned_seed["holm_adjusted_p_value"] == pytest.approx(0.04)
    assert against_tuned_seed["holds_at_level"] is False
    assert against_tuned_seed["reason_it_does_not_hold"] == FAILED_SELECTION_REASON
    assert "failed selection" in FAILED_SELECTION_REASON
    evolve_update_rules._print_primary_analysis(result)
    printed = capsys.readouterr().out
    assert "holds: yes" not in printed
    assert f"holds: no ({FAILED_SELECTION_REASON})" in printed


def test_the_primary_analysis_is_not_available_without_the_candidate():
    specification = primary_analysis_specification(TRAINING_FAMILIES, 30, "final_validation", ["constants_only"])
    result = primary_analysis_result(specification, _comparison_with({}), "sgd", {"sgd": _no_candidate_valid(False)})
    assert result["available"] is False and result["claims"] == {}
    assert result["reason"] == specification["reason_without_candidate"]
    run_specification = primary_analysis_specification(TRAINING_FAMILIES, 30, "final_validation", SEARCH_MODES)
    no_valid_rule = primary_analysis_result(
        run_specification, _comparison_with({}), "sgd", {"sgd": _no_candidate_valid(False)}
    )
    assert no_valid_rule["available"] is False and "no valid evolved rule" in no_valid_rule["reason"]
