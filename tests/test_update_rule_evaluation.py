import copy
import dataclasses
import hashlib
import json
import logging
import math
import os
import random
import shutil
import sys
import types

import numpy as np
import pytest
import torch
from torch.func import functional_call
from update_rule_test_helpers import WORKER_STATE_NAMES, connect, empty_rule, set_node

import evolve_update_rules
import update_rule_evaluation
from evolve_update_rules import (
    INVALID_FITNESS,
    LARGER_LEARNING_RATE_FACTORS,
    LARGER_UPDATE_SCALE_FACTORS,
    LEARNING_RATE_FACTORS,
    RANDOM_SEARCH_LEARNING_RATE_DECADES,
    SCORE_FIELD_BY_SELECTION_OBJECTIVE,
    SEARCH_MODES,
    SMALLER_LEARNING_RATE_FACTORS,
    SMALLER_UPDATE_SCALE_FACTORS,
    UPDATE_SCALE_FACTORS,
    CandidatePool,
    EvolutionResult,
    ScoredRule,
    SearchBudget,
    ValidationLossArea,
    add_holm_adjustment,
    apply_search_mode,
    assign_pareto_fitness,
    best_valid_or_best,
    check_rules_at_horizon,
    compare_on_held_out,
    evolve,
    hand_over_candidates,
    is_structurally_new,
    json_ready,
    largest_generation_count_for,
    load_neat_config,
    mark_rules_not_valid_before_held_out_scoring,
    per_problem_score_vector,
    random_search_over_seed_hyperparameters,
    resolve_best_tuned_seed,
    retune_update_scales,
    rule_quota_by_seed_rule,
    select_on_problems,
    select_on_problems_with_scores,
    selection_value,
    structure_signature,
    tune_seed_learning_rates,
    tune_seeds,
    tuned_seed_rule_names,
)
from update_rule_evaluation import (
    LOG_RATIO_CAP,
    LOG_RATIO_FLOOR,
    SCORE_FIELDS,
    TENSOR_FUNCTION_SETS,
    CodeChangedDuringRun,
    ExpectedCode,
    FamilyStandardization,
    ProblemOutcome,
    RuleEvaluator,
    RuleScore,
    capped_log_ratio,
    diverged_outcome,
    expecting_code,
    file_sha256,
    one_intra_op_thread,
    rule_content_key,
    run_rule_on_problem,
    score_rule,
    validation_checkpoint_steps,
)
from update_rule_graph import (
    OUTPUT_KEY_BY_NAME,
    SEED_RULES,
    UpdateRuleOptimizer,
    build_seed_genomes,
    rule_complexity,
    scale_learning_rate,
    scale_update,
    update_scale_of,
)
from update_rule_problems import (
    FAMILY_SEED_OFFSETS,
    PROBLEM_FAMILIES,
    STREAMING_BATCH_SIZE,
    STREAMING_POOL_STEPS,
    STREAMING_VALIDATION_SAMPLES,
    make_problem_suite,
    make_problems,
    problem_indices_by_family,
)
from update_rule_statistics import bootstrap_mean_interval, compare_candidate_with_baseline, holm_adjusted_p_values

TRAINING_FAMILIES = ["teacher_student_streaming", "least_squares"]


@pytest.fixture(scope="module")
def neat_config():
    return load_neat_config()


@pytest.fixture()
def seeds(neat_config):
    return build_seed_genomes(neat_config.genome_config)


def _scores_are_equal(first: RuleScore, second: RuleScore) -> bool:
    """Field-by-field equality in which NaN equals NaN (a streaming problem has no final training loss)."""
    if first.valid != second.valid or first.per_problem_diverged != second.per_problem_diverged:
        return False
    for field_name in SCORE_FIELDS:
        if not np.array_equal(getattr(first, field_name), getattr(second, field_name), equal_nan=True):
            return False
        if not np.array_equal(
            getattr(first, f"per_problem_{field_name}"), getattr(second, f"per_problem_{field_name}"), equal_nan=True
        ):
            return False
    if set(first.family_means) != set(second.family_means):
        return False
    return all(
        np.array_equal(
            [first.family_means[family][field_name] for field_name in SCORE_FIELDS],
            [second.family_means[family][field_name] for field_name in SCORE_FIELDS],
            equal_nan=True,
        )
        for family in first.family_means
    )


class PreparedScoreEvaluator:
    """Stands in for a RuleEvaluator: returns the score a function assigns to each genome and counts every
    genome it is given as a rule run."""

    def __init__(self, problems, score_of_genome):
        self.problems = list(problems)
        self.score_of_genome = score_of_genome
        self.rules_run = 0
        self.scored_genomes = []

    def score_many(self, genomes):
        self.rules_run += len(genomes)
        self.scored_genomes.extend(genomes)
        return [self.score_of_genome(genome) for genome in genomes]

    def score(self, genome):
        return self.score_many([genome])[0]


class CachingScoreEvaluator(PreparedScoreEvaluator):
    """A PreparedScoreEvaluator that, like RuleEvaluator, scores and counts each content key once."""

    def __init__(self, problems, score_of_genome):
        super().__init__(problems, score_of_genome)
        self.score_by_content_key = {}

    def score_many(self, genomes):
        scores = []
        for genome in genomes:
            content_key = rule_content_key(genome)
            if content_key not in self.score_by_content_key:
                self.score_by_content_key[content_key] = self.score_of_genome(genome)
                self.rules_run += 1
            scores.append(self.score_by_content_key[content_key])
        self.scored_genomes.extend(genomes)
        return scores


def _score_with_fields(field_values_by_family, valid=True):
    """A RuleScore with one problem per family; ``field_values_by_family[family][field]`` sets each field, and a
    field that is not given takes the value of the final validation loss."""
    families = list(field_values_by_family)
    per_problem = {
        field_name: [
            float(
                field_values_by_family[family].get(
                    field_name, field_values_by_family[family]["final_validation_log_ratio"]
                )
            )
            for family in families
        ]
        for field_name in SCORE_FIELDS
    }
    return RuleScore(
        valid,
        float(np.mean(per_problem["final_validation_log_ratio"])),
        float(np.mean(per_problem["training_area_log_ratio"])),
        per_problem["final_validation_log_ratio"],
        per_problem["training_area_log_ratio"],
        float(np.mean(per_problem["validation_area_log_ratio"])),
        float(np.mean(per_problem["final_training_log_ratio"])),
        per_problem["validation_area_log_ratio"],
        per_problem["final_training_log_ratio"],
        [False] * len(families),
        {
            family: {field_name: per_problem[field_name][index] for field_name in SCORE_FIELDS}
            for index, family in enumerate(families)
        },
    )


def _score_with_family_means(family_means, valid=True, diverged_problems=0):
    """A RuleScore whose four fields have the given mean in each family (one problem per family)."""
    families = list(family_means)
    per_problem = [family_means[family] for family in families]
    overall_mean = float(np.mean(per_problem))
    return RuleScore(
        valid,
        overall_mean,
        overall_mean,
        list(per_problem),
        list(per_problem),
        overall_mean,
        overall_mean,
        list(per_problem),
        list(per_problem),
        [index < diverged_problems for index in range(len(families))],
        {family: {field_name: family_means[family] for field_name in SCORE_FIELDS} for family in families},
    )


# --------------------------------------------------------------------------------------------------
# Running a rule on a problem
# --------------------------------------------------------------------------------------------------
# Checkpoints after which the validation loss enters the validation area, written out by hand.
CHECKPOINT_STEPS_BY_STEP_COUNT = {
    3: [1, 2, 3],
    12: [1, 2, 4, 5, 6, 7, 8, 10, 11, 12],
    30: [3, 6, 9, 12, 15, 18, 21, 24, 27, 30],
}


def _per_tensor_reference(genome, genome_config, problem, steps):
    """Train with one rule application per parameter tensor and a batch loop written here: step t of a
    streaming problem uses samples [64 t, 64 (t + 1)) of the pool. Returns the four log ratios."""
    optimizer = UpdateRuleOptimizer(genome, genome_config)
    parameters = {name: value.clone().requires_grad_(True) for name, value in problem.initial_parameters.items()}
    loss_function = {
        "mean_squared_error": torch.nn.functional.mse_loss,
        "cross_entropy": torch.nn.functional.cross_entropy,
    }[problem.loss_name]

    def loss_on(current_parameters, inputs, targets):
        return loss_function(functional_call(problem.model, current_parameters, (inputs,)), targets)

    def validation_loss(current_parameters):
        with torch.no_grad():
            return float(loss_on(current_parameters, problem.validation_inputs, problem.validation_targets))

    def full_training_loss(current_parameters):
        with torch.no_grad():
            return float(loss_on(current_parameters, problem.train_inputs, problem.train_targets))

    initial_validation_loss = validation_loss(parameters)
    initial_training_loss = full_training_loss(parameters)
    previous_loss = torch.zeros(())
    batch_losses, validation_losses_after_step = [], []
    for step_index in range(steps):
        if problem.is_streaming:
            first_sample = step_index * STREAMING_BATCH_SIZE
            batch = slice(first_sample, first_sample + STREAMING_BATCH_SIZE)
            inputs, targets = problem.train_inputs[batch], problem.train_targets[batch]
        else:
            inputs, targets = problem.train_inputs, problem.train_targets
        loss = loss_on(parameters, inputs, targets)
        batch_losses.append(float(loss.detach()))
        names = list(parameters)
        gradients = torch.autograd.grad(loss, [parameters[name] for name in names], allow_unused=True)
        new_values = optimizer.step(
            loss.detach(), previous_loss, [(name, parameters[name].detach()) for name in names], gradients
        )
        parameters = {name: new_values[name].detach().requires_grad_(True) for name in names}
        previous_loss = loss.detach()
        validation_losses_after_step.append(validation_loss(parameters))
    checkpoint_losses = [validation_losses_after_step[step - 1] for step in CHECKPOINT_STEPS_BY_STEP_COUNT[steps]]
    return {
        "final_validation_log_ratio": math.log(validation_losses_after_step[-1] / initial_validation_loss),
        "training_area_log_ratio": math.log(float(np.mean(batch_losses)) / batch_losses[0]),
        "validation_area_log_ratio": math.log(float(np.mean(checkpoint_losses)) / initial_validation_loss),
        "final_training_log_ratio": (
            float("nan") if problem.is_streaming else math.log(full_training_loss(parameters) / initial_training_loss)
        ),
    }


def _rule_that_reads_both_losses():
    """parameter_update = -0.01 * gradient - 0.01 * gradient * loss - 0.01 * gradient * previous_loss."""
    rule = empty_rule()
    for node_key, loss_input in ((910, "loss"), (911, "previous_loss")):
        set_node(rule, node_key, aggregation="product")
        connect(rule, "gradient", node_key, 1.0)
        connect(rule, loss_input, node_key, 1.0)
        connect(rule, node_key, "parameter_update", -0.01)
    connect(rule, "gradient", "parameter_update", -0.01)
    return rule


@pytest.mark.parametrize("steps", [12, 30])
@pytest.mark.parametrize("family", sorted(PROBLEM_FAMILIES))
def test_flat_evaluation_matches_one_rule_application_per_tensor(family, steps, seeds, neat_config):
    problems = make_problems(2, random_seed=11, family=family)
    rules = {name: seeds[name] for name in ("sgd", "momentum", "adam", "lion")}
    rules["reads_both_losses"] = _rule_that_reads_both_losses()
    for rule_name, rule in rules.items():
        optimizer = UpdateRuleOptimizer(rule, neat_config.genome_config)
        for problem in problems:
            expected = _per_tensor_reference(rule, neat_config.genome_config, problem, steps)
            outcome = run_rule_on_problem(optimizer, problem, steps)
            assert not outcome.diverged, (rule_name, family)
            for field_name in SCORE_FIELDS:
                expected_value, actual_value = expected[field_name], getattr(outcome, field_name)
                if math.isnan(expected_value):
                    assert math.isnan(actual_value), (rule_name, family, field_name)
                else:
                    assert actual_value == pytest.approx(expected_value, abs=1e-5), (rule_name, family, field_name)


def test_validation_checkpoints_are_the_steps_written_out_by_hand():
    for steps, checkpoint_steps in CHECKPOINT_STEPS_BY_STEP_COUNT.items():
        assert validation_checkpoint_steps(steps) == checkpoint_steps


def test_validation_checkpoints_end_at_the_last_step_and_are_at_most_ten():
    for steps in (1, 3, 10, 30, 150, 1000):
        checkpoints = validation_checkpoint_steps(steps)
        assert checkpoints[-1] == steps
        assert checkpoints == sorted(set(checkpoints))
        assert 1 <= len(checkpoints) <= 10
        assert checkpoints[0] >= 1


def test_capped_log_ratio_has_a_cap_for_divergence_and_a_lower_floor_for_tiny_losses():
    assert capped_log_ratio(float("nan"), 1.0) == LOG_RATIO_CAP
    assert capped_log_ratio(float("inf"), 1.0) == LOG_RATIO_CAP
    assert capped_log_ratio(1e9, 1.0) == LOG_RATIO_CAP
    assert capped_log_ratio(0.0, 1.0) == LOG_RATIO_FLOOR
    assert capped_log_ratio(1e-30, 1.0) == LOG_RATIO_FLOOR
    assert capped_log_ratio(0.5, 1.0) == pytest.approx(math.log(0.5))
    assert capped_log_ratio(1e-8, 1.0) == pytest.approx(math.log(1e-8))  # above the floor: reported unchanged
    assert LOG_RATIO_FLOOR < -LOG_RATIO_CAP


def test_a_diverging_rule_gets_the_cap_on_every_quantity_and_is_counted(seeds, neat_config):
    problems = make_problems(1, random_seed=5)
    diverging = scale_learning_rate(seeds["sgd"], 1.0e12)
    score = score_rule(diverging, neat_config.genome_config, problems, steps=10)
    assert not score.valid
    for field_name in SCORE_FIELDS:
        assert getattr(score, field_name) == LOG_RATIO_CAP
    assert score.per_problem_diverged == [True]
    assert score.diverged_problem_count == 1


def test_a_rule_that_diverges_on_one_problem_is_invalid_even_when_its_mean_improves(monkeypatch, seeds, neat_config):
    problems = make_problems(4, random_seed=5, family="least_squares")
    good_outcome = ProblemOutcome(-5.0, -5.0, -5.0, -5.0)
    outcome_by_problem = {id(problem): good_outcome for problem in problems}
    monkeypatch.setattr(
        update_rule_evaluation,
        "run_rule_on_problems",
        lambda optimizer, problems, steps: [outcome_by_problem[id(problem)] for problem in problems],
    )
    assert score_rule(seeds["sgd"], neat_config.genome_config, problems, steps=3).valid
    outcome_by_problem[id(problems[2])] = diverged_outcome(problems[2])
    score = score_rule(seeds["sgd"], neat_config.genome_config, problems, steps=3)
    assert score.final_validation_log_ratio == pytest.approx((3 * -5.0 + LOG_RATIO_CAP) / 4)
    assert score.final_validation_log_ratio < 0.0
    assert score.diverged_problem_count == 1 and not score.valid


def test_a_rule_must_lower_validation_loss_in_every_family(monkeypatch, seeds, neat_config):
    problems = make_problem_suite(["least_squares", "mixture_classification_streaming"], 1, random_seed=5)
    outcome_by_family = {
        "least_squares": ProblemOutcome(-9.0, -9.0, -9.0, -9.0),
        "mixture_classification_streaming": ProblemOutcome(0.2, -0.1, 0.1, float("nan")),
    }
    monkeypatch.setattr(
        update_rule_evaluation,
        "run_rule_on_problems",
        lambda optimizer, problems, steps: [outcome_by_family[problem.family] for problem in problems],
    )
    score = score_rule(seeds["sgd"], neat_config.genome_config, problems, steps=3)
    assert score.final_validation_log_ratio == pytest.approx(-4.4)  # the mean over both families improves
    assert not score.valid
    assert score.family_means["least_squares"]["final_validation_log_ratio"] == -9.0
    assert score.final_training_log_ratio == -9.0  # the mean skips the streaming problem, which has none
    assert math.isnan(score.family_means["mixture_classification_streaming"]["final_training_log_ratio"])
    outcome_by_family["mixture_classification_streaming"] = ProblemOutcome(-0.2, -0.1, -0.1, float("nan"))
    assert score_rule(seeds["sgd"], neat_config.genome_config, problems, steps=3).valid


def test_validation_area_lies_between_the_best_and_worst_checkpoint(seeds, neat_config):
    problem = make_problems(1, random_seed=7)[0]
    optimizer = UpdateRuleOptimizer(seeds["sgd"], neat_config.genome_config)
    checkpoint_log_ratios = [
        run_rule_on_problem(optimizer, problem, steps=checkpoint_step).final_validation_log_ratio
        for checkpoint_step in validation_checkpoint_steps(20)
    ]
    outcome = run_rule_on_problem(optimizer, problem, steps=20)
    assert min(checkpoint_log_ratios) - 1e-9 <= outcome.validation_area_log_ratio <= max(checkpoint_log_ratios) + 1e-9
    assert outcome.final_validation_log_ratio == pytest.approx(checkpoint_log_ratios[-1], abs=1e-9)


def test_a_streaming_problem_has_no_final_training_loss_and_a_full_batch_problem_has_one(seeds, neat_config):
    optimizer = UpdateRuleOptimizer(seeds["sgd"], neat_config.genome_config)
    streaming_problem = make_problems(1, random_seed=8, family="teacher_student_streaming")[0]
    full_batch_problem = make_problems(1, random_seed=8, family="least_squares")[0]
    assert math.isnan(run_rule_on_problem(optimizer, streaming_problem, steps=4).final_training_log_ratio)
    assert math.isfinite(run_rule_on_problem(optimizer, full_batch_problem, steps=4).final_training_log_ratio)


def test_scoring_runs_with_one_thread_and_restores_the_setting():
    previous_thread_count = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        with one_intra_op_thread():
            assert torch.get_num_threads() == 1
        assert torch.get_num_threads() == 2
    finally:
        torch.set_num_threads(previous_thread_count)


# --------------------------------------------------------------------------------------------------
# The evaluator
# --------------------------------------------------------------------------------------------------
def test_rule_evaluator_agrees_with_score_rule_and_runs_each_rule_once(seeds, neat_config):
    problems = make_problem_suite(TRAINING_FAMILIES, 1, random_seed=3)
    genomes = [seeds["sgd"], seeds["adam"], copy.deepcopy(seeds["sgd"])]
    genomes[2].key = 12345  # same rule under another genome key
    with RuleEvaluator(problems, steps=8) as evaluator:
        scores = evaluator.score_many(genomes)
        assert evaluator.rules_run == 2
        evaluator.score_many(genomes)
        assert evaluator.rules_run == 2
    for genome, score in zip(genomes, scores):
        assert _scores_are_equal(score, score_rule(genome, neat_config.genome_config, problems, steps=8))
    assert scores[0] is scores[2]
    assert set(scores[0].family_means) == set(TRAINING_FAMILIES)


def test_rule_content_key_separates_rules_that_differ_in_one_constant_or_in_update_scale(seeds):
    changed = scale_learning_rate(seeds["adam"], 1.5)
    assert rule_content_key(seeds["adam"]) != rule_content_key(changed)
    assert rule_content_key(seeds["adam"]) == rule_content_key(copy.deepcopy(seeds["adam"]))
    assert rule_content_key(seeds["adam"]) != rule_content_key(scale_update(seeds["adam"], 1.5))
    assert rule_content_key(scale_update(seeds["adam"], 1.0)) == rule_content_key(seeds["adam"])


def test_worker_processes_give_the_scores_of_a_single_process(seeds):
    problems = make_problem_suite(TRAINING_FAMILIES, 1, random_seed=4)
    genomes = [seeds[name] for name in ("sgd", "momentum", "rmsprop", "adam")]
    with RuleEvaluator(problems, steps=5) as single_process_evaluator:
        expected = single_process_evaluator.score_many(genomes)
    with RuleEvaluator(problems, steps=5, worker_count=2) as worker_evaluator:
        actual = worker_evaluator.score_many(genomes)
    for expected_score, actual_score in zip(expected, actual):
        assert _scores_are_equal(expected_score, actual_score)


# --------------------------------------------------------------------------------------------------
# The code that a run expects
# --------------------------------------------------------------------------------------------------
def expected_code_of_this_checkout() -> ExpectedCode:
    """What a run started now would expect: the start record of the repository files that this process has loaded
    and of the NEAT config."""
    code = evolve_update_rules.code_state(
        evolve_update_rules.DEFAULT_CONFIG_FILE, evolve_update_rules.loaded_source_files()
    )
    return evolve_update_rules.code_expectation(code)


def test_worker_processes_that_expect_the_code_they_load_give_the_scores_of_a_single_process(seeds):
    problems = make_problem_suite(TRAINING_FAMILIES, 1, random_seed=4)
    genomes = [seeds[name] for name in ("sgd", "momentum", "rmsprop", "adam")]
    with RuleEvaluator(problems, steps=5) as single_process_evaluator:
        expected = single_process_evaluator.score_many(genomes)
    with expecting_code(expected_code_of_this_checkout()):
        with RuleEvaluator(problems, steps=5, worker_count=2) as worker_evaluator:
            actual = worker_evaluator.score_many(genomes)
    for expected_score, actual_score in zip(expected, actual):
        assert _scores_are_equal(expected_score, actual_score)


def test_worker_processes_that_load_code_other_than_the_expected_raise_on_the_first_scoring_call(seeds, monkeypatch):
    """The comparison in this process before the workers start is left out, as for a file changed while they
    start, so that the workers meet the differences."""
    monkeypatch.setattr(update_rule_evaluation, "check_recorded_source_files", lambda code: None)
    problems = make_problem_suite(TRAINING_FAMILIES, 1, random_seed=4)
    code = expected_code_of_this_checkout()
    assert {"update_rule_graph.py", "update_rule_problems.py"} <= set(code.source_file_sha256)
    source_file_sha256 = {**code.source_file_sha256, "update_rule_graph.py": "0" * 64}
    del source_file_sha256["update_rule_problems.py"]
    with expecting_code(dataclasses.replace(code, source_file_sha256=source_file_sha256)):
        with RuleEvaluator(problems, steps=5, worker_count=2) as worker_evaluator:
            with pytest.raises(CodeChangedDuringRun) as raised:
                worker_evaluator.score_many([seeds["sgd"], seeds["adam"]])
    message = str(raised.value)
    assert f"update_rule_graph.py: SHA-256 {code.source_file_sha256['update_rule_graph.py']}" in message
    assert "update_rule_problems.py: a repository file that the start record does not list" in message
    assert update_rule_evaluation.expected_code() is None


def test_an_evaluator_compares_the_recorded_files_and_reads_their_change_times_before_it_starts_its_workers(
    monkeypatch,
):
    """A worker that cannot import a recorded file ends before its initializer runs, and a pool replaces it with a
    new one without end, so the evaluator compares the files before it starts the pool."""
    initializer_arguments_of_the_pools = []

    class _ContextOfPoolsThatRunNothing:
        def Pool(self, processes, initializer, initargs):
            initializer_arguments_of_the_pools.append(initargs)
            return types.SimpleNamespace(close=lambda: None, join=lambda: None, terminate=lambda: None)

    monkeypatch.setattr(
        update_rule_evaluation.multiprocessing, "get_context", lambda method: _ContextOfPoolsThatRunNothing()
    )
    problems = make_problem_suite(["least_squares"], 1, random_seed=4)
    code = expected_code_of_this_checkout()
    with expecting_code(code):
        with RuleEvaluator(problems, steps=3, worker_count=2):
            pass
    change_times = update_rule_evaluation.recorded_file_change_times(code)
    assert None not in change_times.values()
    assert initializer_arguments_of_the_pools == [(problems, 3, "batched", code, change_times)]
    source_file_sha256 = {**code.source_file_sha256, "update_rule_graph.py": "0" * 64}
    with expecting_code(dataclasses.replace(code, source_file_sha256=source_file_sha256)):
        with pytest.raises(CodeChangedDuringRun) as raised:
            RuleEvaluator(problems, steps=3, worker_count=2)
    assert len(initializer_arguments_of_the_pools) == 1
    assert str(raised.value) == (
        "the code differs from the start record of the run when a pool of workers is to start: update_rule_graph.py:"
        f" SHA-256 {code.source_file_sha256['update_rule_graph.py']}, the start record has {'0' * 64}"
    )


def test_a_worker_reports_a_recorded_file_written_after_its_pool_started(tmp_path, monkeypatch, seeds):
    """The worker can have loaded the file while it differed, even when it has the recorded SHA-256 again."""
    for name in WORKER_STATE_NAMES:
        monkeypatch.setattr(update_rule_evaluation, name, getattr(update_rule_evaluation, name))
    file_names = ("kept.py", "rewritten.py")
    for file_name in file_names:
        (tmp_path / file_name).write_text("value = 1\n")
    code = ExpectedCode(
        str(tmp_path), {name: file_sha256(tmp_path / name) for name in file_names}, config_file_sha256="0" * 64
    )
    change_times = update_rule_evaluation.recorded_file_change_times(code)
    rewritten_file = tmp_path / "rewritten.py"
    rewritten_file.write_text("value = 2\n")
    rewritten_file.write_text("value = 1\n")
    # The modification time is set as well, for a file system whose clock does not tell the writes apart.
    os.utime(rewritten_file, ns=(os.stat(rewritten_file).st_atime_ns, change_times["rewritten.py"][0] + 1))
    for file_name in file_names:
        module = types.ModuleType(f"module_of_the_test_{file_name[:-3]}")
        module.__file__ = str(tmp_path / file_name)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    update_rule_evaluation._initialize_worker(
        make_problem_suite(["least_squares"], 1, random_seed=4), 3, "batched", code, change_times
    )
    with pytest.raises(CodeChangedDuringRun) as raised:
        update_rule_evaluation._score_in_worker(seeds["sgd"])
    assert str(raised.value).endswith(
        "differs from the start record of the run: rewritten.py: written after the pool of workers started, so a"
        " worker can have loaded a content other than the recorded one (the SHA-256 that the file has now is the"
        " recorded one)"
    )


def test_a_worker_compares_its_modules_before_a_task_and_again_after_it(tmp_path, monkeypatch, seeds):
    """A module that scoring loads is compared before the score is used, and the next task stops before it
    scores."""
    for name in WORKER_STATE_NAMES:
        monkeypatch.setattr(update_rule_evaluation, name, getattr(update_rule_evaluation, name))
    (tmp_path / "loaded_while_scoring.py").write_text("value = 1\n")
    recorded_sha256 = {"loaded_while_scoring.py": hashlib.sha256(b"value = 0\n").hexdigest()}
    update_rule_evaluation._initialize_worker(
        make_problem_suite(["least_squares"], 1, random_seed=4),
        3,
        "batched",
        ExpectedCode(str(tmp_path), recorded_sha256, config_file_sha256="0" * 64),
    )
    real_score_rule = update_rule_evaluation.score_rule
    scored_genomes = []

    def score_rule_that_loads_a_module(genome, *arguments):
        scored_genomes.append(genome)
        module = types.ModuleType("module_of_the_test_loaded_while_scoring")
        module.__file__ = str(tmp_path / "loaded_while_scoring.py")
        monkeypatch.setitem(sys.modules, module.__name__, module)
        return real_score_rule(genome, *arguments)

    monkeypatch.setattr(update_rule_evaluation, "score_rule", score_rule_that_loads_a_module)
    for genome in (seeds["sgd"], seeds["adam"]):
        with pytest.raises(CodeChangedDuringRun, match="loaded_while_scoring.py: SHA-256"):
            update_rule_evaluation._score_in_worker(genome)
    assert scored_genomes == [seeds["sgd"]]


def test_a_worker_compares_the_repository_modules_that_it_loads_after_it_started(tmp_path, monkeypatch, seeds):
    for name in WORKER_STATE_NAMES:
        monkeypatch.setattr(update_rule_evaluation, name, getattr(update_rule_evaluation, name))
    for file_name, text in (("unchanged.py", "value = 1\n"), ("changed.py", "value = 2\n"), ("unlisted.py", "")):
        (tmp_path / file_name).write_text(text)
    recorded_sha256 = {
        "unchanged.py": file_sha256(tmp_path / "unchanged.py"),
        "changed.py": hashlib.sha256(b"value = 0\n").hexdigest(),
    }
    problems = make_problem_suite(["least_squares"], 1, random_seed=4)
    update_rule_evaluation._initialize_worker(
        problems, 3, "batched", ExpectedCode(str(tmp_path), recorded_sha256, config_file_sha256="0" * 64)
    )

    def load_module_of(file_name):
        module = types.ModuleType(f"module_of_the_test_{file_name[:-3]}")
        module.__file__ = str(tmp_path / file_name)
        monkeypatch.setitem(sys.modules, module.__name__, module)

    expected_score = score_rule(seeds["sgd"], TENSOR_FUNCTION_SETS, problems, 3)
    assert _scores_are_equal(update_rule_evaluation._score_in_worker(seeds["sgd"]), expected_score)
    load_module_of("unchanged.py")
    assert _scores_are_equal(update_rule_evaluation._score_in_worker(seeds["sgd"]), expected_score)
    load_module_of("changed.py")
    load_module_of("unlisted.py")
    for _ in range(2):  # the worker stays stopped
        with pytest.raises(CodeChangedDuringRun) as raised:
            update_rule_evaluation._score_in_worker(seeds["sgd"])
        assert str(raised.value).endswith(
            f"changed.py: SHA-256 {file_sha256(tmp_path / 'changed.py')}, the start record has"
            f" {recorded_sha256['changed.py']}; unlisted.py: a repository file that the start record does not list"
        )


def test_a_neat_config_changed_after_the_start_record_makes_the_next_load_raise(tmp_path):
    config_file = tmp_path / "neat-config-update-rules"
    shutil.copyfile(evolve_update_rules.DEFAULT_CONFIG_FILE, config_file)
    code = evolve_update_rules.code_state(str(config_file), [], repository_directory=str(tmp_path))
    with expecting_code(evolve_update_rules.code_expectation(code)):
        assert load_neat_config(str(config_file)).pop_size == load_neat_config().pop_size
        config_file.write_text(config_file.read_text() + "# a comment added during the run\n")
        with pytest.raises(CodeChangedDuringRun, match=f"the NEAT config {config_file} has the SHA-256"):
            load_neat_config(str(config_file))
    # Outside a run no config is checked.
    assert load_neat_config(str(config_file)).pop_size == load_neat_config().pop_size


def test_the_neat_config_is_compared_before_and_after_it_is_parsed(tmp_path, monkeypatch):
    """A config that can no longer be parsed raises CodeChangedDuringRun and not a parse error, and a config changed
    while it is parsed raises in the same load."""
    config_file = tmp_path / "neat-config-update-rules"
    shutil.copyfile(evolve_update_rules.DEFAULT_CONFIG_FILE, config_file)
    original_text = config_file.read_text()
    code = evolve_update_rules.code_state(str(config_file), [], repository_directory=str(tmp_path))
    real_config_type = evolve_update_rules.neat.Config

    def config_that_changes_while_it_is_parsed(*arguments):
        config = real_config_type(*arguments)
        config_file.write_text(original_text + "# a comment added while the config was parsed\n")
        return config

    with expecting_code(evolve_update_rules.code_expectation(code)):
        config_file.write_text("a line before every section\n" + original_text)
        with pytest.raises(CodeChangedDuringRun, match="the NEAT config"):
            load_neat_config(str(config_file))
        config_file.write_text(original_text)
        monkeypatch.setattr(evolve_update_rules.neat, "Config", config_that_changes_while_it_is_parsed)
        with pytest.raises(CodeChangedDuringRun, match="the NEAT config"):
            load_neat_config(str(config_file))


# --------------------------------------------------------------------------------------------------
# Problems
# --------------------------------------------------------------------------------------------------
def test_make_problems_is_deterministic_and_restores_the_random_state():
    random.seed(99)
    np.random.seed(99)
    torch.manual_seed(99)
    expected_draws = (random.random(), float(np.random.rand()), float(torch.rand(())))
    random.seed(99)
    np.random.seed(99)
    torch.manual_seed(99)
    for family in PROBLEM_FAMILIES:
        first = make_problems(2, random_seed=21, family=family)
        second = make_problems(2, random_seed=21, family=family)
        other = make_problems(2, random_seed=22, family=family)
        for first_problem, second_problem in zip(first, second):
            assert torch.equal(first_problem.train_inputs, second_problem.train_inputs)
            assert torch.equal(first_problem.train_targets, second_problem.train_targets)
            assert torch.equal(first_problem.validation_targets, second_problem.validation_targets)
            assert torch.equal(first_problem.initial_flat_parameters, second_problem.initial_flat_parameters)
            assert first_problem.family == family
        assert not all(
            first_problem.train_inputs.shape == other_problem.train_inputs.shape
            and torch.equal(first_problem.train_inputs, other_problem.train_inputs)
            for first_problem, other_problem in zip(first, other)
        )
    assert (random.random(), float(np.random.rand()), float(torch.rand(()))) == expected_draws


def test_make_problems_rejects_an_unknown_family():
    with pytest.raises(ValueError):
        make_problems(1, random_seed=0, family="no_such_family")
    with pytest.raises(ValueError):
        make_problem_suite(["least_squares", "no_such_family"], 1, random_seed=0)


@pytest.mark.parametrize(
    "family", ["noisy_regression_streaming", "teacher_student_streaming", "mixture_classification_streaming"]
)
def test_a_streaming_problem_uses_each_sample_once_until_its_pool_is_exhausted(family):
    problem = make_problems(1, random_seed=8, family=family)[0]
    assert problem.is_streaming and problem.batch_size == STREAMING_BATCH_SIZE
    assert problem.train_inputs.shape[0] == STREAMING_BATCH_SIZE * STREAMING_POOL_STEPS
    assert problem.validation_inputs.shape[0] == STREAMING_VALIDATION_SAMPLES
    assert problem.steps_without_sample_reuse() == STREAMING_POOL_STEPS
    first_inputs, first_targets = problem.training_batch(0)
    second_inputs, _ = problem.training_batch(1)
    assert first_inputs.shape[0] == STREAMING_BATCH_SIZE and first_targets.shape[0] == STREAMING_BATCH_SIZE
    assert torch.equal(first_inputs, problem.train_inputs[:STREAMING_BATCH_SIZE])
    assert torch.equal(second_inputs, problem.train_inputs[STREAMING_BATCH_SIZE : 2 * STREAMING_BATCH_SIZE])
    last_inputs, _ = problem.training_batch(STREAMING_POOL_STEPS - 1)
    assert torch.equal(last_inputs, problem.train_inputs[-STREAMING_BATCH_SIZE:])
    wrapped_inputs, _ = problem.training_batch(STREAMING_POOL_STEPS)
    assert torch.equal(wrapped_inputs, first_inputs)


@pytest.mark.parametrize("family", ["noisy_regression_full_batch", "least_squares"])
def test_a_full_batch_problem_returns_every_training_sample_at_every_step(family):
    problem = make_problems(1, random_seed=8, family=family)[0]
    inputs, targets = problem.training_batch(17)
    assert inputs is problem.train_inputs and targets is problem.train_targets
    assert not problem.is_streaming and problem.steps_without_sample_reuse() is None


def test_unflatten_returns_the_initial_parameters():
    for family in PROBLEM_FAMILIES:
        problem = make_problems(1, random_seed=2, family=family)[0]
        rebuilt = problem.unflatten(problem.initial_flat_parameters)
        assert list(rebuilt) == list(problem.initial_parameters)
        for name, value in problem.initial_parameters.items():
            assert torch.equal(rebuilt[name], value)


def test_problem_suite_holds_every_family_in_order_and_draws_each_from_its_own_seed():
    families = sorted(PROBLEM_FAMILIES)
    suite = make_problem_suite(families, problems_per_family=2, random_seed=6)
    assert [problem.family for problem in suite] == [family for family in families for _ in range(2)]
    assert problem_indices_by_family(suite) == {
        family: [2 * family_index, 2 * family_index + 1] for family_index, family in enumerate(families)
    }
    assert len(set(FAMILY_SEED_OFFSETS.values())) == len(PROBLEM_FAMILIES)
    for family in ("least_squares", "teacher_student_streaming"):
        from_suite = [problem for problem in suite if problem.family == family]
        direct = make_problems(2, random_seed=6 + FAMILY_SEED_OFFSETS[family], family=family)
        for suite_problem, direct_problem in zip(from_suite, direct):
            assert torch.equal(suite_problem.train_inputs, direct_problem.train_inputs)


def test_least_squares_validation_loss_is_the_exact_excess_risk():
    for problem in make_problems(6, random_seed=14, family="least_squares"):
        dimension = int(problem.details["dimension"])
        validation_inputs = problem.validation_inputs.double().numpy()
        validation_targets = problem.validation_targets.double().numpy()[:, 0]
        hessian = validation_inputs.T @ validation_inputs / dimension
        optimum = np.linalg.solve(validation_inputs, validation_targets)
        eigenvalues = np.linalg.eigvalsh(hessian)
        assert eigenvalues[-1] == pytest.approx(problem.details["largest_eigenvalue"], rel=1e-3)
        assert eigenvalues[-1] / eigenvalues[0] == pytest.approx(problem.details["condition_number"], rel=2e-2)
        assert 10.0 <= problem.details["condition_number"] <= 1000.0 and 10 <= dimension <= 50
        off_diagonal_size = np.abs(hessian - np.diag(np.diag(hessian))).max()
        assert (off_diagonal_size < 1e-6) == (problem.details["is_rotated"] == 0.0)
        # the model starts at zero, so the first validation loss is optimum^T H optimum
        assert torch.count_nonzero(problem.initial_flat_parameters) == 0
        assert problem.validation_loss(problem.initial_flat_parameters) == pytest.approx(
            float(optimum @ hessian @ optimum), rel=1e-3
        )
        # and for any other parameter vector it is (w - optimum)^T H (w - optimum)
        generator = np.random.default_rng(0)
        other_parameters = generator.standard_normal(dimension)
        expected_excess_risk = float((other_parameters - optimum) @ hessian @ (other_parameters - optimum))
        actual = problem.validation_loss(torch.tensor(other_parameters, dtype=torch.float32))
        assert actual == pytest.approx(expected_excess_risk, rel=1e-3)
        # the optimum fits the noise-free training targets
        optimum_tensor = torch.tensor(optimum, dtype=torch.float32)
        initial_training_loss = float(
            problem.loss(problem.initial_flat_parameters, problem.train_inputs, problem.train_targets)
        )
        optimum_training_loss = float(problem.loss(optimum_tensor, problem.train_inputs, problem.train_targets))
        assert optimum_training_loss < 1e-6 * initial_training_loss
        assert problem.train_inputs.shape == (4 * dimension, dimension)


def test_mixture_classification_reports_the_bayes_cross_entropy_below_the_untrained_loss():
    for problem in make_problems(4, random_seed=15, family="mixture_classification_streaming"):
        class_count = int(problem.details["class_count"])
        assert problem.loss_name == "cross_entropy"
        assert problem.train_targets.dtype == torch.long
        assert int(problem.train_targets.min()) >= 0 and int(problem.train_targets.max()) == class_count - 1
        predictions = functional_call(
            problem.model, problem.unflatten(problem.initial_flat_parameters), (problem.validation_inputs,)
        )
        assert predictions.shape == (STREAMING_VALIDATION_SAMPLES, class_count)
        assert 0.0 < problem.details["bayes_cross_entropy"] < math.log(class_count)
        assert problem.details["bayes_cross_entropy"] < problem.validation_loss(problem.initial_flat_parameters)
        assert 0.0 <= problem.details["bayes_error_rate"] < 1.0 - 1.0 / class_count


def test_teacher_student_targets_are_standardized():
    for problem in make_problems(4, random_seed=16, family="teacher_student_streaming"):
        assert abs(float(problem.validation_targets.mean())) < 0.25
        assert 0.6 < float(problem.validation_targets.std()) < 1.5
        assert math.isfinite(problem.validation_loss(problem.initial_flat_parameters))
        assert problem.train_inputs.shape[1] == int(problem.details["input_dimension"])


# --------------------------------------------------------------------------------------------------
# Standardization across families
# --------------------------------------------------------------------------------------------------
def _standardization_of_families_a_and_b():
    return FamilyStandardization(
        center={
            "a": {field_name: -1.0 for field_name in SCORE_FIELDS},
            "b": {field_name: -10.0 for field_name in SCORE_FIELDS},
        },
        scale={
            "a": {field_name: 0.1 for field_name in SCORE_FIELDS},
            "b": {field_name: 2.0 for field_name in SCORE_FIELDS},
        },
    )


def test_family_standardization_averages_standardized_family_means():
    standardization = _standardization_of_families_a_and_b()
    score = _score_with_family_means({"a": -1.2, "b": -8.0})
    # family a: (-1.2 + 1) / 0.1 = -2; family b: (-8 + 10) / 2 = +1; mean -0.5
    assert standardization.standardized_value(score, "final_validation_log_ratio") == pytest.approx(-0.5)
    assert selection_value(score, "final_validation", standardization) == pytest.approx(-0.5)
    assert selection_value(score, "final_validation") == pytest.approx(-4.6)  # the plain mean over problems
    assert standardization.families == ["a", "b"]


def test_family_standardization_refuses_a_score_without_one_of_its_families_and_ranks_an_unscored_rule_last():
    standardization = _standardization_of_families_a_and_b()
    with pytest.raises(ValueError):
        standardization.standardized_value(_score_with_family_means({"a": -1.0}), "final_validation_log_ratio")
    # a rule whose graph could not be evaluated ranks behind every scored rule
    assert standardization.standardized_value(update_rule_evaluation.INVALID_SCORE, "final_validation_log_ratio") > 1e6


def test_selection_value_refuses_an_unknown_objective():
    with pytest.raises(ValueError):
        selection_value(_score_with_family_means({"a": -1.0}), "no_such_objective")


def test_standardized_value_of_a_real_score_reads_the_requested_field_in_every_family(seeds):
    families = ["least_squares", "noisy_regression_full_batch"]  # full batch: all four fields are defined
    problems = make_problem_suite(families, 2, random_seed=18)
    with RuleEvaluator(problems, steps=5) as evaluator:
        score = evaluator.score(seeds["adam"])
    center = {
        family: {
            field_name: -0.1 * (field_index + 1) - family_index for field_index, field_name in enumerate(SCORE_FIELDS)
        }
        for family_index, family in enumerate(families)
    }
    scale = {
        family: {
            field_name: 0.5 + 0.25 * field_index + family_index for field_index, field_name in enumerate(SCORE_FIELDS)
        }
        for family_index, family in enumerate(families)
    }
    standardization = FamilyStandardization(center=center, scale=scale)
    values = []
    for field_name in SCORE_FIELDS:
        expected = np.mean(
            [
                (score.family_means[family][field_name] - center[family][field_name]) / scale[family][field_name]
                for family in families
            ]
        )
        values.append(standardization.standardized_value(score, field_name))
        assert values[-1] == pytest.approx(expected), field_name
    assert len(set(np.round(values, 9))) == len(SCORE_FIELDS)
    for objective, field_name in SCORE_FIELD_BY_SELECTION_OBJECTIVE.items():
        assert selection_value(score, objective, standardization) == standardization.standardized_value(
            score, field_name
        )
        assert selection_value(score, objective) == getattr(score, field_name)


# --------------------------------------------------------------------------------------------------
# Tuning the seed rules
# --------------------------------------------------------------------------------------------------
def _factor_of(genome) -> float:
    return genome.hyperparameters["learning_rate"] / SEED_RULES[genome.seed_name][1]


# Added to the family means of each seed rule so that the seed rules do not tie (FamilyStandardization refuses a
# family in which they do); the offsets have mean zero, so they leave the centers unchanged.
SEED_OFFSET_BY_NAME = {name: 0.01 * (index - (len(SEED_RULES) - 1) / 2) for index, name in enumerate(SEED_RULES)}


def _evaluator_with_optimum_at(log10_of_best_factor_by_family, evaluator_class=None):
    """Family mean = (log10 factor - optimum of the family)^2 - 100, plus the offset of the seed rule."""
    problems = [types.SimpleNamespace(family=family) for family in log10_of_best_factor_by_family]

    def score_of_genome(genome):
        factor = _factor_of(genome)
        return _score_with_family_means(
            {
                family: (math.log10(factor) - log10_of_best_factor) ** 2 - 100.0 + SEED_OFFSET_BY_NAME[genome.seed_name]
                for family, log10_of_best_factor in log10_of_best_factor_by_family.items()
            }
        )

    return (evaluator_class or PreparedScoreEvaluator)(problems, score_of_genome)


@pytest.mark.parametrize("family_order", [("high", "low"), ("low", "high")])
def test_tune_seeds_extends_the_grid_while_a_family_optimum_is_at_its_end(neat_config, family_order):
    # family "high" is best near factor 3162 (beyond the first grid), family "low" near 1; the order of the
    # families must not matter
    optimum_by_family = {"high": 3.5, "low": 0.0}
    evaluator = _evaluator_with_optimum_at({family: optimum_by_family[family] for family in family_order})
    seed_tuning = tune_seeds(neat_config.genome_config, evaluator)
    for name in SEED_RULES:
        record = seed_tuning.tuning_record_by_seed_rule[name]
        factors = sorted(float(factor) for factor in record["selection_value_by_factor"])
        # 1000 and 3000 are added because 300 and then 1000 are best for "high"; 10000 shows 3000 is interior
        assert factors == pytest.approx(sorted(LEARNING_RATE_FACTORS + LARGER_LEARNING_RATE_FACTORS[:3]))
        high_values = record["family_mean_by_factor"]["high"]
        assert float(min(high_values, key=high_values.get)) == pytest.approx(3000.0)
        assert record["has_valid_factor"]
    assert seed_tuning.standardization.center["high"]["final_validation_log_ratio"] == pytest.approx(
        (math.log10(3000.0) - 3.5) ** 2 - 100.0
    )
    assert seed_tuning.standardization.center["low"]["final_validation_log_ratio"] == pytest.approx(-100.0)


def test_tune_seeds_extends_towards_smaller_factors_and_can_be_told_not_to(neat_config):
    evaluator = _evaluator_with_optimum_at({"only": -3.2})
    seed_tuning = tune_seeds(neat_config.genome_config, evaluator)
    record = seed_tuning.tuning_record_by_seed_rule["adam"]
    factors = sorted(float(factor) for factor in record["selection_value_by_factor"])
    assert factors == pytest.approx(sorted(LEARNING_RATE_FACTORS + SMALLER_LEARNING_RATE_FACTORS[:3]))
    assert record["best_factor"] == pytest.approx(0.001)
    assert not record["best_factor_is_at_grid_edge"]
    assert _factor_of(seed_tuning.tuned_seeds["adam"]) == pytest.approx(0.001)
    assert [_factor_of(candidate) for candidate in seed_tuning.candidates["adam"]] == pytest.approx(
        [0.001, 0.0003, 0.003]
    )
    without_extension = tune_seeds(
        neat_config.genome_config, _evaluator_with_optimum_at({"only": -3.2}), extend_grid=False
    )
    assert without_extension.tuning_record_by_seed_rule["adam"]["best_factor"] == pytest.approx(0.01)
    assert without_extension.tuning_record_by_seed_rule["adam"]["best_factor_is_at_grid_edge"]


def test_tune_seeds_hands_over_the_number_of_candidates_it_is_given_best_first(neat_config):
    seed_tuning = tune_seeds(
        neat_config.genome_config, _evaluator_with_optimum_at({"only": 0.0}), extend_grid=False, candidate_count=5
    )
    for name in SEED_RULES:
        factors = [_factor_of(candidate) for candidate in seed_tuning.candidates[name]]
        # (log10 factor)^2 is 0 at 1, 0.23 at 3, 0.27 at 0.3, 1 at 0.1 and at 10, 2.18 at 30 and 2.32 at 0.03;
        # 10 has the scores of 0.1, so it is not handed over a second time
        assert factors == pytest.approx([1.0, 3.0, 0.3, 0.1, 30.0])
        assert seed_tuning.tuning_record_by_seed_rule[name]["candidate_count_handed_to_selection"] == 5


def test_tune_seeds_prefers_a_valid_factor_to_a_better_invalid_one(neat_config):
    problems = [types.SimpleNamespace(family="only")]

    def score_of_genome(genome):
        factor = _factor_of(genome)
        # the larger the factor the lower the value, but factors above 3 are not valid
        return _score_with_family_means(
            {"only": -math.log10(factor) - 50.0 + SEED_OFFSET_BY_NAME[genome.seed_name]},
            valid=factor <= 3.0 * (1 + 1e-9),
        )

    seed_tuning = tune_seeds(
        neat_config.genome_config, PreparedScoreEvaluator(problems, score_of_genome), extend_grid=False
    )
    for name in SEED_RULES:
        assert seed_tuning.tuning_record_by_seed_rule[name]["best_factor"] == pytest.approx(3.0)
        assert all(_factor_of(candidate) <= 3.0 * (1 + 1e-9) for candidate in seed_tuning.candidates[name])


def test_the_fixed_weighting_is_the_mean_and_the_standard_deviation_with_one_degree_of_freedom(neat_config):
    problems = [types.SimpleNamespace(family="only")]
    offset_by_name = {name: 0.3 * index**1.5 for index, name in enumerate(SEED_RULES)}  # unequal gaps

    def score_of_genome(genome):
        return _score_with_family_means(
            {"only": math.log10(_factor_of(genome)) ** 2 - 2.0 + offset_by_name[genome.seed_name]}
        )

    seed_tuning = tune_seeds(neat_config.genome_config, PreparedScoreEvaluator(problems, score_of_genome))
    best_values = [-2.0 + offset_by_name[name] for name in SEED_RULES]  # every seed rule is best at factor 1
    for field_name in SCORE_FIELDS:
        assert seed_tuning.standardization.center["only"][field_name] == pytest.approx(np.mean(best_values))
        assert seed_tuning.standardization.scale["only"][field_name] == pytest.approx(np.std(best_values, ddof=1))
        assert seed_tuning.standardization.scale["only"][field_name] != pytest.approx(np.std(best_values, ddof=0))


def test_tuned_seeds_lower_validation_loss_on_the_training_families():
    problems = make_problem_suite(TRAINING_FAMILIES, 2, random_seed=31)
    genome_config = load_neat_config().genome_config
    with RuleEvaluator(problems, steps=10) as evaluator:
        seed_tuning = tune_seeds(genome_config, evaluator)
        tuned_scores = evaluator.score_many(list(seed_tuning.tuned_seeds.values()))
    assert set(seed_tuning.standardization.center) == set(TRAINING_FAMILIES)
    for name, score in zip(seed_tuning.tuned_seeds, tuned_scores):
        assert score.valid, name
        record = seed_tuning.tuning_record_by_seed_rule[name]
        assert selection_value(score, "final_validation", seed_tuning.standardization) == pytest.approx(
            record["selection_value_by_factor"][str(record["best_factor"])]
        )
    for family in TRAINING_FAMILIES:
        assert seed_tuning.standardization.scale[family]["final_validation_log_ratio"] > 0.0
    # a streaming family has no final training loss to standardize
    assert math.isnan(seed_tuning.standardization.scale["teacher_student_streaming"]["final_training_log_ratio"])
    assert seed_tuning.standardization.scale["least_squares"]["final_training_log_ratio"] > 0.0
    tuned_from_wrapper, records_from_wrapper = tune_seed_learning_rates(genome_config, problems, steps=10)
    assert {name: _factor_of(genome) for name, genome in tuned_from_wrapper.items()} == pytest.approx(
        {name: _factor_of(genome) for name, genome in seed_tuning.tuned_seeds.items()}
    )
    assert records_from_wrapper == seed_tuning.tuning_record_by_seed_rule


# --------------------------------------------------------------------------------------------------
# Budgets
# --------------------------------------------------------------------------------------------------
def test_search_budget_counts_the_distinct_rules_of_one_search_and_scores_no_rule_beyond_its_budget(seeds):
    evaluator = CachingScoreEvaluator(
        [types.SimpleNamespace(family="a")], lambda genome: _score_with_family_means({"a": -1.0})
    )
    sgd_under_another_key = copy.deepcopy(seeds["sgd"])
    sgd_under_another_key.key = 999
    budget = SearchBudget(evaluator, rule_budget=3)
    scores = budget.score_within_budget(
        [seeds["sgd"], sgd_under_another_key, seeds["adam"], seeds["lion"], seeds["momentum"]]
    )
    assert [score is not None for score in scores] == [True, True, True, True, False]
    assert budget.rules_run == 3 and budget.remaining_rules == 0 and budget.scoring_requests == 4
    # a rule this search has run costs nothing once the budget is used; a new rule is not scored
    later_scores = budget.score_within_budget([seeds["adam"], seeds["momentum"]])
    assert later_scores[0] is not None and later_scores[1] is None and budget.rules_run == 3


def test_search_budget_counts_a_rule_that_another_search_ran_as_its_own_evaluator_would(seeds):
    evaluator = CachingScoreEvaluator(
        [types.SimpleNamespace(family="a")], lambda genome: _score_with_family_means({"a": -1.0})
    )
    first_search = SearchBudget(evaluator, rule_budget=5)
    first_search.score_within_budget([seeds["sgd"], seeds["adam"]])
    second_search = SearchBudget(evaluator, rule_budget=5)
    second_search.score_within_budget([seeds["sgd"], seeds["nesterov"]])
    assert first_search.rules_run == 2 and first_search.rules_run_on_the_shared_evaluator == 2
    # the evaluator runs sgd once, but each search has run it
    assert second_search.rules_run == 2 and second_search.rules_run_on_the_shared_evaluator == 1
    assert evaluator.rules_run == 3
    with pytest.raises(ValueError):
        SearchBudget(evaluator, rule_budget=-1)


def test_rule_quota_gives_every_seed_rule_an_equal_share_and_the_remainder_to_the_first_ones():
    quota = rule_quota_by_seed_rule(24)
    assert list(quota) == list(SEED_RULES)
    assert list(quota.values()) == [3, 3, 3, 3, 2, 2, 2, 2, 2, 2]
    assert set(rule_quota_by_seed_rule(2400).values()) == {240}
    assert sum(rule_quota_by_seed_rule(7).values()) == 7


# --------------------------------------------------------------------------------------------------
# Random search
# --------------------------------------------------------------------------------------------------
@pytest.fixture()
def seed_tuning_with_best_factor_10(neat_config):
    """Seed-rule tuning on a stand-in evaluator on which every seed rule is best at learning-rate factor 10."""
    evaluator = _evaluator_with_optimum_at({"only": 1.0}, CachingScoreEvaluator)
    seed_tuning = tune_seeds(neat_config.genome_config, evaluator, extend_grid=False)
    assert all(record["best_factor"] == 10.0 for record in seed_tuning.tuning_record_by_seed_rule.values())
    return seed_tuning, evaluator


def test_random_search_divides_its_budget_over_the_seed_rules_and_starts_from_the_grid_tuned_rule(
    neat_config, seed_tuning_with_best_factor_10
):
    seed_tuning, evaluator = seed_tuning_with_best_factor_10
    first_scored = len(evaluator.scored_genomes)
    result = random_search_over_seed_hyperparameters(
        neat_config.genome_config, evaluator, seed_tuning, "final_validation", 43, random_seed=5, candidate_count=3
    )
    assert result.budget == 43 and result.rules_run == 43
    # the grid-tuned rules were run by the tuning on the same evaluator, so the evaluator runs 33 new rules
    assert result.rules_run_on_the_shared_evaluator == 43 - len(SEED_RULES)
    trials = evaluator.scored_genomes[first_scored:]
    quota = rule_quota_by_seed_rule(43)
    for name in SEED_RULES:
        record = result.record_by_seed_rule[name]
        assert record["rules_run"] == quota[name]
        trials_of_seed_rule = [trial for trial in trials if trial.seed_name == name]
        assert len(trials_of_seed_rule) == quota[name]
        assert rule_content_key(trials_of_seed_rule[0]) == rule_content_key(seed_tuning.tuned_seeds[name])
        assert len({rule_content_key(trial) for trial in trials_of_seed_rule}) == quota[name]
        assert record["best_selection_value_on_meta_training"] <= record["grid_tuned_selection_value"]
        assert record["draw_count"] >= quota[name] - 1


@pytest.mark.parametrize("log10_of_best_factor, grid_tuned_rule_is_best", [(1.0, True), (1.3, False)])
def test_random_search_records_whether_its_best_trial_is_the_grid_tuned_rule(
    neat_config, log10_of_best_factor, grid_tuned_rule_is_best
):
    # At an optimum of factor 10, a grid factor, no drawn learning rate can beat the grid-tuned rule. At
    # 10 ** 1.3 the grid-tuned factor is 30, and among 40 draws per seed rule some lie closer to the optimum.
    evaluator = _evaluator_with_optimum_at({"only": log10_of_best_factor}, CachingScoreEvaluator)
    seed_tuning = tune_seeds(neat_config.genome_config, evaluator, extend_grid=False)
    expected_grid_factor = 10.0 if grid_tuned_rule_is_best else 30.0
    assert {record["best_factor"] for record in seed_tuning.tuning_record_by_seed_rule.values()} == {
        expected_grid_factor
    }
    result = random_search_over_seed_hyperparameters(
        neat_config.genome_config, evaluator, seed_tuning, "final_validation", 400, random_seed=7
    )
    for name in SEED_RULES:
        record = result.record_by_seed_rule[name]
        assert record["best_trial_is_the_grid_tuned_seed_rule"] is grid_tuned_rule_is_best, name
        beats_the_grid_tuned_rule = (
            record["best_selection_value_on_meta_training"] < record["grid_tuned_selection_value"]
        )
        assert beats_the_grid_tuned_rule is not grid_tuned_rule_is_best, name


def test_random_search_draws_learning_rates_within_one_decade_of_the_grid_tuned_value(
    neat_config, seed_tuning_with_best_factor_10
):
    seed_tuning, evaluator = seed_tuning_with_best_factor_10
    first_scored = len(evaluator.scored_genomes)
    random_search_over_seed_hyperparameters(
        neat_config.genome_config, evaluator, seed_tuning, "final_validation", 200, random_seed=6
    )
    log10_offsets = [
        math.log10(trial.hyperparameters["learning_rate"] / (SEED_RULES[trial.seed_name][1] * 10.0))
        for trial in evaluator.scored_genomes[first_scored:]
    ]
    assert len(log10_offsets) == 200
    assert all(abs(offset) <= RANDOM_SEARCH_LEARNING_RATE_DECADES + 1e-12 for offset in log10_offsets)
    # the draws fill the decade on both sides, not only one side of the grid-tuned value
    assert min(log10_offsets) < -0.5 and max(log10_offsets) > 0.5


def test_random_search_hands_over_valid_candidates_best_first_and_is_reproducible_from_its_seed():
    problems = make_problem_suite(TRAINING_FAMILIES, 1, random_seed=32)
    genome_config = load_neat_config().genome_config
    with RuleEvaluator(problems, steps=8) as evaluator:
        seed_tuning = tune_seeds(genome_config, evaluator)
        search_arguments = dict(rules_per_search=40, random_seed=0, candidate_count=3)
        result = random_search_over_seed_hyperparameters(
            genome_config, evaluator, seed_tuning, "final_validation", **search_arguments
        )
        repeated = random_search_over_seed_hyperparameters(
            genome_config, evaluator, seed_tuning, "final_validation", **search_arguments
        )
        other_seed = random_search_over_seed_hyperparameters(
            genome_config, evaluator, seed_tuning, "final_validation", 40, random_seed=1, candidate_count=3
        )
        for name in SEED_RULES:
            record = result.record_by_seed_rule[name]
            assert record["rules_run"] == 4
            assert 1 <= len(result.candidates[name]) <= 3
            scores = evaluator.score_many(result.candidates[name])
            values = [selection_value(score, "final_validation", seed_tuning.standardization) for score in scores]
            assert values == sorted(values)
            assert values[0] == pytest.approx(record["best_selection_value_on_meta_training"])
            assert all(score.valid for score in scores) or record["valid_trial_count"] == 0
            assert [rule_content_key(genome) for genome in result.candidates[name]] == [
                rule_content_key(genome) for genome in repeated.candidates[name]
            ]
            assert structure_signature(result.candidates[name][0]) == structure_signature(seed_tuning.tuned_seeds[name])
    # another random seed draws other trials
    assert any(
        [rule_content_key(genome) for genome in result.candidates[name]]
        != [rule_content_key(genome) for genome in other_seed.candidates[name]]
        for name in SEED_RULES
    )


# --------------------------------------------------------------------------------------------------
# Candidates for selection
# --------------------------------------------------------------------------------------------------
def _gradient_rule(learning_rate, through_identity_node=False):
    """parameter_update = -learning_rate * gradient, directly or through a hidden identity node."""
    rule = empty_rule()
    if through_identity_node:
        set_node(rule, 900)
        connect(rule, "gradient", 900, 1.0)
        connect(rule, 900, "parameter_update", -learning_rate)
    else:
        connect(rule, "gradient", "parameter_update", -learning_rate)
    return rule


def _rule_of_one_activation(activation, learning_rate):
    """parameter_update = -learning_rate * activation(gradient)."""
    rule = empty_rule()
    set_node(rule, 901, activation=activation)
    connect(rule, "gradient", 901, 1.0)
    connect(rule, 901, "parameter_update", -learning_rate)
    return rule


def _scored_by_value(value, valid=True):
    return _score_with_family_means({"a": value}, valid=valid)


def test_two_rules_of_one_structure_can_differ_in_complexity():
    plain, through_identity_node = _gradient_rule(0.1), _gradient_rule(0.1, through_identity_node=True)
    assert structure_signature(plain) == structure_signature(through_identity_node)
    assert (rule_complexity(plain), rule_complexity(through_identity_node)) == (1, 3)


def test_candidate_pool_takes_rules_in_rounds_over_structures():
    pool = CandidatePool(candidate_count=4)
    for learning_rate, value in ((0.1, -5.0), (0.2, -4.0), (0.3, -3.0), (0.4, -2.0)):
        pool.add(_gradient_rule(learning_rate), _scored_by_value(value), value)
    for learning_rate, value in ((0.1, -4.5), (0.2, -1.0)):
        pool.add(_rule_of_one_activation("sign", learning_rate), _scored_by_value(value), value)
    pool.add(_rule_of_one_activation("tanh", 0.1), _scored_by_value(-0.5), -0.5)
    # round 1: the best rule of each structure in the order of their best values; round 2: the second best
    assert [scored_rule.selection_value for scored_rule in pool.best()] == [-5.0, -4.5, -0.5, -4.0]
    assert pool.structure_count == 3


def test_candidate_pool_keeps_rules_with_equal_scores_once_and_keeps_the_simpler_one():
    pool = CandidatePool(candidate_count=3)
    pool.add(_gradient_rule(0.1, through_identity_node=True), _scored_by_value(-5.0), -5.0)
    pool.add(_gradient_rule(0.1), _scored_by_value(-5.0), -5.0)  # same scores, lower complexity
    pool.add(_gradient_rule(0.2), _scored_by_value(-4.0), -4.0)
    # another structure with the scores of a rule taken before is not taken again
    pool.add(_rule_of_one_activation("sign", 0.1), _scored_by_value(-5.0), -5.0)
    best = pool.best()
    assert [scored_rule.selection_value for scored_rule in best] == [-5.0, -4.0]
    assert rule_complexity(best[0].genome) == 1 and best[0].order_of_appearance == 0


def test_candidate_pool_keeps_the_rule_taken_first_of_two_structures_with_equal_scores_not_the_simpler_one():
    """Rules with equal per-problem scores count once across structures too, but there the rule taken first in
    the rounds is kept, not the one of lowest complexity."""
    more_complex_rule, simpler_rule = _rule_of_one_activation("sign", 0.1), _gradient_rule(0.1)
    assert structure_signature(more_complex_rule) != structure_signature(simpler_rule)
    assert rule_complexity(more_complex_rule) > rule_complexity(simpler_rule)
    pool = CandidatePool(candidate_count=3)
    pool.add(more_complex_rule, _scored_by_value(-5.0), -5.0)
    pool.add(simpler_rule, _scored_by_value(-5.0), -5.0)
    assert pool.structure_count == 2
    best = pool.best()
    assert len(best) == 1 and best[0].order_of_appearance == 0
    assert structure_signature(best[0].genome) == structure_signature(more_complex_rule)


def test_candidate_pool_keeps_the_best_rules_of_each_structure_and_prunes_to_twice_the_candidate_count():
    pool = CandidatePool(candidate_count=2)
    for index, value in enumerate((-1.0, -3.0, -2.0, -4.0)):
        pool.add(_gradient_rule(0.1 * (index + 1)), _scored_by_value(value), value)
    assert [scored_rule.selection_value for scored_rule in pool.best()] == [-4.0, -3.0]
    for activation, value in (("sign", -0.5), ("tanh", -0.4), ("abs", -0.3), ("clamp", -0.2), ("exp", -0.1)):
        pool.add(_rule_of_one_activation(activation, 0.1), _scored_by_value(value), value)
    assert pool.structure_count == 6
    best_before = [scored_rule.selection_value for scored_rule in pool.best()]
    pool.prune()
    assert pool.structure_count == 4
    assert [scored_rule.selection_value for scored_rule in pool.best()] == best_before
    with pytest.raises(ValueError):
        CandidatePool(candidate_count=0)


def test_hand_over_candidates_takes_only_valid_rules_unless_none_is_valid():
    scored_rules = [
        ScoredRule(-3.0, 0, _gradient_rule(0.1), _scored_by_value(-3.0, valid=False)),
        ScoredRule(-2.0, 1, _gradient_rule(0.2), _scored_by_value(-2.0)),
        ScoredRule(-2.0, 2, _gradient_rule(0.3), _scored_by_value(-2.0)),  # the scores of the rule before
        ScoredRule(-1.0, 3, _gradient_rule(0.4), _scored_by_value(-1.0)),
    ]
    assert [scored_rule.order_of_appearance for scored_rule in hand_over_candidates(scored_rules, 3)] == [1, 3]
    none_valid = [
        scored_rule._replace(score=_scored_by_value(scored_rule.selection_value, valid=False))
        for scored_rule in scored_rules
    ]
    assert [scored_rule.order_of_appearance for scored_rule in hand_over_candidates(none_valid, 2)] == [0, 1]


def test_best_valid_or_best_prefers_a_valid_rule_and_breaks_ties_by_order_of_appearance():
    scored_rules = [
        ScoredRule(-3.0, 0, "invalid but lowest", _scored_by_value(-3.0, valid=False)),
        ScoredRule(-2.0, 1, "first of two valid at -2", _scored_by_value(-2.0)),
        ScoredRule(-2.0, 2, "second of two valid at -2", _scored_by_value(-2.0)),
    ]
    assert best_valid_or_best(scored_rules).genome == "first of two valid at -2"
    none_valid = [scored_rule._replace(score=_scored_by_value(-1.0, valid=False)) for scored_rule in scored_rules]
    assert best_valid_or_best(none_valid).genome == "invalid but lowest"
    with pytest.raises(ValueError):
        best_valid_or_best([])


# --------------------------------------------------------------------------------------------------
# Search modes and fitness
# --------------------------------------------------------------------------------------------------
def test_constants_only_mutation_keeps_the_graph_of_the_seed():
    config = load_neat_config()
    seed_genomes = build_seed_genomes(config.genome_config)
    apply_search_mode(config.genome_config, "constants_only")
    random.seed(0)
    constants_changed = 0
    for seed_genome in seed_genomes.values():
        child = copy.deepcopy(seed_genome)
        for _ in range(60):
            child.mutate(config.genome_config)
        assert structure_signature(child) == structure_signature(seed_genome)
        constants_changed += rule_content_key(child) != rule_content_key(seed_genome)
    assert constants_changed == len(seed_genomes)


def test_structure_mode_leaves_the_configured_mutation_rates():
    config = load_neat_config()
    apply_search_mode(config.genome_config, "structure_and_constants")
    assert config.genome_config.conn_add_prob > 0.0 and config.genome_config.node_add_prob > 0.0


def test_an_unknown_search_mode_is_refused():
    with pytest.raises(ValueError):
        apply_search_mode(load_neat_config().genome_config, "no_such_mode")
    assert set(SEARCH_MODES) == {"structure_and_constants", "constants_only"}


def _two_copies_of(genome):
    first, second = copy.deepcopy(genome), copy.deepcopy(genome)
    first.key, second.key = 1, 2
    return first, second


def _fronts_of(genomes):
    """0 for a genome in the first Pareto front, 1 for the second (fitness is minus the front index plus a
    tie-break in (0, 0.99])."""
    return [0 if genome.fitness > 0.0 else 1 for genome in genomes]


def test_pareto_fitness_orders_two_rules_of_one_front_by_the_selection_objective(seeds):
    better_final_validation, better_training_area = _two_copies_of(seeds["sgd"])
    scores = {
        1: RuleScore(True, -2.0, -1.0, [], [], validation_area_log_ratio=-1.0),
        2: RuleScore(True, -1.0, -2.0, [], [], validation_area_log_ratio=-1.0),
    }
    genomes = [better_final_validation, better_training_area]
    assign_pareto_fitness(genomes, scores, "final_validation")
    assert _fronts_of(genomes) == [0, 0]  # neither dominates the other
    assert better_final_validation.fitness > better_training_area.fitness
    assign_pareto_fitness(genomes, scores, "training_area")
    assert _fronts_of(genomes) == [0, 0]
    assert better_training_area.fitness > better_final_validation.fitness
    assert selection_value(scores[1], "validation_area") == -1.0
    assert ValidationLossArea.objective == "min"


def test_pareto_fitness_puts_a_rule_with_a_worse_final_validation_loss_into_the_second_front(seeds):
    better, worse = _two_copies_of(seeds["sgd"])
    scores = {1: RuleScore(True, -2.0, -1.0, [], []), 2: RuleScore(True, -1.0, -1.0, [], [])}
    assign_pareto_fitness([better, worse], scores, "training_area")
    assert _fronts_of([better, worse]) == [0, 1]


def test_pareto_fitness_puts_the_more_complex_of_two_equally_scored_rules_into_the_second_front(seeds):
    simple, complex_rule = copy.deepcopy(seeds["sgd"]), copy.deepcopy(seeds["adam"])
    simple.key, complex_rule.key = 1, 2
    assert rule_complexity(simple) < rule_complexity(complex_rule)
    scores = {1: RuleScore(True, -1.0, -1.0, [], []), 2: RuleScore(True, -1.0, -1.0, [], [])}
    assign_pareto_fitness([simple, complex_rule], scores, "final_validation")
    assert _fronts_of([simple, complex_rule]) == [0, 1]


def test_pareto_fitness_of_an_invalid_rule_is_the_invalid_fitness(seeds):
    valid_rule, invalid_rule = _two_copies_of(seeds["sgd"])
    scores = {1: RuleScore(True, -1.0, -1.0, [], []), 2: RuleScore(False, -5.0, -5.0, [], [])}
    assign_pareto_fitness([valid_rule, invalid_rule], scores)
    assert invalid_rule.fitness == INVALID_FITNESS and valid_rule.fitness > 0.0


def test_pareto_fitness_can_rank_on_standardized_values(seeds):
    standardization = FamilyStandardization(
        center={family: {field_name: 0.0 for field_name in SCORE_FIELDS} for family in ("a", "b")},
        scale={
            "a": {field_name: 0.01 for field_name in SCORE_FIELDS},
            "b": {field_name: 10.0 for field_name in SCORE_FIELDS},
        },
    )
    better_in_small_spread_family, better_in_large_spread_family = _two_copies_of(seeds["sgd"])
    scores = {
        1: _score_with_family_means({"a": -0.10, "b": -1.0}),  # standardized: (-10 - 0.1) / 2
        2: _score_with_family_means({"a": -0.05, "b": -3.0}),  # standardized: (-5 - 0.3) / 2
    }
    genomes = [better_in_small_spread_family, better_in_large_spread_family]
    assign_pareto_fitness(genomes, scores, "final_validation")
    assert better_in_large_spread_family.fitness > better_in_small_spread_family.fitness  # the plain mean
    assign_pareto_fitness(genomes, scores, "final_validation", standardization)
    assert better_in_small_spread_family.fitness > better_in_large_spread_family.fitness


# --------------------------------------------------------------------------------------------------
# Evolution
# --------------------------------------------------------------------------------------------------
def _score_from_content(genome):
    """A valid stand-in score that depends only on the rule's content, the same in every process."""
    digest = hashlib.sha256(repr(rule_content_key(genome)).encode()).digest()
    return _score_with_family_means({"a": -1.0 - digest[0] / 255.0})


def _small_config(search_mode, population_size=12):
    config = load_neat_config()
    config.pop_size = population_size
    apply_search_mode(config.genome_config, search_mode)
    return config


@pytest.mark.parametrize("search_mode", SEARCH_MODES)
def test_evolve_runs_its_budget_in_new_rules_and_records_every_generation(search_mode):
    config = _small_config(search_mode)
    problems = make_problem_suite(TRAINING_FAMILIES, 1, random_seed=41)
    random.seed(0)
    with RuleEvaluator(problems, steps=6) as evaluator:
        seed_tuning = tune_seeds(config.genome_config, evaluator, extend_grid=False)
        result = evolve(
            config,
            seed_tuning.tuned_seeds,
            evaluator,
            rules_per_search=24,
            standardization=seed_tuning.standardization,
            candidate_count=5,
        )
        assert isinstance(result, EvolutionResult)
        assert result.budget == 24 and result.rules_run == 24 and result.budget_reached
        assert result.generations == len(result.history) >= 2
        assert [generation["generation"] for generation in result.history] == list(range(result.generations))
        assert sum(generation["new_rule_count"] for generation in result.history) == 24
        assert all(generation["species_sizes"] == [12] for generation in result.history)
        assert all(generation["population_size"] == 12 for generation in result.history)
        assert 1 <= len(result.candidates) <= 5
        assert result.best_genome is result.candidates[0][0] and result.best_score is result.candidates[0][1]
        assert len({per_problem_score_vector(score) for _, score in result.candidates}) == len(result.candidates)
        values = [
            selection_value(score, "final_validation", seed_tuning.standardization) for _, score in result.candidates
        ]
        assert values[0] == min(values)
        assert values[0] == pytest.approx(
            min(
                generation["best_selection_value"]
                for generation in result.history
                if generation["best_selection_value"] is not None
            )
        )
        for genome, score in result.candidates:
            assert score.valid
            assert _scores_are_equal(score, evaluator.score(genome))
    seed_signatures = {structure_signature(seed) for seed in seed_tuning.tuned_seeds.values()}
    if search_mode == "constants_only":
        assert all(structure_signature(genome) in seed_signatures for genome, _ in result.candidates)
        assert all(generation["structurally_new_valid_genome_count"] == 0 for generation in result.history)


def test_evolve_puts_every_tuned_seed_rule_unchanged_into_the_first_generation(seeds):
    config = _small_config("structure_and_constants")
    tuned_seeds = {name: scale_learning_rate(seed, 3.0) for name, seed in seeds.items()}
    evaluator = CachingScoreEvaluator([types.SimpleNamespace(family="a")], _score_from_content)
    random.seed(1)
    evolve(config, tuned_seeds, evaluator, rules_per_search=12)
    first_generation_keys = [rule_content_key(genome) for genome in evaluator.scored_genomes[:12]]
    assert first_generation_keys[: len(tuned_seeds)] == [rule_content_key(seed) for seed in tuned_seeds.values()]


@pytest.mark.parametrize("search_mode", SEARCH_MODES)
def test_the_children_of_the_first_generation_differ_from_their_seed_rule(seeds, search_mode):
    config = _small_config(search_mode, population_size=30)
    evaluator = CachingScoreEvaluator([types.SimpleNamespace(family="a")], _score_from_content)
    random.seed(5)
    evolve(config, dict(seeds), evaluator, rules_per_search=30)
    first_generation = evaluator.scored_genomes[:30]
    # one call of mutate leaves the one connection of sgd unchanged with probability 0.85 x 0.97 in a search
    # over constants, so without a second draw this would fail
    assert len({rule_content_key(genome) for genome in first_generation}) == 30
    assert evaluator.rules_run == 30


def test_evolve_stops_at_its_generation_limit_when_no_new_rules_appear(seeds):
    config = _small_config("constants_only")
    config.genome_config.weight_mutate_rate = 0.0
    config.genome_config.bias_mutate_rate = 0.0  # every child is a copy of a seed rule
    evaluator = CachingScoreEvaluator([types.SimpleNamespace(family="a")], _score_from_content)
    random.seed(2)
    result = evolve(config, dict(seeds), evaluator, rules_per_search=24, largest_generation_count=3)
    assert result.generations == 3 and not result.budget_reached
    assert result.rules_run == len(seeds) and result.scoring_requests == 3 * 12
    assert [generation["new_rule_count"] for generation in result.history] == [len(seeds), 0, 0]
    assert largest_generation_count_for(24, 12) == 20 and largest_generation_count_for(2400, 60) == 400


def test_evolve_scores_the_last_generation_in_order_while_the_budget_lasts(seeds):
    config = _small_config("structure_and_constants")
    evaluator = CachingScoreEvaluator([types.SimpleNamespace(family="a")], _score_from_content)
    random.seed(3)
    result = evolve(config, dict(seeds), evaluator, rules_per_search=17)
    assert result.rules_run == 17 and result.budget_reached
    last_generation = result.history[-1]
    assert last_generation["scored_genome_count"] + last_generation["unscored_genome_count"] == 12
    assert all(generation["unscored_genome_count"] == 0 for generation in result.history[:-1])


def test_evolve_gives_the_same_rules_for_the_same_random_seed(seeds):
    results = []
    for _ in range(2):
        config = _small_config("structure_and_constants")
        evaluator = CachingScoreEvaluator([types.SimpleNamespace(family="a")], _score_from_content)
        random.seed(4)
        result = evolve(config, dict(seeds), evaluator, rules_per_search=36, candidate_count=4)
        results.append(([rule_content_key(genome) for genome, _ in result.candidates], result.history))
    assert results[0] == results[1]


def test_evolve_refuses_a_population_that_cannot_hold_every_seed_rule_once(seeds):
    config = _small_config("structure_and_constants", population_size=len(seeds) - 1)
    evaluator = CachingScoreEvaluator([types.SimpleNamespace(family="a")], _score_from_content)
    with pytest.raises(ValueError):
        evolve(config, dict(seeds), evaluator, rules_per_search=24)


# --------------------------------------------------------------------------------------------------
# New structure
# --------------------------------------------------------------------------------------------------
def _with_hidden_keys_shifted(genome, offset):
    """A copy of ``genome`` whose hidden nodes have other keys."""
    shifted = copy.deepcopy(genome)

    def new_key(node_key):
        return node_key + offset if node_key >= len(OUTPUT_KEY_BY_NAME) else node_key

    shifted.nodes = {}
    for node_key, node in genome.nodes.items():
        node_copy = copy.deepcopy(node)
        node_copy.key = new_key(node_key)
        shifted.nodes[new_key(node_key)] = node_copy
    shifted.connections = {}
    for (source_key, target_key), connection in genome.connections.items():
        connection_copy = copy.deepcopy(connection)
        connection_copy.key = (new_key(source_key), new_key(target_key))
        shifted.connections[connection_copy.key] = connection_copy
    return shifted


def test_a_tuned_seed_rule_is_not_structurally_new_whatever_its_constants_and_node_keys(seeds):
    seed_signatures = {structure_signature(seed) for seed in seeds.values()}
    for seed in seeds.values():
        assert not is_structurally_new(scale_learning_rate(seed, 30.0), seed_signatures)
        assert not is_structurally_new(_with_hidden_keys_shifted(seed, 5000), seed_signatures)


def test_one_more_live_node_makes_a_rule_structurally_new_and_a_node_that_cannot_reach_the_update_does_not(seeds):
    seed_signatures = {structure_signature(seed) for seed in seeds.values()}
    extended = copy.deepcopy(seeds["sgd"])
    set_node(extended, 950, activation="tanh")
    connect(extended, "gradient", 950, 1.0)
    connect(extended, 950, "parameter_update", -0.001)
    assert is_structurally_new(extended, seed_signatures)
    dead_end = copy.deepcopy(seeds["sgd"])
    set_node(dead_end, 951, activation="tanh")
    connect(dead_end, "gradient", 951, 1.0)
    assert not is_structurally_new(dead_end, seed_signatures)


def test_structural_novelty_compares_graphs_so_a_clamp_of_a_sign_counts_as_new():
    # clamp(sign(g)) equals sign(g), but the graphs differ (the caveat in the docstring of is_structurally_new)
    sign_rule = _rule_of_one_activation("sign", 0.01)
    clamped_sign_rule = _rule_of_one_activation("sign", 1.0)
    set_node(clamped_sign_rule, 902, activation="clamp")
    del clamped_sign_rule.connections[(901, 0)]
    connect(clamped_sign_rule, 901, 902, 1.0)
    connect(clamped_sign_rule, 902, "parameter_update", -0.01)
    assert is_structurally_new(clamped_sign_rule, {structure_signature(sign_rule)})


# --------------------------------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------------------------------
def _evaluator_of_fixed_scores(score_by_genome_id):
    return PreparedScoreEvaluator([types.SimpleNamespace(family="a")], lambda genome: score_by_genome_id[id(genome)])


def _score_of_two_fields(final_validation, training_area, valid=True):
    return _score_with_fields(
        {"a": {"final_validation_log_ratio": final_validation, "training_area_log_ratio": training_area}}, valid=valid
    )


def test_select_on_problems_takes_the_best_valid_candidate_in_the_field_of_the_objective():
    candidates = [_gradient_rule(0.1 * (index + 1)) for index in range(4)]
    scores = [
        _score_of_two_fields(-1.0, -3.0),
        _score_of_two_fields(-3.0, -4.0, valid=False),  # best in both fields, but not valid
        _score_of_two_fields(-2.0, -1.0),
        _score_of_two_fields(-1.5, -2.5),
    ]
    evaluator = _evaluator_of_fixed_scores({id(genome): score for genome, score in zip(candidates, scores)})
    selected, record = select_on_problems(candidates, evaluator, "final_validation")
    assert selected is candidates[2] and record["selected_candidate_index"] == 2
    assert record["selection_values"] == [-1.0, -3.0, -2.0, -1.5]
    assert record["valid_on_selection_problems"] == [True, False, True, True]
    assert record["candidate_count"] == 4 and record["valid_candidate_count"] == 3
    assert record["distinct_structure_count"] == 1 and record["distinct_score_count_on_selection_problems"] == 4
    assert record["no_candidate_valid"] is False and record["selected_selection_value"] == -2.0
    selected, record = select_on_problems(candidates, evaluator, "training_area")
    assert selected is candidates[0] and record["selection_values"] == [-3.0, -4.0, -1.0, -2.5]
    with pytest.raises(ValueError):
        select_on_problems([], evaluator)


def test_select_on_problems_flags_and_logs_a_selection_without_a_valid_candidate(caplog):
    candidates = [_gradient_rule(0.1), _gradient_rule(0.2)]
    scores = [_score_of_two_fields(-1.0, -1.0, valid=False), _score_of_two_fields(-2.0, -2.0, valid=False)]
    evaluator = _evaluator_of_fixed_scores({id(genome): score for genome, score in zip(candidates, scores)})
    with caplog.at_level(logging.WARNING, logger=evolve_update_rules.logger.name):
        selected, record = select_on_problems(candidates, evaluator, "final_validation")
    assert selected is candidates[0]  # the method's own best
    assert record["no_candidate_valid"] is True and record["valid_candidate_count"] == 0
    assert "no candidate" in caplog.text


# --------------------------------------------------------------------------------------------------
# The scored rules that the searches hand over to selection (candidates.json.gz)
# --------------------------------------------------------------------------------------------------
def _are_the_candidates(scored_rules, candidates):
    return len(scored_rules) == len(candidates) and all(
        scored_rule.genome is candidate for scored_rule, candidate in zip(scored_rules, candidates)
    )


def test_tune_seeds_keeps_the_scored_rules_it_hands_over(neat_config):
    seed_tuning = tune_seeds(
        neat_config.genome_config, _evaluator_with_optimum_at({"only": 0.0}), extend_grid=False, candidate_count=5
    )
    assert list(seed_tuning.handed_over) == list(seed_tuning.candidates) == list(SEED_RULES)
    for name in SEED_RULES:
        handed_over = seed_tuning.handed_over[name]
        assert len(handed_over) == 5 and _are_the_candidates(handed_over, seed_tuning.candidates[name])
        record = seed_tuning.tuning_record_by_seed_rule[name]
        factors = sorted(float(factor) for factor in record["selection_value_by_factor"])
        for scored_rule in handed_over:
            factor = scored_rule.genome.learning_rate_factor
            assert scored_rule.selection_value == record["selection_value_by_factor"][str(factor)]
            assert scored_rule.order_of_appearance == factors.index(factor)
            assert scored_rule.selection_value == selection_value(
                scored_rule.score, "final_validation", seed_tuning.standardization
            )


def test_tune_seeds_without_a_valid_factor_keeps_the_scored_rules_of_the_factors_it_hands_over(neat_config):
    problems = [types.SimpleNamespace(family="only")]

    def score_of_genome(genome):
        return _score_with_family_means(
            {"only": math.log10(_factor_of(genome)) ** 2 - 100.0 + SEED_OFFSET_BY_NAME[genome.seed_name]}, valid=False
        )

    seed_tuning = tune_seeds(
        neat_config.genome_config, PreparedScoreEvaluator(problems, score_of_genome), extend_grid=False
    )
    for name in SEED_RULES:
        assert not seed_tuning.tuning_record_by_seed_rule[name]["has_valid_factor"]
        handed_over = seed_tuning.handed_over[name]
        assert _are_the_candidates(handed_over, seed_tuning.candidates[name])
        assert [_factor_of(scored_rule.genome) for scored_rule in handed_over] == pytest.approx([1.0, 3.0, 0.3])
        assert not any(scored_rule.score.valid for scored_rule in handed_over)


def test_random_search_keeps_the_scored_rules_it_hands_over(neat_config, seed_tuning_with_best_factor_10):
    seed_tuning, evaluator = seed_tuning_with_best_factor_10
    result = random_search_over_seed_hyperparameters(
        neat_config.genome_config, evaluator, seed_tuning, "final_validation", 43, random_seed=5, candidate_count=3
    )
    for name in SEED_RULES:
        handed_over = result.handed_over[name]
        assert handed_over and _are_the_candidates(handed_over, result.candidates[name])
        for scored_rule in handed_over:
            assert scored_rule.score is evaluator.score_by_content_key[rule_content_key(scored_rule.genome)]
            assert scored_rule.selection_value == selection_value(
                scored_rule.score, "final_validation", seed_tuning.standardization
            )
        assert (
            handed_over[0].selection_value == result.record_by_seed_rule[name]["best_selection_value_on_meta_training"]
        )
    # with fewer rules than seed rules some seed rules get no trial: they hand over nothing and keep nothing
    few_trials = random_search_over_seed_hyperparameters(
        neat_config.genome_config, evaluator, seed_tuning, "final_validation", 3, random_seed=5, candidate_count=3
    )
    without_trials = [name for name in SEED_RULES if few_trials.record_by_seed_rule[name]["rules_run"] == 0]
    assert len(without_trials) == len(SEED_RULES) - 3
    for name in without_trials:
        assert few_trials.candidates[name] == [] and few_trials.handed_over[name] == []


def test_evolve_keeps_the_scored_rules_it_hands_over(seeds):
    config = _small_config("structure_and_constants")
    evaluator = CachingScoreEvaluator([types.SimpleNamespace(family="a")], _score_from_content)
    random.seed(4)
    result = evolve(config, dict(seeds), evaluator, rules_per_search=36, candidate_count=4)
    assert len(result.handed_over) == len(result.candidates) >= 2
    for scored_rule, (genome, score) in zip(result.handed_over, result.candidates):
        assert scored_rule.genome is genome and scored_rule.score is score
        assert scored_rule.selection_value == selection_value(score, "final_validation")
    assert result.handed_over[0].selection_value == min(
        generation["best_selection_value"]
        for generation in result.history
        if generation["best_selection_value"] is not None
    )
    orders = [scored_rule.order_of_appearance for scored_rule in result.handed_over]
    assert len(set(orders)) == len(orders)


def test_evolve_without_a_valid_rule_hands_over_no_candidate_and_keeps_no_scored_rule(seeds):
    config = _small_config("structure_and_constants")
    evaluator = CachingScoreEvaluator(
        [types.SimpleNamespace(family="a")], lambda genome: _score_with_family_means({"a": -1.0}, valid=False)
    )
    random.seed(4)
    result = evolve(config, dict(seeds), evaluator, rules_per_search=12)
    assert result.rules_run > 0
    assert result.candidates == [] and result.handed_over == [] and result.best_genome is None


def test_select_on_problems_is_select_on_problems_with_scores_without_the_scores():
    candidates = [_gradient_rule(0.1 * (index + 1)) for index in range(3)]
    scores = [
        _score_of_two_fields(-1.0, -3.0),
        _score_of_two_fields(-3.0, -4.0, valid=False),
        _score_of_two_fields(-2.0, -1.0),
    ]
    evaluator = _evaluator_of_fixed_scores({id(genome): score for genome, score in zip(candidates, scores)})
    calls = []
    score_many_of_the_evaluator = evaluator.score_many

    def counting_score_many(genomes):
        calls.append(list(genomes))
        return score_many_of_the_evaluator(genomes)

    evaluator.score_many = counting_score_many
    selected, record, returned_scores = select_on_problems_with_scores(candidates, evaluator, "final_validation")
    assert len(calls) == 1 and all(genome is candidate for genome, candidate in zip(calls[0], candidates))
    assert len(returned_scores) == 3 and all(returned is score for returned, score in zip(returned_scores, scores))
    assert selected is candidates[2] and record["selected_candidate_index"] == 2
    assert select_on_problems(candidates, evaluator, "final_validation") == (selected, record)
    assert len(calls) == 2


def _selection_record(selected_value, selected_valid=True):
    return {
        "selection_values": [selected_value],
        "valid_on_selection_problems": [selected_valid],
        "selected_candidate_index": 0,
        "selected_selection_value": selected_value,
        "no_candidate_valid": not selected_valid,
    }


def test_the_best_tuned_seed_rule_is_resolved_among_grid_and_random_search_on_the_selection_problems():
    records = {name: _selection_record(-1.0) for name in tuned_seed_rule_names()}
    records["adam_random_search"] = _selection_record(-3.0)
    records["lion"] = _selection_record(-4.0, selected_valid=False)  # lower, but not valid
    records["evolved"] = _selection_record(-9.0)  # not a tuned seed rule
    resolved = resolve_best_tuned_seed(records)
    assert resolved["rule"] == "adam_random_search" and resolved["selection_value"] == -3.0
    assert resolved["valid_on_selection_problems"] is True
    assert resolved["rules_considered"] == tuned_seed_rule_names() and "lion" not in resolved["valid_rules"]
    # ties go to the rule named first
    tied = {name: _selection_record(-1.0) for name in tuned_seed_rule_names()}
    assert resolve_best_tuned_seed(tied)["rule"] == "sgd"
    # when no selected rule is valid, the lowest of all
    none_valid = {name: _selection_record(-1.0, selected_valid=False) for name in tuned_seed_rule_names()}
    none_valid["momentum"] = _selection_record(-2.0, selected_valid=False)
    assert resolve_best_tuned_seed(none_valid)["rule"] == "momentum"
    assert resolve_best_tuned_seed(none_valid)["valid_on_selection_problems"] is False
    with pytest.raises(ValueError):
        resolve_best_tuned_seed({"evolved": _selection_record(-1.0)})


def test_check_rules_at_horizon_reports_the_rules_that_fail_there_with_their_failures_per_family(seeds):
    problems = make_problems(2, random_seed=17, family="least_squares")
    rules = {"sgd": seeds["sgd"], "diverging": scale_learning_rate(seeds["sgd"], 1.0e12)}
    check = check_rules_at_horizon(rules, problems, steps=5)
    assert check["steps"] == 5 and check["rules_not_valid"] == ["diverging"]
    assert check["families"] == ["least_squares"]
    assert check["rules_not_valid_by_family"] == {"least_squares": ["diverging"]}
    assert check["rules"]["sgd"]["valid"] is True
    assert check["rules"]["diverging"]["by_family"]["least_squares"] == {
        "problem_count": 2,
        "diverged_problem_count": 2,
        "problem_count_ending_above_initial_validation_loss": 2,
    }


def test_a_problem_that_ends_exactly_at_its_initial_loss_is_not_counted_as_ending_above_it(seeds):
    assert evolve_update_rules._ends_above_initial([0.0, -0.1, 0.2, 1e-12]) == [False, False, True, True]
    problems = make_problems(3, random_seed=17, family="least_squares")
    # an update scale of 0 leaves every parameter where it started
    score = score_rule(scale_update(seeds["sgd"], 0.0), load_neat_config().genome_config, problems, 5)
    assert score.per_problem_final_validation_log_ratio == [0.0, 0.0, 0.0]
    assert evolve_update_rules._failure_counts(score, range(3)) == {
        "problem_count": 3,
        "diverged_problem_count": 0,
        "problem_count_ending_above_initial_validation_loss": 0,
    }


def test_check_rules_at_horizon_decides_validity_family_by_family_as_score_rule_does_on_each_family(seeds):
    problems = make_problem_suite(HELD_OUT_TEST_FAMILIES, problems_per_family=3, random_seed=13)
    # sgd at 10 times its learning rate diverges in teacher_student_streaming and nowhere else
    rules = {"sgd": seeds["sgd"], "fast_sgd": scale_learning_rate(seeds["sgd"], 10.0)}
    check = check_rules_at_horizon(rules, problems, steps=6)
    genome_config = load_neat_config().genome_config
    for name, rule in rules.items():
        for family in HELD_OUT_TEST_FAMILIES:
            family_problems = [problem for problem in problems if problem.family == family]
            expected_validity = score_rule(rule, genome_config, family_problems, 6).valid
            assert check["rules"][name]["valid_by_family"][family] is expected_validity, (name, family)
        assert check["rules"][name]["valid"] is score_rule(rule, genome_config, problems, 6).valid
    assert check["rules"]["fast_sgd"]["valid_by_family"] == {
        "teacher_student_streaming": False,
        "least_squares": True,
        "mixture_classification_streaming": True,
    }
    assert check["rules_not_valid"] == ["fast_sgd"]
    assert check["rules_not_valid_by_family"] == {
        "teacher_student_streaming": ["fast_sgd"],
        "least_squares": [],
        "mixture_classification_streaming": [],
    }
    assert check["rules"]["fast_sgd"]["by_family"]["teacher_student_streaming"]["diverged_problem_count"] == 3


# --------------------------------------------------------------------------------------------------
# Update scales for held-out families
# --------------------------------------------------------------------------------------------------
def test_retune_update_scales_picks_the_best_valid_scale_for_every_rule(seeds):
    def score_of_genome(genome):
        scale = update_scale_of(genome)
        # the value keeps falling with the scale, but scales above 10 are not valid
        return _score_with_family_means({"a": -math.log10(scale) - 5.0}, valid=scale <= 10.0 * (1 + 1e-9))

    evaluator = PreparedScoreEvaluator([types.SimpleNamespace(family="a")], score_of_genome)
    rules = {"sgd": seeds["sgd"], "adam": seeds["adam"]}
    retuned, record_by_rule = retune_update_scales(rules, evaluator, "final_validation")
    # 10 lies inside the grid, so the grid is not extended
    assert evaluator.rules_run == len(rules) * len(UPDATE_SCALE_FACTORS)
    for name in rules:
        assert update_scale_of(retuned[name]) == pytest.approx(10.0)
        assert record_by_rule[name]["best_update_scale_factor"] == pytest.approx(10.0)
        assert not record_by_rule[name]["best_factor_is_at_grid_edge"]
        assert not record_by_rule[name]["grid_was_extended"]
        assert record_by_rule[name]["has_valid_factor"]
        assert update_scale_of(rules[name]) == 1.0


def test_retune_update_scales_extends_the_grid_while_the_best_factor_is_at_an_end(seeds):
    log10_optimum_by_seed_rule = {"sgd": 3.5, "adam": -3.3, "lion": 5.0}

    def score_of_genome(genome):
        log10_scale = math.log10(update_scale_of(genome))
        return _score_with_family_means({"a": (log10_scale - log10_optimum_by_seed_rule[genome.seed_name]) ** 2})

    rules = {name: seeds[name] for name in log10_optimum_by_seed_rule}
    _, record_by_rule = retune_update_scales(
        rules, PreparedScoreEvaluator([types.SimpleNamespace(family="a")], score_of_genome)
    )
    scored_factors = {
        name: sorted(float(factor) for factor in record["selection_value_by_factor"])
        for name, record in record_by_rule.items()
    }
    # upwards: 100, 300, 1000 and 3000 are each best in turn; 10000 shows that 3000 lies inside
    assert scored_factors["sgd"] == pytest.approx(sorted(UPDATE_SCALE_FACTORS + LARGER_UPDATE_SCALE_FACTORS))
    assert record_by_rule["sgd"]["best_update_scale_factor"] == pytest.approx(3000.0)
    assert not record_by_rule["sgd"]["best_factor_is_at_grid_edge"] and record_by_rule["sgd"]["grid_was_extended"]
    # downwards to 0.0003, with 0.0001 to show that it lies inside
    assert scored_factors["adam"] == pytest.approx(sorted(UPDATE_SCALE_FACTORS + SMALLER_UPDATE_SCALE_FACTORS))
    assert record_by_rule["adam"]["best_update_scale_factor"] == pytest.approx(0.0003)
    # an optimum beyond the extended grid leaves the best factor at its end, and the record says so
    assert record_by_rule["lion"]["best_update_scale_factor"] == pytest.approx(LARGER_UPDATE_SCALE_FACTORS[-1])
    assert record_by_rule["lion"]["best_factor_is_at_grid_edge"]
    assert not record_by_rule["adam"]["best_factor_is_at_grid_edge"] and record_by_rule["adam"]["grid_was_extended"]
    _, without_extension = retune_update_scales(
        rules, PreparedScoreEvaluator([types.SimpleNamespace(family="a")], score_of_genome), extend_grid=False
    )
    assert without_extension["sgd"]["best_update_scale_factor"] == pytest.approx(max(UPDATE_SCALE_FACTORS))
    assert without_extension["sgd"]["best_factor_is_at_grid_edge"]
    # the lower end of the grid is an edge too
    assert without_extension["adam"]["best_update_scale_factor"] == pytest.approx(min(UPDATE_SCALE_FACTORS))
    assert without_extension["adam"]["best_factor_is_at_grid_edge"]


def test_retune_update_scales_uses_the_field_of_the_selection_objective(seeds):
    def score_of_genome(genome):
        log10_scale = math.log10(update_scale_of(genome))
        # final validation is best at scale 10, training area at scale 0.1
        return _score_of_two_fields((log10_scale - 1.0) ** 2, (log10_scale + 1.0) ** 2)

    rules = {"sgd": seeds["sgd"]}
    evaluator = PreparedScoreEvaluator([types.SimpleNamespace(family="a")], score_of_genome)
    _, by_final_validation = retune_update_scales(rules, evaluator, "final_validation")
    _, by_training_area = retune_update_scales(rules, evaluator, "training_area")
    assert by_final_validation["sgd"]["best_update_scale_factor"] == pytest.approx(10.0)
    assert by_training_area["sgd"]["best_update_scale_factor"] == pytest.approx(0.1)


# --------------------------------------------------------------------------------------------------
# Statistics used by the comparison
# --------------------------------------------------------------------------------------------------
def test_holm_adjustment_matches_a_hand_computed_family():
    # sorted: 0.005 (x4), 0.01 (x3), 0.03 (x2), 0.04 (x1, raised to the running maximum 0.06)
    assert holm_adjusted_p_values([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm_adjusted_p_values([0.5, 0.6]) == pytest.approx([1.0, 1.0])
    assert holm_adjusted_p_values([0.6, 0.7]) == pytest.approx([1.0, 1.0])  # 1.2 without the cap
    assert holm_adjusted_p_values([]) == []


def test_bootstrap_interval_is_reproducible_and_covers_a_constant():
    assert bootstrap_mean_interval([2.0] * 6) == (2.0, 2.0)
    assert bootstrap_mean_interval([0.1, 0.4, -0.2, 0.3]) == bootstrap_mean_interval([0.1, 0.4, -0.2, 0.3])
    assert all(math.isnan(bound) for bound in bootstrap_mean_interval([]))


def test_bootstrap_interval_of_a_large_normal_sample_has_the_width_of_the_normal_interval():
    sample = np.random.default_rng(7).normal(size=400)
    standard_error = float(np.std(sample, ddof=1) / math.sqrt(sample.size))
    lower, upper = bootstrap_mean_interval(sample)
    assert (upper - lower) / 2 == pytest.approx(1.96 * standard_error, rel=0.05)
    assert lower < float(np.mean(sample)) < upper
    narrower_lower, narrower_upper = bootstrap_mean_interval(sample, confidence=0.90)
    # the 90% interval of a normal mean is 1.645 / 1.96, about 16% narrower
    assert (narrower_upper - narrower_lower) / (upper - lower) == pytest.approx(1.645 / 1.96, rel=0.05)


# --------------------------------------------------------------------------------------------------
# Comparison on held-out problems
# --------------------------------------------------------------------------------------------------
HELD_OUT_TEST_FAMILIES = TRAINING_FAMILIES + ["mixture_classification_streaming"]


@pytest.fixture(scope="module")
def held_out_comparison():
    """compare_on_held_out on three problems of each of two training families and one held-out family."""
    seeds = build_seed_genomes(load_neat_config().genome_config)
    problems = make_problem_suite(HELD_OUT_TEST_FAMILIES, problems_per_family=3, random_seed=13)
    rules = {
        "sgd": seeds["sgd"],
        "adam": scale_learning_rate(seeds["adam"], 10.0),
        "diverging": scale_learning_rate(seeds["sgd"], 1.0e12),
        "evolved": scale_learning_rate(seeds["sgd"], 0.5),
        "constants_only": scale_learning_rate(seeds["adam"], 20.0),
    }
    comparison = compare_on_held_out(
        rules,
        problems,
        steps=6,
        candidate_names=("evolved", "constants_only"),
        tuned_seed_names=["sgd", "adam"],
        claim_families=TRAINING_FAMILIES,
    )
    return problems, rules, comparison


def _values_of_family(comparison, name, field_name, family):
    values = comparison["per_problem_log_ratios"][name][field_name]
    return [value for value, problem_family in zip(values, comparison["problem_families"]) if problem_family == family]


def test_compare_on_held_out_tests_each_candidate_against_every_other_rule_within_each_family(held_out_comparison):
    problems, rules, comparison = held_out_comparison
    assert comparison["families"] == HELD_OUT_TEST_FAMILIES and comparison["steps"] == 6
    assert comparison["claim_families"] == TRAINING_FAMILIES
    assert comparison["problem_families"] == [problem.family for problem in problems]
    assert set(comparison["tests"]) == {"evolved", "constants_only"}
    for candidate_name, candidate_tests in comparison["tests"].items():
        assert set(candidate_tests) == set(HELD_OUT_TEST_FAMILIES)  # no pooled group
        for family, family_tests in candidate_tests.items():
            # a streaming family has no final training loss, so that field is not tested there
            expected_fields = set(SCORE_FIELDS) - ({"final_training_log_ratio"} if "streaming" in family else set())
            assert set(family_tests) == expected_fields
            for field_name, tests_of_field in family_tests.items():
                assert set(tests_of_field) == set(rules) - {candidate_name}
                for other_name, test in tests_of_field.items():
                    expected = compare_candidate_with_baseline(
                        _values_of_family(comparison, candidate_name, field_name, family),
                        _values_of_family(comparison, other_name, field_name, family),
                    )
                    assert {key: value for key, value in test.items() if not key.startswith("discordant")} == expected


def test_compare_on_held_out_makes_claims_over_the_claim_families_with_the_largest_one_sided_p(held_out_comparison):
    _, _, comparison = held_out_comparison
    tests = comparison["tests"]["evolved"]
    claims = comparison["claims_over_families"]["evolved"]
    # the final training loss is not defined in the streaming claim family, so no claim is made in that field
    assert set(claims) == set(SCORE_FIELDS) - {"final_training_log_ratio"}
    for field_name, claims_of_field in claims.items():
        assert set(claims_of_field) == {"sgd", "adam", "diverging", "constants_only"}
        for other_name, claim in claims_of_field.items():
            one_sided_p_values = {
                family: tests[family][field_name][other_name]["signed_rank_test"]["one_sided_p_candidate_lower"]
                for family in TRAINING_FAMILIES
            }
            assert claim["one_sided_p_candidate_lower_by_family"] == one_sided_p_values
            assert claim["intersection_union_p_value"] == max(one_sided_p_values.values())
            assert claim["hodges_lehmann_estimate_below_zero_in_every_family"] == all(
                tests[family][field_name][other_name]["hodges_lehmann"]["estimate"] < 0.0
                for family in TRAINING_FAMILIES
            )
        every_tuned_seed = comparison["every_tuned_seed"]["evolved"][field_name]
        assert every_tuned_seed["tuned_seeds"] == ["sgd", "adam"] and every_tuned_seed["families"] == TRAINING_FAMILIES
        assert every_tuned_seed["intersection_union_p_value"] == max(
            claims_of_field[name]["intersection_union_p_value"] for name in ("sgd", "adam")
        )
    assert comparison["claims_over_families"]["evolved"]["final_validation_log_ratio"]["diverging"][
        "hodges_lehmann_estimate_below_zero_in_every_family"
    ]


def test_compare_on_held_out_counts_divergence_and_problems_that_end_above_their_initial_loss(held_out_comparison):
    _, _, comparison = held_out_comparison
    for family in HELD_OUT_TEST_FAMILIES:
        diverging_row = comparison["rules"]["diverging"]["by_family"][family]
        assert diverging_row["problem_count"] == 3 and diverging_row["diverged_problem_count"] == 3
        assert diverging_row["problem_count_ending_above_initial_validation_loss"] == 3
        evolved_row = comparison["rules"]["evolved"]["by_family"][family]
        evolved_final_values = _values_of_family(comparison, "evolved", "final_validation_log_ratio", family)
        assert evolved_row["median"]["final_validation_log_ratio"] == pytest.approx(np.median(evolved_final_values))
        assert evolved_row["mean_depends_on_cap"]["final_validation_log_ratio"] == pytest.approx(
            np.mean(evolved_final_values)
        )
        assert (evolved_row["median"]["final_training_log_ratio"] is None) == ("streaming" in family)
        against_diverging = comparison["tests"]["evolved"][family]["final_validation_log_ratio"]["diverging"]
        evolved_ends_above = [value > 0.0 for value in evolved_final_values]
        assert against_diverging["discordant_count_candidate_ends_above_initial"] == 0
        assert against_diverging["discordant_count_other_ends_above_initial"] == evolved_ends_above.count(False)
        assert against_diverging["candidate_lower_on_problems"] == 3
    assert comparison["per_problem_diverged"]["diverging"] == [True] * 9
    assert comparison["rules"]["sgd"]["update_scale"] == 1.0 and comparison["rules"]["sgd"]["complexity"] == 1


def test_compare_on_held_out_refuses_claim_families_without_problems(seeds):
    problems = make_problems(2, random_seed=17, family="least_squares")
    rules = {"sgd": seeds["sgd"], "evolved": scale_learning_rate(seeds["sgd"], 0.5)}
    with pytest.raises(ValueError):
        compare_on_held_out(rules, problems, steps=3, claim_families=["teacher_student_streaming"])


def test_add_holm_adjustment_adjusts_the_one_sided_p_values_of_a_candidate_against_every_other_rule(
    held_out_comparison,
):
    comparison = copy.deepcopy(held_out_comparison[2])
    assert add_holm_adjustment([comparison]) == 4  # four other rules per candidate, family and score field
    for candidate_tests in comparison["tests"].values():
        for family_tests in candidate_tests.values():
            for tests_of_field in family_tests.values():
                tests = list(tests_of_field.values())
                assert [test["holm_adjusted_one_sided_p_candidate_lower"] for test in tests] == pytest.approx(
                    holm_adjusted_p_values([test["signed_rank_test"]["one_sided_p_candidate_lower"] for test in tests])
                )
                assert all(test["holm_family_size"] == 4 for test in tests)


def test_rules_not_valid_before_held_out_scoring_are_marked_by_family_and_unchecked_families_are_null(
    held_out_comparison,
):
    comparison = copy.deepcopy(held_out_comparison[2])
    mark_rules_not_valid_before_held_out_scoring(
        comparison,
        {"teacher_student_streaming": ["adam", "no_such_rule"], "least_squares": []},
        "check at 6 steps",
    )
    assert comparison["check_before_held_out_scoring"] == "check at 6 steps"
    assert comparison["rules_not_valid_before_held_out_scoring"] == ["adam"]
    assert comparison["families_not_checked_before_held_out_scoring"] == ["mixture_classification_streaming"]
    assert {name: row["valid_before_held_out_scoring"] for name, row in comparison["rules"].items()} == {
        "sgd": True,
        "adam": False,
        "diverging": True,
        "evolved": True,
        "constants_only": True,
    }
    assert {
        family: row["valid_before_held_out_scoring"] for family, row in comparison["rules"]["adam"]["by_family"].items()
    } == {"teacher_student_streaming": False, "least_squares": True, "mixture_classification_streaming": None}
    assert {
        family: row["valid_before_held_out_scoring"] for family, row in comparison["rules"]["sgd"]["by_family"].items()
    } == {"teacher_student_streaming": True, "least_squares": True, "mixture_classification_streaming": None}


def _comparison_with_rules_reported_separately(rules_reported_separately_by_family):
    seeds = build_seed_genomes(load_neat_config().genome_config)
    problems = make_problem_suite(HELD_OUT_TEST_FAMILIES, problems_per_family=3, random_seed=13)
    rules = {
        "sgd": seeds["sgd"],
        "adam": scale_learning_rate(seeds["adam"], 10.0),
        "fast_sgd": scale_learning_rate(seeds["sgd"], 10.0),
        "evolved": scale_learning_rate(seeds["sgd"], 0.5),
        "constants_only": scale_learning_rate(seeds["adam"], 20.0),
    }
    comparison = compare_on_held_out(
        rules,
        problems,
        steps=6,
        candidate_names=("evolved", "constants_only"),
        tuned_seed_names=["sgd", "adam", "fast_sgd"],
        claim_families=TRAINING_FAMILIES,
        rules_reported_separately_by_family=rules_reported_separately_by_family,
    )
    add_holm_adjustment([comparison])
    return comparison


def test_a_rule_that_failed_the_check_in_a_family_is_tested_there_apart_from_the_claims_and_holm_families():
    # fast_sgd fails in teacher_student_streaming only (sgd at 10 times the learning rate diverges there)
    comparison = _comparison_with_rules_reported_separately(
        {"teacher_student_streaming": ["fast_sgd"], "least_squares": [], "mixture_classification_streaming": []}
    )
    field_name = "final_validation_log_ratio"
    for candidate_name in ("evolved", "constants_only"):
        tests = comparison["tests"][candidate_name]
        separate = comparison["tests_reported_separately"][candidate_name]
        assert "fast_sgd" not in tests["teacher_student_streaming"][field_name]
        assert set(separate) == {"teacher_student_streaming"}
        assert set(separate["teacher_student_streaming"][field_name]) == {"fast_sgd"}
        # in the other families fast_sgd passed and is tested as usual
        assert "fast_sgd" in tests["least_squares"][field_name]
        assert "fast_sgd" in tests["mixture_classification_streaming"][field_name]
        # no claim over the training families against fast_sgd, and it is no part of the every-tuned-seed claim
        assert "fast_sgd" not in comparison["claims_over_families"][candidate_name][field_name]
        assert comparison["every_tuned_seed"][candidate_name][field_name]["tuned_seeds"] == ["sgd", "adam"]
        # the Holm family of the tests holds the other three rules, the separate one is a family of one
        assert {test["holm_family_size"] for test in tests["teacher_student_streaming"][field_name].values()} == {3}
        assert separate["teacher_student_streaming"][field_name]["fast_sgd"]["holm_family_size"] == 1
    assert comparison["claims_not_made"] == {}


def test_a_candidate_that_failed_the_check_in_a_claim_family_makes_no_claim_and_says_why():
    comparison = _comparison_with_rules_reported_separately(
        {"teacher_student_streaming": ["evolved"], "least_squares": [], "mixture_classification_streaming": []}
    )
    field_name = "final_validation_log_ratio"
    assert comparison["tests"]["evolved"]["teacher_student_streaming"] == {}
    separate = comparison["tests_reported_separately"]["evolved"]["teacher_student_streaming"][field_name]
    assert set(separate) == {"sgd", "adam", "fast_sgd", "constants_only"}
    assert set(comparison["tests"]["evolved"]["least_squares"][field_name]) == set(separate)
    assert comparison["claims_over_families"]["evolved"] == {} and comparison["every_tuned_seed"]["evolved"] == {}
    assert "teacher_student_streaming" in comparison["claims_not_made"]["evolved"]
    # the other candidate is tested against evolved apart from its other tests, and still makes its claims
    assert set(comparison["tests_reported_separately"]["constants_only"]["teacher_student_streaming"][field_name]) == {
        "evolved"
    }
    assert "constants_only" not in comparison["claims_not_made"]
    assert set(comparison["claims_over_families"]["constants_only"][field_name]) == {"sgd", "adam", "fast_sgd"}


def test_the_every_tuned_seed_claim_takes_the_largest_p_value_over_the_tuned_seeds(seeds):
    problems = make_problem_suite(TRAINING_FAMILIES, problems_per_family=3, random_seed=13)
    rules = {
        "sgd": seeds["sgd"],
        # a hundredth of the learning rate: the candidate is lower on every problem
        "slow_sgd": scale_learning_rate(seeds["sgd"], 0.01),
        "evolved": scale_learning_rate(seeds["sgd"], 0.5),
    }
    comparison = compare_on_held_out(
        rules, problems, steps=6, candidate_names=("evolved",), tuned_seed_names=["sgd", "slow_sgd"]
    )
    field_name = "final_validation_log_ratio"
    claims = comparison["claims_over_families"]["evolved"][field_name]
    # three problems per family, all lower: the exact one-sided p-value is 1/8 in each family
    assert claims["slow_sgd"]["intersection_union_p_value"] == pytest.approx(0.125)
    assert claims["sgd"]["intersection_union_p_value"] == 1.0
    every_tuned_seed = comparison["every_tuned_seed"]["evolved"][field_name]
    assert every_tuned_seed["tuned_seeds"] == ["sgd", "slow_sgd"]
    assert every_tuned_seed["intersection_union_p_value"] == 1.0
    assert every_tuned_seed["hodges_lehmann_estimate_below_zero_against_every_tuned_seed_in_every_family"] is False
    assert claims["slow_sgd"]["hodges_lehmann_estimate_below_zero_in_every_family"] is True


def test_the_printed_tests_give_the_one_sided_upper_bound_beside_the_one_sided_p_value(seeds, capsys):
    problems = make_problem_suite(TRAINING_FAMILIES, problems_per_family=6, random_seed=13)
    rules = {"sgd": seeds["sgd"], "evolved": scale_learning_rate(seeds["sgd"], 0.5)}
    comparison = compare_on_held_out(rules, problems, steps=6, candidate_names=("evolved",), tuned_seed_names=["sgd"])
    add_holm_adjustment([comparison])
    evolve_update_rules._print_comparison("Held-out problems", comparison, "final_validation", ["evolved"])
    printed = capsys.readouterr().out
    for family in TRAINING_FAMILIES:
        hodges_lehmann = comparison["tests"]["evolved"][family]["final_validation_log_ratio"]["sgd"]["hodges_lehmann"]
        assert hodges_lehmann["one_sided_upper_bound"] is not None
        assert (
            f"one-sided upper bound {hodges_lehmann['one_sided_upper_bound']:+.4f} at"
            f" {hodges_lehmann['one_sided_upper_bound_achieved_confidence']:.3f}, unadjusted"
        ) in printed
    # the two-sided interval is not printed next to the one-sided p-values
    assert "] at" not in printed


def test_a_comparison_without_rules_reported_separately_tests_every_pair_in_the_claims():
    comparison = _comparison_with_rules_reported_separately(None)
    assert comparison["tests_reported_separately"] == {} and comparison["claims_not_made"] == {}
    assert set(comparison["claims_over_families"]["evolved"]["final_validation_log_ratio"]) == {
        "sgd",
        "adam",
        "fast_sgd",
        "constants_only",
    }


def test_json_ready_writes_missing_values_as_null():
    converted = json_ready(
        {"a": float("nan"), 2: [np.float64(1.5), np.int64(3), float("inf")], "b": (np.bool_(True), "text", None)}
    )
    assert converted == {"a": None, "2": [1.5, 3, None], "b": [True, "text", None]}
    assert json.loads(json.dumps(converted, allow_nan=False)) == converted
