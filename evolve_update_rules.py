"""Evolve optimizer update rules (``update_rule_graph.py``) and compare them with tuned seed rules.

    python evolve_update_rules.py --generations 40 --random-seed 0 --workers 4 \
        --output-dir artifacts/update_rules/seed0

What a run does (problems are described in ``update_rule_problems.py``, scores in
``update_rule_evaluation.py``, tests in ``update_rule_statistics.py``):

1. Draws four disjoint sets of problems from ``--task-seed``: meta-training problems (``--meta-train-tasks``
   per family of ``--task-families``), selection problems (``--selection-tasks`` per family), held-out
   problems (``--held-out-tasks`` per family, for the training families and for ``--held-out-families``)
   and, for each held-out family, a few problems on which update scales are retuned.
2. Tunes the learning rate of every seed rule on the meta-training problems over ``LEARNING_RATE_FACTORS``,
   extending the grid while a family's best factor is its first or last entry. The tuned seeds also define
   the scale on which the families are combined (``FamilyStandardization``).
3. Searches with the same budget of scored rules in three ways, each scored on the meta-training problems:

   ``random search``
       For every seed rule, ``--hyperparameter-trials`` random draws of its learning rate and its own
       hyperparameters (``update_rule_graph.SEED_HYPERPARAMETER_RANGES``). This is ordinary tuning of a
       standard optimizer.
   ``constants_only`` evolution
       NEAT from the tuned seeds with every structural mutation switched off: each genome keeps the graph
       of one seed and only connection weights and node biases change.
   ``structure_and_constants`` evolution
       NEAT as configured: mutation may also add and delete nodes and connections and change node functions.

   The first two are controls for the claim "evolution found a new rule": a gain that they also reach comes
   from tuning constants, not from a new structure. Evolution fitness is the Pareto front index
   (``pareto.nondominated_sort``) over three objectives to minimize: final validation loss, a loss area
   (training loss, or validation loss when ``--selection-objective`` is ``validation_area``) and rule
   complexity. Ties within a front are broken by ``--selection-objective``.
4. Selection: every method hands over its best candidates on the meta-training problems; the candidate
   that is best on the selection problems, among those valid there, is that method's rule. Seed learning
   rates, random-search results and evolved rules are all chosen this way, so no method is selected on
   fewer problems than another.
5. Scores every selected rule on the held-out problems at the training horizon and at
   ``--long-horizon-steps`` and tests each evolved rule against every other rule, per family and on the
   training families together (standardized). On a held-out family the rules are compared twice: as they
   are, and after an update scale is retuned for each rule on that family's retuning problems.

Every comparison is paired over problems: mean difference of log loss ratios with a bootstrap interval, a
Wilcoxon signed-rank p-value, the p-value after Holm's correction over the rules one candidate is compared
with and, for the claim "differs from every other rule", the largest single p-value. One run gives one
evolved rule; a claim about the method needs several runs with different seeds
(``scripts/summarize_update_rule_runs.py``).
"""

from __future__ import annotations

import argparse
import copy
import gzip
import itertools
import json
import logging
import math
import os
import pickle
import platform
import random
import subprocess
import time
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import neat
import numpy as np
import scipy
import torch

from metrics import Metric
from pareto import nondominated_sort
from update_rule_evaluation import (  # noqa: F401  (re-exported for scripts and tests)
    LOG_RATIO_CAP,
    LOG_RATIO_FLOOR,
    SCORE_FIELDS,
    FamilyStandardization,
    RuleEvaluator,
    RuleScore,
    mean_of_defined,
    rule_content_key,
    run_rule_on_problem,
    score_rule,
)
from update_rule_graph import (
    SEED_RULES,
    UpdateRuleGenome,
    build_seed_genomes,
    describe_update_rule,
    required_node_keys,
    rule_complexity,
    sample_seed_hyperparameters,
    scale_learning_rate,
    scale_update,
    update_scale_of,
)
from update_rule_problems import (  # noqa: F401  (re-exported for scripts and tests)
    DEFAULT_PROBLEM_FAMILY,
    PROBLEM_FAMILIES,
    EvaluationProblem,
    make_problem_suite,
    make_problems,
    problem_indices_by_family,
)
from update_rule_statistics import holm_adjusted_p_values, largest_p_value, paired_comparison
from utility import repository_file

logger = logging.getLogger(__name__)

LEARNING_RATE_FACTORS: Tuple[float, ...] = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
# Factors added, one at a time, while the best factor of a seed in some family is at the end of its grid.
LARGER_LEARNING_RATE_FACTORS: Tuple[float, ...] = (1000.0, 3000.0, 10000.0, 30000.0)
SMALLER_LEARNING_RATE_FACTORS: Tuple[float, ...] = (0.003, 0.001, 0.0003, 0.0001)
# Factors tried when the update of a finished rule is rescaled for a held-out family.
UPDATE_SCALE_FACTORS: Tuple[float, ...] = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
# A random search draws a seed's learning rate within this many decades of its tuned grid value.
RANDOM_SEARCH_LEARNING_RATE_DECADES = 1.0
INVALID_FITNESS = -1.0e6

DEFAULT_TRAINING_FAMILIES: Tuple[str, ...] = ("teacher_student_streaming", "least_squares")
DEFAULT_HELD_OUT_FAMILIES: Tuple[str, ...] = ("mixture_classification_streaming", "noisy_regression_full_batch")
# Seeds of the four problem sets of a run are these bases plus the task seed (plus a per-family offset).
META_TRAIN_SEED_BASE = 1_000
SELECTION_SEED_BASE = 500_000
HELD_OUT_SEED_BASE = 2_000_000
RETUNING_SEED_BASE = 3_000_000
# A larger task seed would make the meta-training seeds run into the selection seeds.
LARGEST_TASK_SEED = SELECTION_SEED_BASE - META_TRAIN_SEED_BASE
STANDARDIZED_GROUP = "training_families_standardized"
RANDOM_SEARCH_SUFFIX = "_random_search"


class FinalValidationLoss(Metric):
    name = "Final Validation Loss (mean log ratio)"
    objective = "min"


class TrainingLossArea(Metric):
    name = "Training Loss Area (mean log ratio)"
    objective = "min"


class ValidationLossArea(Metric):
    name = "Validation Loss Area (mean log ratio)"
    objective = "min"


class RuleComplexity(Metric):
    name = "Rule Complexity"
    objective = "min"


OBJECTIVES = (FinalValidationLoss, TrainingLossArea, RuleComplexity)

# What "best" means when a seed's learning rate is tuned, when Pareto ties are broken and when a rule is
# selected.
#   final_validation  the validation loss after the last step
#   training_area     how fast the loss on the training batches falls (on streaming problems every batch
#                     is unseen data; on full-batch problems with noisy targets this rewards fitting noise)
#   validation_area   how fast the loss on the validation set falls
SELECTION_OBJECTIVES = ("final_validation", "training_area", "validation_area")
DEFAULT_SELECTION_OBJECTIVE = "final_validation"
SCORE_FIELD_BY_SELECTION_OBJECTIVE = {
    "training_area": "training_area_log_ratio",
    "validation_area": "validation_area_log_ratio",
    "final_validation": "final_validation_log_ratio",
}

SEARCH_MODES = ("structure_and_constants", "constants_only")
# Name of each evolution's rule in the comparison tables.
RULE_NAME_BY_SEARCH_MODE = {"structure_and_constants": "evolved", "constants_only": "constants_only"}
STRUCTURAL_MUTATION_SETTINGS = (
    "conn_add_prob",
    "conn_delete_prob",
    "node_add_prob",
    "node_delete_prob",
    "activation_mutate_rate",
    "aggregation_mutate_rate",
    "enabled_mutate_rate",
)


def selection_value(
    score: RuleScore, selection_objective: str, standardization: Optional[FamilyStandardization] = None
) -> float:
    """Return the quantity to minimize under ``selection_objective``.

    Without ``standardization`` this is the mean log ratio over all problems; with it, the mean over the
    families of the standardized family means, which lets no single family decide the order.
    """
    if selection_objective not in SCORE_FIELD_BY_SELECTION_OBJECTIVE:
        raise ValueError(f"unknown selection objective {selection_objective!r}")
    field_name = SCORE_FIELD_BY_SELECTION_OBJECTIVE[selection_objective]
    if standardization is None:
        return getattr(score, field_name)
    return standardization.standardized_value(score, field_name)


def apply_search_mode(genome_config, search_mode: str) -> None:
    """Switch off, in place, every mutation that ``search_mode`` does not allow."""
    if search_mode not in SEARCH_MODES:
        raise ValueError(f"unknown search mode {search_mode!r}")
    if search_mode == "constants_only":
        for setting_name in STRUCTURAL_MUTATION_SETTINGS:
            setattr(genome_config, setting_name, 0.0)


def assign_pareto_fitness(
    genomes: Sequence,
    scores: Dict[int, RuleScore],
    selection_objective: str = DEFAULT_SELECTION_OBJECTIVE,
    standardization: Optional[FamilyStandardization] = None,
) -> None:
    """Set ``genome.fitness`` to minus the Pareto front index, with ties broken by the selection objective."""
    area_metric, area_objective = (
        (ValidationLossArea, "validation_area")
        if selection_objective == "validation_area"
        else (TrainingLossArea, "training_area")
    )
    objective_values = {}
    for genome in genomes:
        score = scores[genome.key]
        if not score.valid:
            genome.fitness = INVALID_FITNESS
            continue
        objective_values[genome.key] = {
            FinalValidationLoss: selection_value(score, "final_validation", standardization),
            area_metric: selection_value(score, area_objective, standardization),
            RuleComplexity: float(rule_complexity(genome)),
        }
    if not objective_values:
        return
    fronts = nondominated_sort(objective_values)
    ranked_by_selection = sorted(
        objective_values, key=lambda key: selection_value(scores[key], selection_objective, standardization)
    )
    selection_rank = {key: rank for rank, key in enumerate(ranked_by_selection)}
    genome_by_key = {genome.key: genome for genome in genomes}
    for front_index, front in enumerate(fronts):
        for key in front:
            tie_break = 1.0 - selection_rank[key] / max(1, len(selection_rank))  # in (0, 1]
            genome_by_key[key].fitness = -float(front_index) + 0.99 * tie_break


# --------------------------------------------------------------------------------------------------
# Tuning the seed rules
# --------------------------------------------------------------------------------------------------
@dataclass
class SeedTuning:
    """Result of ``tune_seeds``."""

    # name -> the seed at its best learning-rate factor on the tuning problems
    tuned_seeds: Dict[str, UpdateRuleGenome]
    # name -> the best few factors, best first (candidates for the selection problems)
    candidates: Dict[str, List[UpdateRuleGenome]]
    table: Dict[str, Dict]
    standardization: FamilyStandardization


def _family_mean(score: RuleScore, family: str, field_name: str) -> float:
    if family not in score.family_means:
        return LOG_RATIO_CAP
    return score.family_means[family][field_name]


def _grid_ends_holding_a_family_optimum(
    score_by_factor: Dict[float, RuleScore], families: Sequence[str], field_name: str
) -> set:
    """Which ends ("smallest", "largest") of a seed's factor grid are the best factor of some family."""
    ends = set()
    smallest_factor, largest_factor = min(score_by_factor), max(score_by_factor)
    for family in families:
        best_factor = min(
            sorted(score_by_factor), key=lambda factor: _family_mean(score_by_factor[factor], family, field_name)
        )
        if best_factor == smallest_factor:
            ends.add("smallest")
        if best_factor == largest_factor:
            ends.add("largest")
    return ends


def _standardization_from_seed_scores(
    score_by_seed_and_factor: Dict[str, Dict[float, RuleScore]], families: Sequence[str]
) -> FamilyStandardization:
    """Center and scale per family and score field: mean and standard deviation, over the seeds, of the
    family mean each seed reaches at the factor that is best for that family and field."""
    center: Dict[str, Dict[str, float]] = {family: {} for family in families}
    scale: Dict[str, Dict[str, float]] = {family: {} for family in families}
    for family in families:
        for field_name in SCORE_FIELDS:
            best_value_per_seed = [
                min(_family_mean(score, family, field_name) for score in score_by_factor.values())
                for score_by_factor in score_by_seed_and_factor.values()
            ]
            if any(math.isnan(value) for value in best_value_per_seed):  # the field is not defined here
                center[family][field_name], scale[family][field_name] = float("nan"), float("nan")
            elif len(best_value_per_seed) == 1:
                center[family][field_name], scale[family][field_name] = best_value_per_seed[0], 1.0
            else:
                center[family][field_name] = float(np.mean(best_value_per_seed))
                scale[family][field_name] = float(np.std(best_value_per_seed, ddof=1))
    return FamilyStandardization(center=center, scale=scale)


def tune_seeds(
    genome_config,
    evaluator: RuleEvaluator,
    selection_objective: str = DEFAULT_SELECTION_OBJECTIVE,
    extend_grid: bool = True,
    candidate_count: int = 3,
) -> SeedTuning:
    """Tune the learning rate of every seed rule on the evaluator's problems."""
    seeds = build_seed_genomes(genome_config)
    families = list(problem_indices_by_family(evaluator.problems))
    field_name = SCORE_FIELD_BY_SELECTION_OBJECTIVE[selection_objective]
    score_by_seed_and_factor: Dict[str, Dict[float, RuleScore]] = {name: {} for name in seeds}

    def score_factors(seed_factor_pairs: List[Tuple[str, float]]) -> None:
        genomes = [scale_learning_rate(seeds[name], factor) for name, factor in seed_factor_pairs]
        for (name, factor), score in zip(seed_factor_pairs, evaluator.score_many(genomes)):
            score_by_seed_and_factor[name][factor] = score

    score_factors([(name, factor) for name in seeds for factor in LEARNING_RATE_FACTORS])
    if extend_grid:
        unused_larger_factors = {name: list(LARGER_LEARNING_RATE_FACTORS) for name in seeds}
        unused_smaller_factors = {name: list(SMALLER_LEARNING_RATE_FACTORS) for name in seeds}
        while True:
            requested_pairs: List[Tuple[str, float]] = []
            for name in seeds:
                ends = _grid_ends_holding_a_family_optimum(score_by_seed_and_factor[name], families, field_name)
                if "largest" in ends and unused_larger_factors[name]:
                    requested_pairs.append((name, unused_larger_factors[name].pop(0)))
                if "smallest" in ends and unused_smaller_factors[name]:
                    requested_pairs.append((name, unused_smaller_factors[name].pop(0)))
            if not requested_pairs:
                break
            score_factors(requested_pairs)

    standardization = _standardization_from_seed_scores(score_by_seed_and_factor, families)
    tuned_seeds: Dict[str, UpdateRuleGenome] = {}
    candidates: Dict[str, List[UpdateRuleGenome]] = {}
    table: Dict[str, Dict] = {}
    for name, seed in seeds.items():
        score_by_factor = score_by_seed_and_factor[name]
        factors = sorted(score_by_factor)
        valid_factors = [factor for factor in factors if score_by_factor[factor].valid]
        value_by_factor = {
            factor: selection_value(score_by_factor[factor], selection_objective, standardization) for factor in factors
        }
        ranked_factors = sorted(valid_factors or factors, key=value_by_factor.get)
        best_factor = ranked_factors[0]
        candidates[name] = []
        for factor in ranked_factors[:candidate_count]:
            candidate = scale_learning_rate(seed, factor)
            candidate.seed_name = name
            candidate.learning_rate_factor = factor
            candidates[name].append(candidate)
        tuned_seeds[name] = candidates[name][0]
        table[name] = {
            "default_learning_rate": SEED_RULES[name][1],
            "best_factor": best_factor,
            "best_factor_is_at_grid_edge": best_factor in (factors[0], factors[-1]),
            "has_valid_factor": bool(valid_factors),
            "selection_value_by_factor": {str(factor): value_by_factor[factor] for factor in factors},
            "family_mean_by_factor": {
                family: {str(factor): _family_mean(score_by_factor[factor], family, field_name) for factor in factors}
                for family in families
            },
            "diverged_problems_by_factor": {
                str(factor): score_by_factor[factor].diverged_problem_count for factor in factors
            },
        }
    return SeedTuning(tuned_seeds=tuned_seeds, candidates=candidates, table=table, standardization=standardization)


def tune_seed_learning_rates(
    genome_config,
    problems,
    steps: int,
    selection_objective: str = DEFAULT_SELECTION_OBJECTIVE,
    evaluator: Optional[RuleEvaluator] = None,
) -> Tuple[Dict[str, UpdateRuleGenome], Dict]:
    """Return every seed at its best learning-rate factor on ``problems``, and the tuning table."""
    if evaluator is not None:
        seed_tuning = tune_seeds(genome_config, evaluator, selection_objective)
    else:
        with RuleEvaluator(problems, steps) as own_evaluator:
            seed_tuning = tune_seeds(genome_config, own_evaluator, selection_objective)
    return seed_tuning.tuned_seeds, seed_tuning.table


def tune_seed_hyperparameters(
    genome_config,
    evaluator: RuleEvaluator,
    seed_tuning: SeedTuning,
    selection_objective: str,
    trials_per_seed: int,
    random_seed: int,
    candidate_count: int = 10,
) -> Tuple[Dict[str, List[UpdateRuleGenome]], Dict[str, Dict]]:
    """Random search over the learning rate and the other hyperparameters of every seed rule.

    The first trial of a seed is its grid-tuned version, so the search result is never worse than it on the
    evaluator's problems. In the other trials the learning rate is drawn log-uniformly within
    ``RANDOM_SEARCH_LEARNING_RATE_DECADES`` decades of the grid-tuned value and every other hyperparameter
    from ``SEED_HYPERPARAMETER_RANGES``. Returns, per seed, the best ``candidate_count`` valid trials (best
    first) and a table.
    """
    random_generator = random.Random(random_seed)
    trials: List[Tuple[str, UpdateRuleGenome]] = []
    for name in SEED_RULES:
        trials.append((name, seed_tuning.tuned_seeds[name]))
        tuned_learning_rate = SEED_RULES[name][1] * seed_tuning.table[name]["best_factor"]
        for _ in range(max(0, trials_per_seed - 1)):
            learning_rate = tuned_learning_rate * 10.0 ** random_generator.uniform(
                -RANDOM_SEARCH_LEARNING_RATE_DECADES, RANDOM_SEARCH_LEARNING_RATE_DECADES
            )
            hyperparameters = sample_seed_hyperparameters(name, random_generator)
            trial_genome = build_seed_genomes(
                genome_config, learning_rates={name: learning_rate}, hyperparameters={name: hyperparameters}
            )[name]
            trials.append((name, trial_genome))
    trial_scores = evaluator.score_many([genome for _, genome in trials])
    candidates: Dict[str, List[UpdateRuleGenome]] = {}
    table: Dict[str, Dict] = {}
    for name in SEED_RULES:
        seed_trials = [
            (selection_value(score, selection_objective, seed_tuning.standardization), trial_index, genome, score)
            for trial_index, ((trial_name, genome), score) in enumerate(zip(trials, trial_scores))
            if trial_name == name
        ]
        valid_trials = sorted((trial for trial in seed_trials if trial[3].valid), key=lambda trial: trial[:2])
        ranked_trials = valid_trials or sorted(seed_trials, key=lambda trial: trial[:2])
        candidates[name] = []
        for _, _, genome, _ in ranked_trials[:candidate_count]:
            candidate = copy.deepcopy(genome)
            candidate.seed_name = name
            candidates[name].append(candidate)
        table[name] = {
            "trials": len(seed_trials),
            "valid_trials": len(valid_trials),
            "grid_tuned_selection_value": seed_trials[0][0],
            "best_selection_value": ranked_trials[0][0],
            "best_hyperparameters": dict(getattr(ranked_trials[0][2], "hyperparameters", {})),
        }
    return candidates, table


# --------------------------------------------------------------------------------------------------
# Evolution
# --------------------------------------------------------------------------------------------------
def structure_signature(genome) -> Tuple:
    """Topology and node functions of the part of the graph that reaches an output, ignoring weights."""
    required = required_node_keys(genome)
    nodes = tuple(sorted((key, genome.nodes[key].activation, genome.nodes[key].aggregation) for key in required))
    edges = tuple(
        sorted(key for key, connection in genome.connections.items() if connection.enabled and key[1] in required)
    )
    return nodes, edges


class GenerationRecorder(neat.reporting.BaseReporter):
    """Keeps, per generation, the best score and the population's validity and novelty."""

    def __init__(
        self,
        seed_signatures: set,
        selection_objective: str = DEFAULT_SELECTION_OBJECTIVE,
        standardization: Optional[FamilyStandardization] = None,
    ):
        self.history: List[Dict] = []
        self.seed_signatures = seed_signatures
        self.selection_objective = selection_objective
        self.standardization = standardization

    def record(self, generation: int, genomes: Sequence, scores: Dict[int, RuleScore]) -> None:
        def value_of(genome) -> float:
            return selection_value(scores[genome.key], self.selection_objective, self.standardization)

        valid = [genome for genome in genomes if scores[genome.key].valid]
        best = min(valid, key=value_of) if valid else None
        best_score = scores[best.key] if best is not None else None
        self.history.append(
            {
                "generation": generation,
                "population": len(genomes),
                "valid": len(valid),
                "structurally_new": sum(
                    1 for genome in valid if structure_signature(genome) not in self.seed_signatures
                ),
                "best_selection_value": value_of(best) if best is not None else None,
                "best_final_validation_log_ratio": (
                    best_score.final_validation_log_ratio if best_score is not None else None
                ),
                "best_training_area_log_ratio": (
                    best_score.training_area_log_ratio if best_score is not None else None
                ),
                "best_validation_area_log_ratio": (
                    best_score.validation_area_log_ratio if best_score is not None else None
                ),
                "best_complexity": rule_complexity(best) if best is not None else None,
            }
        )


@dataclass
class EvolutionResult:
    """Result of ``evolve``. ``candidates`` holds the best distinct valid rules of all generations, best
    first, as (genome, score on the evolution's problems); ``best_genome`` is the first of them."""

    best_genome: Optional[UpdateRuleGenome]
    best_score: Optional[RuleScore]
    history: List[Dict]
    candidates: List[Tuple[UpdateRuleGenome, RuleScore]]


def evolve(
    config,
    tuned_seeds,
    problems,
    steps: int,
    generations: int,
    selection_objective: str = DEFAULT_SELECTION_OBJECTIVE,
    evaluator: Optional[RuleEvaluator] = None,
    standardization: Optional[FamilyStandardization] = None,
    candidate_count: int = 10,
) -> EvolutionResult:
    """Run NEAT from the tuned seeds and keep the best distinct rules of all generations."""
    owns_evaluator = evaluator is None
    if evaluator is None:
        evaluator = RuleEvaluator(problems, steps)
    seed_list = list(tuned_seeds.values())
    # New hidden nodes must not reuse a key of any seed, whichever config object built the seeds.
    largest_seed_node_key = max(max(genome.nodes) for genome in seed_list)
    config.genome_config.node_indexer = itertools.count(largest_seed_node_key + 1)

    population = neat.Population(config)
    next_key = max(population.population) + 1
    initial_population = {}
    for index in range(config.pop_size):
        genome = copy.deepcopy(seed_list[index % len(seed_list)])
        genome.key = next_key + index
        genome.fitness = None
        if index >= len(seed_list):  # every seed is present once unmutated; the rest start one mutation away
            genome.mutate(config.genome_config)
        initial_population[genome.key] = genome
    population.population = initial_population
    population.reproduction.genome_indexer = iter(range(next_key + config.pop_size, 10**9))
    population.species.speciate(config, population.population, population.generation)

    recorder = GenerationRecorder(
        {structure_signature(seed) for seed in seed_list}, selection_objective, standardization
    )
    # content key -> (selection value, order of first appearance, genome, score), for the best rules so far
    best_by_content_key: Dict = {}
    appearance_counter = itertools.count()

    def evaluate_population(genome_pairs, neat_config):
        genomes = [genome for _, genome in genome_pairs]
        scores = dict(zip((genome.key for genome in genomes), evaluator.score_many(genomes)))
        assign_pareto_fitness(genomes, scores, selection_objective, standardization)
        recorder.record(population.generation, genomes, scores)
        for genome in genomes:
            score = scores[genome.key]
            if not score.valid:
                continue
            content_key = rule_content_key(genome)
            if content_key not in best_by_content_key:
                best_by_content_key[content_key] = (
                    selection_value(score, selection_objective, standardization),
                    next(appearance_counter),
                    copy.deepcopy(genome),
                    score,
                )
        if len(best_by_content_key) > candidate_count:
            kept = sorted(best_by_content_key.items(), key=lambda item: item[1][:2])[:candidate_count]
            best_by_content_key.clear()
            best_by_content_key.update(kept)
        latest = recorder.history[-1]
        logger.info(
            "generation %d: valid %d/%d, structurally new %d, best %s %s (complexity %s)",
            latest["generation"],
            latest["valid"],
            latest["population"],
            latest["structurally_new"],
            selection_objective,
            f"{latest['best_selection_value']:.4f}" if latest["best_selection_value"] is not None else "none",
            latest["best_complexity"],
        )

    try:
        population.run(evaluate_population, generations)
    finally:
        if owns_evaluator:
            evaluator.close()
    ranked = sorted(best_by_content_key.values(), key=lambda entry: entry[:2])
    candidates = [(genome, score) for _, _, genome, score in ranked]
    best_genome, best_score = candidates[0] if candidates else (None, None)
    return EvolutionResult(
        best_genome=best_genome, best_score=best_score, history=recorder.history, candidates=candidates
    )


def select_on_problems(
    candidates: Sequence,
    evaluator: Optional[RuleEvaluator],
    selection_objective: str = DEFAULT_SELECTION_OBJECTIVE,
    standardization: Optional[FamilyStandardization] = None,
) -> Tuple[object, Dict]:
    """Return the candidate that is best on the evaluator's problems among those valid there, and a record.

    ``candidates`` are ordered best first by the search that produced them. Without an evaluator, or when
    no candidate is valid on its problems, the first candidate is returned.
    """
    if not candidates:
        raise ValueError("no candidate to select from")
    record: Dict = {"candidates": len(candidates), "selected_candidate_index": 0, "selection_values": []}
    if evaluator is None:
        return candidates[0], record
    scores = evaluator.score_many(list(candidates))
    values = [selection_value(score, selection_objective, standardization) for score in scores]
    record["selection_values"] = values
    record["valid_on_selection_problems"] = [bool(score.valid) for score in scores]
    valid_indices = [index for index, score in enumerate(scores) if score.valid]
    if valid_indices:
        record["selected_candidate_index"] = min(valid_indices, key=lambda index: (values[index], index))
    return candidates[record["selected_candidate_index"]], record


# --------------------------------------------------------------------------------------------------
# Comparison on held-out problems
# --------------------------------------------------------------------------------------------------
def _has_missing_value(values: Sequence[float]) -> bool:
    return any(math.isnan(value) for value in values)


def compare_on_held_out(
    rules: Dict[str, object],
    problems: Sequence[EvaluationProblem],
    steps: int,
    candidate_names: Sequence[str] = ("evolved",),
    worker_count: int = 1,
    standardization: Optional[FamilyStandardization] = None,
) -> Dict:
    """Score every named rule on ``problems`` and test each candidate against every other rule (paired).

    The result has three parts.

    ``rules[name]``: complexity and, per family, the mean and median log ratios and the number of problems
    on which the rule diverged; with ``standardization``, also the standardized value over its families.

    ``tests[candidate][group][score field][other rule]``: ``paired_comparison`` of the candidate with that
    rule over the problems of ``group``. A group is one family or, when ``standardization`` covers two or
    more of the families, ``STANDARDIZED_GROUP``: all problems of those families with each log ratio divided
    by its family's scale. ``tests[candidate][group][score field]["summary"]`` holds the largest p-value
    over the other rules that are not candidates and whether the candidate's mean is lower than every one
    of theirs.

    ``per_problem_log_ratios[name][score field]``: the values behind every mean, in the order of
    ``problem_families``; ``families`` lists the families in order of first appearance.
    """
    names = list(rules)
    with RuleEvaluator(problems, steps, worker_count) as evaluator:
        scores = dict(zip(names, evaluator.score_many([rules[name] for name in names])))
    indices_by_family = problem_indices_by_family(problems)
    standardized_families = (
        [family for family in indices_by_family if family in standardization.center]
        if standardization is not None
        else []
    )
    scored_names = [name for name in names if scores[name].per_problem_final_validation_log_ratio]

    rule_table: Dict[str, Dict] = {}
    for name in names:
        score = scores[name]
        row: Dict = {"complexity": rule_complexity(rules[name]), "update_scale": update_scale_of(rules[name])}
        if name not in scored_names:  # the graph could not be evaluated
            row["could_not_be_scored"] = True
            rule_table[name] = row
            continue
        row["diverged_problems"] = score.diverged_problem_count
        row["by_family"] = {}
        for family, problem_indices in indices_by_family.items():
            family_row: Dict = {
                "problems": len(problem_indices),
                "diverged_problems": int(sum(score.per_problem_diverged[index] for index in problem_indices)),
            }
            for field_name in SCORE_FIELDS:
                values = [getattr(score, f"per_problem_{field_name}")[index] for index in problem_indices]
                defined_values = [value for value in values if not math.isnan(value)]
                family_row[f"mean_{field_name}"] = mean_of_defined(values)
                family_row[f"median_{field_name}"] = (
                    float(np.median(defined_values)) if defined_values else float("nan")
                )
            row["by_family"][family] = family_row
        if len(standardized_families) >= 1:
            row["standardized"] = {
                field_name: float(
                    np.mean(
                        [
                            standardization.standardized_family_value(
                                row["by_family"][family][f"mean_{field_name}"], family, field_name
                            )
                            for family in standardized_families
                        ]
                    )
                )
                for field_name in SCORE_FIELDS
            }
        rule_table[name] = row

    # group name -> (problem indices, whether values are divided by the family scale)
    groups: Dict[str, Tuple[List[int], bool]] = {
        family: (problem_indices, False) for family, problem_indices in indices_by_family.items()
    }
    if len(standardized_families) >= 2:
        pooled_indices = [index for family in standardized_families for index in indices_by_family[family]]
        groups[STANDARDIZED_GROUP] = (pooled_indices, True)

    def group_values(name: str, field_name: str, problem_indices: List[int], standardized: bool) -> List[float]:
        if standardized:
            all_values = standardization.standardized_per_problem_values(scores[name], problems, field_name)
        else:
            all_values = getattr(scores[name], f"per_problem_{field_name}")
        return [all_values[index] for index in problem_indices]

    tests: Dict[str, Dict] = {}
    present_candidates = [name for name in candidate_names if name in scored_names]
    for candidate_name in present_candidates:
        tests[candidate_name] = {}
        for group_name, (problem_indices, standardized) in groups.items():
            tests[candidate_name][group_name] = {}
            for field_name in SCORE_FIELDS:
                candidate_values = group_values(candidate_name, field_name, problem_indices, standardized)
                if _has_missing_value(candidate_values):
                    continue
                field_tests: Dict[str, object] = {}
                p_values_against_baselines: List[float] = []
                mean_differences_against_baselines: List[float] = []
                for other_name in scored_names:
                    if other_name == candidate_name:
                        continue
                    other_values = group_values(other_name, field_name, problem_indices, standardized)
                    if _has_missing_value(other_values):
                        continue
                    field_tests[other_name] = paired_comparison(candidate_values, other_values)
                    if other_name not in present_candidates:
                        p_values_against_baselines.append(field_tests[other_name]["wilcoxon_two_sided_p"])
                        mean_differences_against_baselines.append(field_tests[other_name]["mean_difference"])
                field_tests["summary"] = {
                    "baselines": len(p_values_against_baselines),
                    "largest_p_over_baselines": largest_p_value(p_values_against_baselines),
                    "candidate_mean_is_lower_than_every_baseline": bool(mean_differences_against_baselines)
                    and all(difference < 0.0 for difference in mean_differences_against_baselines),
                }
                tests[candidate_name][group_name][field_name] = field_tests
    return {
        "steps": steps,
        "families": list(indices_by_family),
        "problem_families": [problem.family for problem in problems],
        "rules": rule_table,
        "tests": tests,
        "per_problem_log_ratios": {
            name: {field_name: list(getattr(scores[name], f"per_problem_{field_name}")) for field_name in SCORE_FIELDS}
            for name in scored_names
        },
        "per_problem_diverged": {
            name: [bool(flag) for flag in scores[name].per_problem_diverged] for name in scored_names
        },
    }


def add_holm_adjustment(comparisons: Sequence[Dict]) -> int:
    """Add ``holm_adjusted_p`` to every paired test of the given comparisons; return the largest family size.

    One family is the set of rules one candidate is compared with on one group of problems and one score
    field in one comparison. Which comparison is the primary one is fixed before a run
    (``primary_endpoint`` in summary.json); the others are secondary.
    """
    largest_family_size = 0
    for comparison in comparisons:
        for candidate_tests in comparison["tests"].values():
            for group_tests in candidate_tests.values():
                for field_tests in group_tests.values():
                    family = [test for other_name, test in field_tests.items() if other_name != "summary"]
                    adjusted = holm_adjusted_p_values([test["wilcoxon_two_sided_p"] for test in family])
                    for test, adjusted_p_value in zip(family, adjusted):
                        test["holm_adjusted_p"] = adjusted_p_value
                    field_tests["summary"]["holm_family_size"] = len(family)
                    largest_family_size = max(largest_family_size, len(family))
    return largest_family_size


def retune_update_scales(
    rules: Dict[str, object],
    evaluator: RuleEvaluator,
    selection_objective: str = DEFAULT_SELECTION_OBJECTIVE,
) -> Tuple[Dict[str, object], Dict[str, Dict]]:
    """Give every rule the update scale of ``UPDATE_SCALE_FACTORS`` that is best on the evaluator's problems.

    Every rule is treated alike, whichever search produced it. A factor on which the rule is not valid is
    used only when no factor is valid.
    """
    names = list(rules)
    scaled_rules = [
        (name, factor, scale_update(rules[name], factor)) for name in names for factor in UPDATE_SCALE_FACTORS
    ]
    scores = evaluator.score_many([genome for _, _, genome in scaled_rules])
    retuned: Dict[str, object] = {}
    table: Dict[str, Dict] = {}
    for name in names:
        entries = [
            (selection_value(score, selection_objective), factor, genome, score)
            for (entry_name, factor, genome), score in zip(scaled_rules, scores)
            if entry_name == name
        ]
        valid_entries = [entry for entry in entries if entry[3].valid]
        best_value, best_factor, best_genome, _ = min(valid_entries or entries, key=lambda entry: entry[:2])
        retuned[name] = best_genome
        table[name] = {
            "best_update_scale_factor": best_factor,
            "best_factor_is_at_grid_edge": best_factor in (UPDATE_SCALE_FACTORS[0], UPDATE_SCALE_FACTORS[-1]),
            "has_valid_factor": bool(valid_entries),
            "selection_value": best_value,
            "selection_value_by_factor": {str(factor): value for value, factor, _, _ in entries},
        }
    return retuned, table


# --------------------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------------------
def _load_config(config_file: str):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return neat.Config(
            UpdateRuleGenome,
            neat.DefaultReproduction,
            neat.DefaultSpeciesSet,
            neat.DefaultStagnation,
            repository_file(config_file),
        )


def _seed_everything(random_seed: int) -> None:
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)


def _git_state() -> Dict[str, object]:
    """Commit of the working directory and whether it has uncommitted changes; empty outside a git checkout."""
    repository_directory = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repository_directory, capture_output=True, text=True, timeout=10
        )
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=repository_directory,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    if commit.returncode != 0:
        return {}
    return {"commit": commit.stdout.strip(), "has_uncommitted_changes": bool(status.stdout.strip())}


def environment_description() -> Dict[str, object]:
    """Versions of the libraries a result depends on, and the code version."""
    try:
        from importlib.metadata import version

        neat_version = version("neat-python")
    except Exception:  # the package metadata is missing
        neat_version = "unknown"
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "neat_python": neat_version,
        "platform": platform.platform(),
        **_git_state(),
    }


def json_ready(value):
    """Copy of ``value`` that ``json.dump`` writes as standard JSON: NaN and infinities become null."""
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _print_comparison(title: str, comparison: Dict, selection_objective: str, candidate_names: Sequence[str]) -> None:
    selection_field = SCORE_FIELD_BY_SELECTION_OBJECTIVE[selection_objective]
    families = comparison["families"]
    print(f"\n{title}: mean log ratio of {selection_field.replace('_log_ratio', '')} per family (lower is better;")
    print("  in brackets: problems on which the rule diverged)")
    header = f"  {'rule':28s}" + "".join(f" {family[:24]:>26s}" for family in families)
    if any("standardized" in row for row in comparison["rules"].values()):
        header += f" {'standardized':>13s}"
    print(header)

    def sort_key(item):
        row = item[1]
        if "standardized" in row:
            return row["standardized"][selection_field]
        if "by_family" in row:
            return row["by_family"][families[0]][f"mean_{selection_field}"]
        return float("inf")

    for name, row in sorted(comparison["rules"].items(), key=sort_key):
        if "by_family" not in row:
            continue
        line = f"  {name:28s}"
        for family in families:
            family_row = row["by_family"][family]
            line += f" {family_row[f'mean_{selection_field}']:20.4f} ({family_row['diverged_problems']:2d})"
        if "standardized" in row:
            line += f" {row['standardized'][selection_field]:13.3f}"
        print(line)
    for candidate_name in candidate_names:
        for group_name, group_tests in comparison["tests"].get(candidate_name, {}).items():
            if selection_field not in group_tests:
                continue
            field_tests = group_tests[selection_field]
            summary = field_tests["summary"]
            print(
                f"  {candidate_name} on {group_name}: lower mean than every other rule:"
                f" {summary['candidate_mean_is_lower_than_every_baseline']}; largest p over"
                f" {summary['baselines']} other rules {summary['largest_p_over_baselines']:.3g}"
            )
            closest = sorted(
                ((other_name, test) for other_name, test in field_tests.items() if other_name != "summary"),
                key=lambda item: item[1]["mean_difference"],
                reverse=True,
            )[:3]
            for other_name, test in closest:
                lower, upper = test["bootstrap_95_interval"]
                print(
                    f"      against {other_name:26s} difference {test['mean_difference']:+.4f}"
                    f" [{lower:+.4f}, {upper:+.4f}], lower on {test['candidate_better_on_problems']}/{test['problems']},"
                    f" p={test['wilcoxon_two_sided_p']:.3g}, Holm p={test.get('holm_adjusted_p', float('nan')):.3g}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-file", default="neat-config-update-rules")
    parser.add_argument("--generations", type=int, default=40)
    parser.add_argument("--steps", type=int, default=30, help="Training steps per problem during the search.")
    parser.add_argument("--long-horizon-steps", type=int, default=150)
    parser.add_argument(
        "--task-families",
        nargs="+",
        choices=sorted(PROBLEM_FAMILIES),
        default=list(DEFAULT_TRAINING_FAMILIES),
        help="Families used for tuning, search and selection.",
    )
    parser.add_argument(
        "--held-out-families",
        nargs="*",
        choices=sorted(PROBLEM_FAMILIES),
        default=list(DEFAULT_HELD_OUT_FAMILIES),
        help="Families that are only used in the final comparison.",
    )
    parser.add_argument("--meta-train-tasks", type=int, default=8, help="Meta-training problems per family.")
    parser.add_argument(
        "--selection-tasks",
        type=int,
        default=16,
        help="Selection problems per family; 0 selects every rule on the meta-training problems.",
    )
    parser.add_argument("--held-out-tasks", type=int, default=40, help="Held-out problems per family.")
    parser.add_argument("--retuning-tasks", type=int, default=8, help="Retuning problems per held-out family.")
    parser.add_argument("--random-seed", type=int, default=0, help="Default of --task-seed and --search-seed.")
    parser.add_argument("--task-seed", type=int, default=None, help="Seed of the problem sets.")
    parser.add_argument("--search-seed", type=int, default=None, help="Seed of the random search and of evolution.")
    parser.add_argument("--selection-objective", choices=SELECTION_OBJECTIVES, default=DEFAULT_SELECTION_OBJECTIVE)
    parser.add_argument("--search-modes", nargs="*", choices=SEARCH_MODES, default=list(SEARCH_MODES))
    parser.add_argument(
        "--hyperparameter-trials",
        type=int,
        default=None,
        help="Random-search trials per seed rule; default: population size x generations / number of seed rules,"
        " which gives the random search the budget of one evolution. 0 skips the random search.",
    )
    parser.add_argument("--selection-candidates", type=int, default=10, help="Candidates per method for selection.")
    parser.add_argument("--workers", type=int, default=1, help="Worker processes that score rules.")
    parser.add_argument("--output-dir", default="artifacts/update_rules")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    torch.set_num_threads(1)
    task_seed = args.random_seed if args.task_seed is None else args.task_seed
    search_seed = args.random_seed if args.search_seed is None else args.search_seed
    overlapping_families = sorted(set(args.task_families) & set(args.held_out_families))
    if overlapping_families:
        parser.error(f"families cannot be both training and held-out families: {overlapping_families}")
    if not 0 <= task_seed < LARGEST_TASK_SEED:
        parser.error(f"--task-seed must be at least 0 and below {LARGEST_TASK_SEED}, so that the problem sets differ")
    _seed_everything(search_seed)
    os.makedirs(args.output_dir, exist_ok=True)
    run_start = time.perf_counter()
    seconds: Dict[str, float] = {}

    meta_train_problems = make_problem_suite(
        args.task_families, args.meta_train_tasks, META_TRAIN_SEED_BASE + task_seed
    )
    selection_problems = make_problem_suite(args.task_families, args.selection_tasks, SELECTION_SEED_BASE + task_seed)
    all_families = list(args.task_families) + list(args.held_out_families)
    held_out_problems = make_problem_suite(all_families, args.held_out_tasks, HELD_OUT_SEED_BASE + task_seed)

    tuning_config = _load_config(args.config_file)
    population_size = tuning_config.pop_size
    hyperparameter_trials = (
        max(1, population_size * args.generations // len(SEED_RULES))
        if args.hyperparameter_trials is None
        else args.hyperparameter_trials
    )
    # name of a method's rule -> its candidates on the meta-training problems, best first
    candidates_by_rule_name: Dict[str, List] = {}
    evolution_summaries: Dict[str, Dict] = {}
    with RuleEvaluator(meta_train_problems, args.steps, args.workers) as evaluator:
        start = time.perf_counter()
        seed_tuning = tune_seeds(tuning_config.genome_config, evaluator, args.selection_objective)
        seconds["seed_tuning"] = time.perf_counter() - start
        logger.info("tuned %d seeds in %.1fs", len(seed_tuning.tuned_seeds), seconds["seed_tuning"])
        standardization = seed_tuning.standardization
        candidates_by_rule_name.update(seed_tuning.candidates)
        seed_signatures = {structure_signature(seed) for seed in seed_tuning.tuned_seeds.values()}

        hyperparameter_table: Dict[str, Dict] = {}
        if hyperparameter_trials > 0:
            start = time.perf_counter()
            hyperparameter_candidates, hyperparameter_table = tune_seed_hyperparameters(
                tuning_config.genome_config,
                evaluator,
                seed_tuning,
                args.selection_objective,
                hyperparameter_trials,
                random_seed=search_seed,
                candidate_count=args.selection_candidates,
            )
            seconds["hyperparameter_search"] = time.perf_counter() - start
            logger.info(
                "random search: %d trials per seed in %.1fs", hyperparameter_trials, seconds["hyperparameter_search"]
            )
            for name, seed_candidates in hyperparameter_candidates.items():
                candidates_by_rule_name[name + RANDOM_SEARCH_SUFFIX] = seed_candidates

        for search_mode in args.search_modes:
            config = _load_config(args.config_file)
            apply_search_mode(config.genome_config, search_mode)
            _seed_everything(search_seed)
            rules_run_before = evaluator.rules_run
            start = time.perf_counter()
            evolution = evolve(
                config,
                seed_tuning.tuned_seeds,
                meta_train_problems,
                args.steps,
                args.generations,
                args.selection_objective,
                evaluator,
                standardization,
                candidate_count=args.selection_candidates,
            )
            rule_name = RULE_NAME_BY_SEARCH_MODE[search_mode]
            seconds[f"evolution_{rule_name}"] = time.perf_counter() - start
            logger.info(
                "%s: evolved %d generations in %.1fs", search_mode, args.generations, seconds[f"evolution_{rule_name}"]
            )
            if not evolution.candidates:
                logger.warning("%s: no valid rule was found", search_mode)
                continue
            candidates_by_rule_name[rule_name] = [genome for genome, _ in evolution.candidates]
            evolution_summaries[rule_name] = {
                "search_mode": search_mode,
                "genomes_evaluated": config.pop_size * args.generations,
                "distinct_rules_run": evaluator.rules_run - rules_run_before,
                "seconds": seconds[f"evolution_{rule_name}"],
                "history": evolution.history,
            }

    # Selection: the same rule for every method.
    rules: Dict[str, object] = {}
    selection_records: Dict[str, Dict] = {}
    start = time.perf_counter()
    if selection_problems:
        with RuleEvaluator(selection_problems, args.steps, args.workers) as selection_evaluator:
            for rule_name, rule_candidates in candidates_by_rule_name.items():
                rules[rule_name], selection_records[rule_name] = select_on_problems(
                    rule_candidates, selection_evaluator, args.selection_objective, standardization
                )
    else:
        for rule_name, rule_candidates in candidates_by_rule_name.items():
            rules[rule_name], selection_records[rule_name] = select_on_problems(rule_candidates, None)
    seconds["selection"] = time.perf_counter() - start
    for rule_name, evolution_summary in evolution_summaries.items():
        selected_genome = rules[rule_name]
        evolution_summary["rule"] = describe_update_rule(selected_genome)
        evolution_summary["rule_is_structurally_new"] = structure_signature(selected_genome) not in seed_signatures
        evolution_summary["rule_complexity"] = rule_complexity(selected_genome)
        pickle_name = "best_genome.pkl" if rule_name == "evolved" else f"best_genome_{rule_name}.pkl"
        with open(os.path.join(args.output_dir, pickle_name), "wb") as handle:
            pickle.dump(selected_genome, handle)

    candidate_names = [name for name in RULE_NAME_BY_SEARCH_MODE.values() if name in rules]
    start = time.perf_counter()
    comparison = {
        f"held_out_{horizon_steps}_steps": compare_on_held_out(
            rules, held_out_problems, horizon_steps, candidate_names, args.workers, standardization
        )
        for horizon_steps in dict.fromkeys((args.steps, args.long_horizon_steps))
    }
    seconds["held_out_comparison"] = time.perf_counter() - start

    # Held-out families a second time, with an update scale retuned for every rule on that family.
    start = time.perf_counter()
    retuned_comparison: Dict[str, Dict] = {}
    retuning_tables: Dict[str, Dict] = {}
    for family in args.held_out_families:
        retuning_problems = make_problem_suite([family], args.retuning_tasks, RETUNING_SEED_BASE + task_seed)
        if not retuning_problems:
            continue
        with RuleEvaluator(retuning_problems, args.steps, args.workers) as retuning_evaluator:
            retuned_rules, retuning_tables[family] = retune_update_scales(
                rules, retuning_evaluator, args.selection_objective
            )
        family_problems = [problem for problem in held_out_problems if problem.family == family]
        retuned_comparison[family] = {
            f"held_out_{horizon_steps}_steps": compare_on_held_out(
                retuned_rules, family_problems, horizon_steps, candidate_names, args.workers
            )
            for horizon_steps in dict.fromkeys((args.steps, args.long_horizon_steps))
        }
    seconds["retuned_comparison"] = time.perf_counter() - start

    all_comparisons = list(comparison.values()) + [
        horizon_comparison
        for family_comparison in retuned_comparison.values()
        for horizon_comparison in family_comparison.values()
    ]
    largest_holm_family_size = add_holm_adjustment(all_comparisons)
    seconds["total"] = time.perf_counter() - run_start

    # The per-problem values go to their own compressed file; summary.json stays small enough to read.
    per_problem = {
        "as_selected": {
            horizon_name: {
                key: horizon_comparison.pop(key)
                for key in ("problem_families", "per_problem_log_ratios", "per_problem_diverged")
            }
            for horizon_name, horizon_comparison in comparison.items()
        },
        "update_scale_retuned": {
            family: {
                horizon_name: {
                    key: horizon_comparison.pop(key)
                    for key in ("problem_families", "per_problem_log_ratios", "per_problem_diverged")
                }
                for horizon_name, horizon_comparison in family_comparison.items()
            }
            for family, family_comparison in retuned_comparison.items()
        },
    }
    with gzip.open(os.path.join(args.output_dir, "per_problem_log_ratios.json.gz"), "wt") as handle:
        json.dump(json_ready(per_problem), handle, separators=(",", ":"))

    selection_field = SCORE_FIELD_BY_SELECTION_OBJECTIVE[args.selection_objective]
    summary = {
        "arguments": {**vars(args), "task_seed": task_seed, "search_seed": search_seed},
        "hyperparameter_trials_per_seed": hyperparameter_trials,
        "environment": environment_description(),
        "problem_seeds": {
            "meta_train": META_TRAIN_SEED_BASE + task_seed,
            "selection": SELECTION_SEED_BASE + task_seed,
            "held_out": HELD_OUT_SEED_BASE + task_seed,
            "retuning": RETUNING_SEED_BASE + task_seed,
        },
        "primary_endpoint": {
            "candidate": "evolved",
            "comparison": f"held_out_{args.steps}_steps",
            "group": STANDARDIZED_GROUP if len(args.task_families) >= 2 else args.task_families[0],
            "score_field": selection_field,
        },
        "standardization": {"center": standardization.center, "scale": standardization.scale},
        "seed_tuning": seed_tuning.table,
        "hyperparameter_search": hyperparameter_table,
        "evolutions": evolution_summaries,
        "selection": selection_records,
        "rules": {name: describe_update_rule(genome) for name, genome in rules.items()},
        "largest_holm_family_size": largest_holm_family_size,
        "comparison": comparison,
        "update_scale_retuning": retuning_tables,
        "comparison_update_scale_retuned": retuned_comparison,
        "seconds": seconds,
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w") as handle:
        json.dump(json_ready(summary), handle, indent=1)
    with open(os.path.join(args.output_dir, "rules.pkl"), "wb") as handle:
        pickle.dump(rules, handle)

    for rule_name, evolution_summary in evolution_summaries.items():
        print(
            f"\n{rule_name} ({evolution_summary['search_mode']}; structurally new: "
            f"{evolution_summary['rule_is_structurally_new']}; {evolution_summary['distinct_rules_run']} distinct"
            f" rules run of {evolution_summary['genomes_evaluated']} genomes evaluated):"
        )
        print(evolution_summary["rule"])
    for horizon_name, horizon_comparison in comparison.items():
        _print_comparison(horizon_name, horizon_comparison, args.selection_objective, candidate_names)
    for family, family_comparison in retuned_comparison.items():
        for horizon_name, horizon_comparison in family_comparison.items():
            _print_comparison(
                f"{horizon_name}, update scale retuned on {family}",
                horizon_comparison,
                args.selection_objective,
                candidate_names,
            )
    print(f"\ntotal {seconds['total']:.0f}s; results in {args.output_dir}")


if __name__ == "__main__":
    main()
