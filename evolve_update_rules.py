"""Evolve optimizer update rules (``update_rule_graph.py``) and compare them with tuned seeds on held-out tasks.

    python evolve_update_rules.py --generations 40 --random-seed 0 --output-dir artifacts/update_rules/seed0

What a run does:

1. Draws ``--meta-train-tasks`` regression tasks (``tasks.RegressionTask``) with one model initialization
   each. A rule is scored by training ``models.ManyLossMinimaModel`` on every task for ``--steps`` full-batch
   steps.
2. Tunes the learning rate of every seed rule on those tasks over ``LEARNING_RATE_FACTORS``, by
   ``--selection-objective``, and starts the
   population from the tuned seeds, so that a later gain is a gain over tuned baselines and not a
   learning-rate search the baselines were denied.
3. Evolves with neat-python. Fitness is the Pareto front index (``pareto.nondominated_sort``) over three
   objectives to minimize: final validation loss, area under the training loss curve, and rule complexity.
   Ties within a front are broken by ``--selection-objective`` (default: the training-loss area).
4. Picks the evolved rule that is best on the meta-training tasks by ``--selection-objective`` and compares
   it, on ``--held-out-tasks`` tasks never used in steps 1 to 3, with every tuned seed on both loss
   objectives, at the training horizon and at ``--long-horizon-steps``.

Losses are compared as log ratios to the loss before the first step, so that tasks of different scale
contribute equally; a mean log ratio is the log of a geometric mean.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import pickle
import random
import time
import warnings
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import neat
import numpy as np
import torch
from scipy.stats import wilcoxon
from torch.func import functional_call

from metrics import Metric
from models import ManyLossMinimaModel
from pareto import nondominated_sort
from tasks import RegressionTask
from update_rule_graph import (
    SEED_RULES,
    UpdateRuleGenome,
    UpdateRuleOptimizer,
    build_seed_genomes,
    describe_update_rule,
    rule_complexity,
    scale_learning_rate,
)

logger = logging.getLogger(__name__)

LEARNING_RATE_FACTORS: Tuple[float, ...] = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
INVALID_FITNESS = -1.0e6
# A loss ratio above this counts as divergence and its logarithm is capped here, so that one diverging
# task cannot dominate a mean.
LOG_RATIO_CAP = math.log(1.0e3)


class FinalValidationLoss(Metric):
    name = "Final Validation Loss (mean log ratio)"
    objective = "min"


class TrainingLossArea(Metric):
    name = "Training Loss Area (mean log ratio)"
    objective = "min"


class RuleComplexity(Metric):
    name = "Rule Complexity"
    objective = "min"


OBJECTIVES = (FinalValidationLoss, TrainingLossArea, RuleComplexity)

# What "best" means when a seed's learning rate is tuned, when Pareto ties are broken and when the evolved
# rule is picked. "training_area" (how fast the training loss falls) is the default because on
# tasks.RegressionTask every tuned rule reaches the same validation floor within 30 steps (smoke run of
# 24 December 2026), so final validation loss does not separate rules there.
SELECTION_OBJECTIVES = ("training_area", "final_validation")


def selection_value(score: "RuleScore", selection_objective: str) -> float:
    """Return the quantity to minimize under ``selection_objective``."""
    if selection_objective == "training_area":
        return score.training_area_log_ratio
    if selection_objective == "final_validation":
        return score.final_validation_log_ratio
    raise ValueError(f"unknown selection objective {selection_objective!r}")


@dataclass
class EvaluationProblem:
    """One regression task with one fixed model initialization."""

    train_inputs: torch.Tensor
    train_targets: torch.Tensor
    validation_inputs: torch.Tensor
    validation_targets: torch.Tensor
    initial_parameters: Dict[str, torch.Tensor]
    model: ManyLossMinimaModel


@dataclass
class RuleScore:
    valid: bool
    final_validation_log_ratio: float  # mean over problems
    training_area_log_ratio: float  # mean over problems
    per_problem_final_validation_log_ratio: List[float]
    per_problem_training_area_log_ratio: List[float]


def make_problems(problem_count: int, random_seed: int) -> List[EvaluationProblem]:
    """Draw ``problem_count`` tasks and model initializations from one seed."""
    python_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    problems: List[EvaluationProblem] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(problem_count):
            task = RegressionTask.random_init(silent=True)
            model = ManyLossMinimaModel(task.train_data.inputs.shape[-1])
            problems.append(
                EvaluationProblem(
                    train_inputs=torch.tensor(task.train_data.inputs, dtype=torch.float32),
                    train_targets=torch.tensor(task.train_data.outputs, dtype=torch.float32),
                    validation_inputs=torch.tensor(task.valid_data.inputs, dtype=torch.float32),
                    validation_targets=torch.tensor(task.valid_data.outputs, dtype=torch.float32),
                    initial_parameters={
                        name: parameter.detach().clone() for name, parameter in model.named_parameters()
                    },
                    model=model,
                )
            )
    random.setstate(python_state)
    np.random.set_state(numpy_state)
    torch.random.set_rng_state(torch_state)
    return problems


def _mean_squared_error(problem: EvaluationProblem, parameters, inputs, targets) -> torch.Tensor:
    return torch.nn.functional.mse_loss(functional_call(problem.model, parameters, (inputs,)), targets)


def _capped_log_ratio(value: float, reference: float) -> float:
    if not math.isfinite(value) or value <= 0.0:
        return LOG_RATIO_CAP if not math.isfinite(value) else -LOG_RATIO_CAP
    return max(-LOG_RATIO_CAP, min(LOG_RATIO_CAP, math.log(value / reference)))


def run_rule_on_problem(optimizer: UpdateRuleOptimizer, problem: EvaluationProblem, steps: int) -> Tuple[float, float]:
    """Return (final validation log ratio, training-area log ratio); (cap, cap) when the run diverges."""
    optimizer.reset()
    parameters = {name: value.clone().requires_grad_(True) for name, value in problem.initial_parameters.items()}
    with torch.no_grad():
        initial_validation_loss = float(
            _mean_squared_error(problem, parameters, problem.validation_inputs, problem.validation_targets)
        )
    previous_loss = torch.zeros(())
    training_losses: List[float] = []
    for _ in range(steps):
        loss = _mean_squared_error(problem, parameters, problem.train_inputs, problem.train_targets)
        loss_value = float(loss.detach())
        if not math.isfinite(loss_value):
            return LOG_RATIO_CAP, LOG_RATIO_CAP
        training_losses.append(loss_value)
        names = list(parameters.keys())
        gradients = torch.autograd.grad(loss, [parameters[name] for name in names], allow_unused=True)
        new_values = optimizer.step(
            loss.detach(), previous_loss, [(name, parameters[name].detach()) for name in names], gradients
        )
        if not all(bool(torch.isfinite(value).all()) for value in new_values.values()):
            return LOG_RATIO_CAP, LOG_RATIO_CAP
        parameters = {name: new_values[name].detach().requires_grad_(True) for name in names}
        previous_loss = loss.detach()
    with torch.no_grad():
        final_validation_loss = float(
            _mean_squared_error(problem, parameters, problem.validation_inputs, problem.validation_targets)
        )
    return (
        _capped_log_ratio(final_validation_loss, initial_validation_loss),
        _capped_log_ratio(float(np.mean(training_losses)), training_losses[0]),
    )


def score_rule(genome, genome_config, problems: Sequence[EvaluationProblem], steps: int) -> RuleScore:
    """Score one genome on every problem. A rule is valid when it lowers validation loss on average."""
    try:
        optimizer = UpdateRuleOptimizer(genome, genome_config)
    except ValueError:
        return RuleScore(False, LOG_RATIO_CAP, LOG_RATIO_CAP, [], [])
    final_ratios: List[float] = []
    area_ratios: List[float] = []
    for problem in problems:
        final_ratio, area_ratio = run_rule_on_problem(optimizer, problem, steps)
        final_ratios.append(final_ratio)
        area_ratios.append(area_ratio)
    mean_final = float(np.mean(final_ratios))
    mean_area = float(np.mean(area_ratios))
    return RuleScore(mean_final < 0.0, mean_final, mean_area, final_ratios, area_ratios)


def assign_pareto_fitness(
    genomes: Sequence, scores: Dict[int, RuleScore], selection_objective: str = "training_area"
) -> None:
    """Set ``genome.fitness`` to minus the Pareto front index, with ties broken by the selection objective."""
    objective_values = {}
    for genome in genomes:
        score = scores[genome.key]
        if not score.valid:
            genome.fitness = INVALID_FITNESS
            continue
        objective_values[genome.key] = {
            FinalValidationLoss: score.final_validation_log_ratio,
            TrainingLossArea: score.training_area_log_ratio,
            RuleComplexity: float(rule_complexity(genome)),
        }
    if not objective_values:
        return
    fronts = nondominated_sort(objective_values)
    ranked_by_selection = sorted(objective_values, key=lambda key: selection_value(scores[key], selection_objective))
    selection_rank = {key: rank for rank, key in enumerate(ranked_by_selection)}
    genome_by_key = {genome.key: genome for genome in genomes}
    for front_index, front in enumerate(fronts):
        for key in front:
            tie_break = 1.0 - selection_rank[key] / max(1, len(selection_rank))  # in (0, 1]
            genome_by_key[key].fitness = -float(front_index) + 0.99 * tie_break


def tune_seed_learning_rates(
    genome_config, problems, steps: int, selection_objective: str = "training_area"
) -> Tuple[Dict[str, UpdateRuleGenome], Dict]:
    """Return every seed at its best learning-rate factor on ``problems``, and the tuning table."""
    seeds = build_seed_genomes(genome_config)
    tuned: Dict[str, UpdateRuleGenome] = {}
    table: Dict[str, Dict[str, float]] = {}
    for name, seed in seeds.items():
        results = {}
        for factor in LEARNING_RATE_FACTORS:
            candidate = scale_learning_rate(seed, factor)
            results[factor] = selection_value(
                score_rule(candidate, genome_config, problems, steps), selection_objective
            )
        best_factor = min(results, key=results.get)
        tuned_genome = scale_learning_rate(seed, best_factor)
        tuned_genome.seed_name = name
        tuned[name] = tuned_genome
        table[name] = {
            "default_learning_rate": SEED_RULES[name][1],
            "best_factor": best_factor,
            "selection_value_by_factor": {str(factor): value for factor, value in results.items()},
        }
    return tuned, table


class GenerationRecorder(neat.reporting.BaseReporter):
    """Keeps, per generation, the best validation score and the population's validity and novelty."""

    def __init__(self, seed_signatures: set, selection_objective: str = "training_area"):
        self.history: List[Dict] = []
        self.seed_signatures = seed_signatures
        self.selection_objective = selection_objective
        self.latest_scores: Dict[int, RuleScore] = {}

    def record(self, generation: int, genomes: Sequence, scores: Dict[int, RuleScore]) -> None:
        valid = [genome for genome in genomes if scores[genome.key].valid]
        best = (
            min(valid, key=lambda genome: selection_value(scores[genome.key], self.selection_objective))
            if valid
            else None
        )
        self.history.append(
            {
                "generation": generation,
                "population": len(genomes),
                "valid": len(valid),
                "structurally_new": sum(
                    1 for genome in valid if structure_signature(genome) not in self.seed_signatures
                ),
                "best_selection_value": (
                    selection_value(scores[best.key], self.selection_objective) if best is not None else None
                ),
                "best_final_validation_log_ratio": (
                    scores[best.key].final_validation_log_ratio if best is not None else None
                ),
                "best_training_area_log_ratio": (
                    scores[best.key].training_area_log_ratio if best is not None else None
                ),
                "best_complexity": rule_complexity(best) if best is not None else None,
            }
        )


def structure_signature(genome) -> Tuple:
    """Topology and node functions of the part of the graph that reaches an output, ignoring weights."""
    from update_rule_graph import required_node_keys

    required = required_node_keys(genome)
    nodes = tuple(sorted((key, genome.nodes[key].activation, genome.nodes[key].aggregation) for key in required))
    edges = tuple(
        sorted(key for key, connection in genome.connections.items() if connection.enabled and key[1] in required)
    )
    return nodes, edges


def evolve(config, tuned_seeds, problems, steps: int, generations: int, selection_objective: str = "training_area"):
    population = neat.Population(config)
    next_key = max(population.population) + 1
    initial_population = {}
    seed_list = list(tuned_seeds.values())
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

    recorder = GenerationRecorder({structure_signature(seed) for seed in seed_list}, selection_objective)
    best_so_far = {"genome": None, "score": None}

    def evaluate_population(genome_pairs, neat_config):
        genomes = [genome for _, genome in genome_pairs]
        scores = {genome.key: score_rule(genome, neat_config.genome_config, problems, steps) for genome in genomes}
        assign_pareto_fitness(genomes, scores, selection_objective)
        recorder.record(population.generation, genomes, scores)
        for genome in genomes:
            score = scores[genome.key]
            if score.valid and (
                best_so_far["score"] is None
                or selection_value(score, selection_objective)
                < selection_value(best_so_far["score"], selection_objective)
            ):
                best_so_far["genome"] = copy.deepcopy(genome)
                best_so_far["score"] = score
        latest = recorder.history[-1]
        logger.info(
            "generation %d: valid %d/%d, structurally new %d, best %s log ratio %s (complexity %s)",
            latest["generation"],
            latest["valid"],
            latest["population"],
            latest["structurally_new"],
            selection_objective,
            f"{latest['best_selection_value']:.4f}" if latest["best_selection_value"] is not None else "none",
            latest["best_complexity"],
        )

    population.run(evaluate_population, generations)
    return best_so_far["genome"], best_so_far["score"], recorder.history


def compare_on_held_out(genome_config, rules: Dict[str, object], problems, steps: int) -> Dict:
    """Score every named rule on ``problems`` and test the evolved rule against each seed (paired)."""
    scores = {name: score_rule(genome, genome_config, problems, steps) for name, genome in rules.items()}
    result = {
        name: {
            "mean_final_validation_log_ratio": score.final_validation_log_ratio,
            "geometric_mean_final_validation_ratio": math.exp(score.final_validation_log_ratio),
            "mean_training_area_log_ratio": score.training_area_log_ratio,
            "geometric_mean_training_area_ratio": math.exp(score.training_area_log_ratio),
            "complexity": rule_complexity(rules[name]),
        }
        for name, score in scores.items()
    }
    if "evolved" in scores:
        for objective_name, attribute in (
            ("training_area", "per_problem_training_area_log_ratio"),
            ("final_validation", "per_problem_final_validation_log_ratio"),
        ):
            evolved = np.array(getattr(scores["evolved"], attribute))
            for name, score in scores.items():
                if name == "evolved":
                    continue
                seed_values = np.array(getattr(score, attribute))
                difference = evolved - seed_values
                try:
                    p_value = float(wilcoxon(evolved, seed_values).pvalue) if np.any(difference != 0) else 1.0
                except ValueError:
                    p_value = 1.0
                result[name][objective_name] = {
                    "evolved_minus_this_mean_log_ratio": float(difference.mean()),
                    "evolved_better_on_problems": int((difference < 0).sum()),
                    "problems": int(len(difference)),
                    "wilcoxon_two_sided_p": p_value,
                }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-file", default="neat-config-update-rules")
    parser.add_argument("--generations", type=int, default=40)
    parser.add_argument("--steps", type=int, default=30, help="Training steps per task during evolution.")
    parser.add_argument("--long-horizon-steps", type=int, default=150)
    parser.add_argument("--meta-train-tasks", type=int, default=8)
    parser.add_argument("--held-out-tasks", type=int, default=40)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--selection-objective", choices=SELECTION_OBJECTIVES, default="training_area")
    parser.add_argument("--output-dir", default="artifacts/update_rules")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    torch.set_num_threads(1)
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    os.makedirs(args.output_dir, exist_ok=True)

    config = neat.Config(
        UpdateRuleGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        args.config_file,
    )
    # Disjoint seeds: meta-training problems, held-out problems.
    meta_train_problems = make_problems(args.meta_train_tasks, random_seed=1_000 + args.random_seed)
    held_out_problems = make_problems(args.held_out_tasks, random_seed=2_000_000 + args.random_seed)

    start = time.perf_counter()
    tuned_seeds, tuning_table = tune_seed_learning_rates(
        config.genome_config, meta_train_problems, args.steps, args.selection_objective
    )
    logger.info("tuned %d seeds in %.1fs", len(tuned_seeds), time.perf_counter() - start)

    start = time.perf_counter()
    best_genome, best_score, history = evolve(
        config, tuned_seeds, meta_train_problems, args.steps, args.generations, args.selection_objective
    )
    logger.info("evolved %d generations in %.1fs", args.generations, time.perf_counter() - start)

    rules = dict(tuned_seeds)
    rules["evolved"] = best_genome
    comparison = {
        f"held_out_{args.steps}_steps": compare_on_held_out(config.genome_config, rules, held_out_problems, args.steps),
        f"held_out_{args.long_horizon_steps}_steps": compare_on_held_out(
            config.genome_config, rules, held_out_problems, args.long_horizon_steps
        ),
    }
    seed_signatures = {structure_signature(seed) for seed in tuned_seeds.values()}
    summary = {
        "arguments": vars(args),
        "evolved_rule": describe_update_rule(best_genome),
        "evolved_rule_is_structurally_new": structure_signature(best_genome) not in seed_signatures,
        "evolved_rule_complexity": rule_complexity(best_genome),
        "evolved_meta_train_final_validation_log_ratio": best_score.final_validation_log_ratio,
        "evolved_meta_train_training_area_log_ratio": best_score.training_area_log_ratio,
        "seed_rules": {name: describe_update_rule(genome) for name, genome in tuned_seeds.items()},
        "seed_tuning": tuning_table,
        "history": history,
        "comparison": comparison,
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
    with open(os.path.join(args.output_dir, "best_genome.pkl"), "wb") as handle:
        pickle.dump(best_genome, handle)

    print("\nEvolved rule (structurally new: %s):" % summary["evolved_rule_is_structurally_new"])
    print(summary["evolved_rule"])
    for horizon_name, table in comparison.items():
        print(
            f"\n{horizon_name}: geometric means of (mean training loss / initial training loss) and of "
            "(final validation loss / initial validation loss)"
        )
        for name, row in sorted(table.items(), key=lambda item: item[1]["mean_training_area_log_ratio"]):
            extra = ""
            if "training_area" in row:
                area, final = row["training_area"], row["final_validation"]
                extra = (
                    f"  evolved faster on {area['evolved_better_on_problems']}/{area['problems']}"
                    f" (p={area['wilcoxon_two_sided_p']:.3g}),"
                    f" lower validation on {final['evolved_better_on_problems']}/{final['problems']}"
                    f" (p={final['wilcoxon_two_sided_p']:.3g})"
                )
            print(
                f"  {name:10s} area={row['geometric_mean_training_area_ratio']:.4f}"
                f" validation={row['geometric_mean_final_validation_ratio']:.4f}"
                f" complexity={row['complexity']:2d}{extra}"
            )


if __name__ == "__main__":
    main()
