"""Scratch library for the task audit: a curve-recording runner that mirrors
evolve_update_rules.run_rule_on_problem, plus prototype task families.

Nothing here is imported by the repository; it only imports from it.
"""
from __future__ import annotations

import math
import random
import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import neat
import numpy as np
import torch
from torch.func import functional_call

import evolve_update_rules as eur
from update_rule_graph import UpdateRuleGenome, UpdateRuleOptimizer, build_seed_genomes, scale_learning_rate

torch.set_num_threads(1)

REPO = "/home/user/learning-to-learn"
LOG_CAP = eur.LOG_RATIO_CAP


def neat_config():
    return neat.Config(
        UpdateRuleGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        REPO + "/neat-config-update-rules",
    )


# ---------------------------------------------------------------------------------------------
# Generic problem + runner
# ---------------------------------------------------------------------------------------------
@dataclass
class Problem:
    """One task instance with one model initialization.

    train_batch(step) returns the (inputs, targets) used for the gradient at that step: the same full
    batch every step (fixed-set regime) or a fresh minibatch (streaming regime).
    """

    model: torch.nn.Module
    initial_parameters: Dict[str, torch.Tensor]
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    train_batch: Callable[[int], Tuple[torch.Tensor, torch.Tensor]]
    validation_inputs: torch.Tensor
    validation_targets: torch.Tensor
    floor: float = 0.0  # known / estimated lowest reachable validation loss (0 when unknown)
    family: str = ""
    info: dict = field(default_factory=dict)
    error_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None  # e.g. 0-1 error


def mse(pred, target):
    return torch.nn.functional.mse_loss(pred, target)


def cross_entropy(pred, target):
    return torch.nn.functional.cross_entropy(pred, target)


def zero_one_error(pred, target):
    return (pred.argmax(dim=-1) != target).float().mean()


def from_repo_problem(p: "eur.EvaluationProblem") -> Problem:
    batch = (p.train_inputs, p.train_targets)
    return Problem(
        model=p.model,
        initial_parameters=p.initial_parameters,
        loss_fn=mse,
        train_batch=lambda step: batch,
        validation_inputs=p.validation_inputs,
        validation_targets=p.validation_targets,
        family="RegressionTask(full batch)",
    )


@dataclass
class Curve:
    train: np.ndarray  # loss on the batch used at step t (before update t), t = 0..steps-1 ; nan after divergence
    val: np.ndarray  # validation loss after t updates, t = 0..steps ; nan after divergence
    diverged: bool
    val_error: Optional[np.ndarray] = None


def run_curve(optimizer: UpdateRuleOptimizer, problem: Problem, steps: int, val_every: int = 1) -> Curve:
    """Same update loop as evolve_update_rules.run_rule_on_problem, recording both curves."""
    optimizer.reset()
    parameters = {name: value.clone().requires_grad_(True) for name, value in problem.initial_parameters.items()}
    names = list(parameters.keys())
    train = np.full(steps, np.nan)
    val = np.full(steps + 1, np.nan)
    val_error = np.full(steps + 1, np.nan) if problem.error_fn is not None else None

    def validation(parameters, index):
        with torch.no_grad():
            prediction = functional_call(problem.model, parameters, (problem.validation_inputs,))
            val[index] = float(problem.loss_fn(prediction, problem.validation_targets))
            if val_error is not None:
                val_error[index] = float(problem.error_fn(prediction, problem.validation_targets))

    validation(parameters, 0)
    previous_loss = torch.zeros(())
    diverged = False
    for step in range(steps):
        inputs, targets = problem.train_batch(step)
        loss = problem.loss_fn(functional_call(problem.model, parameters, (inputs,)), targets)
        loss_value = float(loss.detach())
        if not math.isfinite(loss_value):
            diverged = True
            break
        train[step] = loss_value
        gradients = torch.autograd.grad(loss, [parameters[name] for name in names], allow_unused=True)
        new_values = optimizer.step(
            loss.detach(), previous_loss, [(name, parameters[name].detach()) for name in names], gradients
        )
        if not all(bool(torch.isfinite(value).all()) for value in new_values.values()):
            diverged = True
            break
        parameters = {name: new_values[name].detach().requires_grad_(True) for name in names}
        previous_loss = loss.detach()
        if (step + 1) % val_every == 0 or step + 1 == steps:
            validation(parameters, step + 1)
    return Curve(train, val, diverged, val_error)


def capped_log_ratio(value: float, reference: float) -> float:
    if not math.isfinite(value) or value <= 0.0:
        return LOG_CAP if not math.isfinite(value) else -LOG_CAP
    return max(-LOG_CAP, min(LOG_CAP, math.log(value / reference)))


def objectives_from_curve(curve: Curve, steps: int, floor: float = 0.0) -> Dict[str, float]:
    """Candidate meta-objectives at horizon ``steps`` (all are log ratios to the value before step 1).

    training_area      : log(mean(train[0:steps]) / train[0])            (the repository's objective)
    final_validation   : log(val[steps] / val[0])                        (the repository's objective)
    validation_area    : log(mean(val[1:steps+1]) / val[0])
    best_validation    : log(min(val[0:steps+1]) / val[0])
    With ``floor`` > 0 the same quantities are computed on (loss - floor), the excess over the floor.
    A run that diverges at or before ``steps`` gets the cap on every objective, as the repository does.
    """
    train = curve.train[:steps]
    val = curve.val[: steps + 1]
    if curve.diverged and (np.isnan(train).any() or np.isnan(val[-1])):
        return {key: LOG_CAP for key in ("training_area", "final_validation", "validation_area", "best_validation")}
    known = val[~np.isnan(val)]
    f = floor
    return {
        "training_area": capped_log_ratio(float(np.mean(train)) - f, train[0] - f),
        "final_validation": capped_log_ratio(float(val[-1]) - f, val[0] - f),
        "validation_area": capped_log_ratio(float(np.mean(known[1:])) - f, val[0] - f),
        "best_validation": capped_log_ratio(float(np.min(known)) - f, val[0] - f),
    }


# ---------------------------------------------------------------------------------------------
# Rule sets
# ---------------------------------------------------------------------------------------------
FACTORS = eur.LEARNING_RATE_FACTORS


def seed_genomes(config):
    return build_seed_genomes(config.genome_config)


def mutated_children(config, parents: Sequence, count: int, mutations: int, random_seed: int) -> List:
    """``count`` children, each ``mutations`` calls of mutate() away from a parent (round robin)."""
    import copy

    state = random.getstate()
    random.seed(random_seed)
    children = []
    for index in range(count):
        child = copy.deepcopy(parents[index % len(parents)])
        child.key = 10_000 + index
        for _ in range(mutations):
            child.mutate(config.genome_config)
        child.parent_name = getattr(parents[index % len(parents)], "seed_name", "?")
        children.append(child)
    random.setstate(state)
    return children


def spearman(a, b) -> float:
    from scipy.stats import spearmanr

    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    return float(spearmanr(a, b).statistic)


def variance_components(matrix: np.ndarray) -> Dict[str, float]:
    """Two-way layout rules x problems (one value per cell): SD of rule means, SD of problem means,
    SD of the interaction residual, and the standard error of a paired difference of two rule means."""
    grand = matrix.mean()
    rule_means = matrix.mean(axis=1)
    problem_means = matrix.mean(axis=0)
    residual = matrix - rule_means[:, None] - problem_means[None, :] + grand
    n_rules, n_problems = matrix.shape
    residual_sd = float(np.sqrt((residual**2).sum() / max(1, (n_rules - 1) * (n_problems - 1))))
    return {
        "rule_sd": float(rule_means.std(ddof=1)),
        "rule_range": float(rule_means.max() - rule_means.min()),
        "problem_sd": float(problem_means.std(ddof=1)),
        "residual_sd": residual_sd,
        "paired_se": residual_sd * math.sqrt(2.0 / n_problems),
    }


def separated_pairs(matrix: np.ndarray, alpha: float = 0.05) -> Tuple[int, int]:
    """Number of rule pairs whose paired Wilcoxon test over problems has p < alpha (no correction)."""
    from scipy.stats import wilcoxon

    count = total = 0
    for i in range(matrix.shape[0]):
        for j in range(i + 1, matrix.shape[0]):
            total += 1
            difference = matrix[i] - matrix[j]
            if np.all(difference == 0):
                continue
            try:
                if wilcoxon(matrix[i], matrix[j]).pvalue < alpha:
                    count += 1
            except ValueError:
                pass
    return count, total


# ---------------------------------------------------------------------------------------------
# Flat-parameter models: every rule in update_rule_graph is elementwise, so applying it to one
# concatenated parameter vector gives the same updates as applying it tensor by tensor, with one
# interpreter pass per step instead of one per parameter tensor.
# ---------------------------------------------------------------------------------------------
class FlatMLP(torch.nn.Module):
    """MLP whose weights and biases live in one flat tensor ``theta`` (layer order: weight, bias)."""

    def __init__(self, sizes: Sequence[int], activations: Sequence[Optional[Callable]], theta0: torch.Tensor):
        super().__init__()
        self.sizes = list(sizes)
        self.activations = list(activations)
        self.layout = []
        offset = 0
        for fan_in, fan_out in zip(self.sizes[:-1], self.sizes[1:]):
            self.layout.append((offset, offset + fan_in * fan_out, offset + fan_in * fan_out + fan_out, fan_out, fan_in))
            offset += fan_in * fan_out + fan_out
        assert theta0.numel() == offset, (theta0.numel(), offset)
        self.theta = torch.nn.Parameter(theta0.clone())

    def forward(self, x):
        theta = self.theta
        for (a, b, c, fan_out, fan_in), activation in zip(self.layout, self.activations):
            x = torch.nn.functional.linear(x, theta[a:b].view(fan_out, fan_in), theta[b:c])
            if activation is not None:
                x = activation(x)
        return x


def default_linear_init(sizes: Sequence[int], generator: torch.Generator) -> torch.Tensor:
    """torch.nn.Linear's default initialization, U(-1/sqrt(fan_in), 1/sqrt(fan_in)), as one flat vector."""
    parts = []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        bound = 1.0 / math.sqrt(fan_in)
        parts.append((torch.rand(fan_out * fan_in, generator=generator) * 2 - 1) * bound)
        parts.append((torch.rand(fan_out, generator=generator) * 2 - 1) * bound)
    return torch.cat(parts)


MANY_MINIMA_KEYS = ["fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias", "fc3.weight", "fc3.bias"]


def flat_from_repo_problem(p: "eur.EvaluationProblem") -> Problem:
    """The repository's problem with ManyLossMinimaModel re-expressed over one flat parameter vector."""
    theta0 = torch.cat([p.initial_parameters[key].reshape(-1) for key in MANY_MINIMA_KEYS])
    d = p.train_inputs.shape[-1]
    model = FlatMLP([d, 20, 20, 1], [torch.sin, torch.tanh, None], theta0)
    batch = (p.train_inputs, p.train_targets)
    return Problem(
        model=model,
        initial_parameters={"theta": theta0},
        loss_fn=mse,
        train_batch=lambda step: batch,
        validation_inputs=p.validation_inputs,
        validation_targets=p.validation_targets,
        family="RegressionTask(full batch)",
    )


def score_matrix(config, genomes: Sequence, problems: Sequence[Problem], steps: int, floor: bool = False):
    """Curves of every genome on every problem. Returns list (per genome) of lists (per problem) of Curve,
    with None for a genome whose graph has a cycle."""
    out = []
    for genome in genomes:
        try:
            optimizer = UpdateRuleOptimizer(genome, config.genome_config)
        except ValueError:
            out.append(None)
            continue
        out.append([run_curve(optimizer, problem, steps) for problem in problems])
    return out


def objective_table(curves, problems: Sequence[Problem], steps: int, use_floor: bool = False) -> Dict[str, np.ndarray]:
    """Dict objective -> array [n_genomes, n_problems] at horizon ``steps``."""
    keys = ("training_area", "final_validation", "validation_area", "best_validation")
    table = {key: np.full((len(curves), len(problems)), LOG_CAP) for key in keys}
    for g, per_problem in enumerate(curves):
        if per_problem is None:
            continue
        for i, curve in enumerate(per_problem):
            values = objectives_from_curve(curve, steps, problems[i].floor if use_floor else 0.0)
            for key in keys:
                table[key][g, i] = values[key]
    return table
