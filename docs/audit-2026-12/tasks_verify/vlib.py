"""Reviewer's helper library (written independently of the auditor's protolib.py).
Imports from the repository, changes nothing in it."""
from __future__ import annotations

import copy
import math
import random
import warnings
from typing import Callable, Dict, List, Optional, Sequence

import neat
import numpy as np
import torch
from scipy.stats import spearmanr, wilcoxon
from torch.func import functional_call

import evolve_update_rules as eur
from update_rule_graph import UpdateRuleGenome, UpdateRuleOptimizer, build_seed_genomes, scale_learning_rate

torch.set_num_threads(1)
REPO = "/home/user/learning-to-learn"
CAP = eur.LOG_RATIO_CAP
SIGMA = math.pi / 10


def load_config():
    return neat.Config(
        UpdateRuleGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet, neat.DefaultStagnation, REPO + "/neat-config-update-rules"
    )


# ------------------------------------------------------------------------------------------------
# Replay of the generator behind evolve_update_rules.make_problems (data.py + tasks.RegressionTask.random_init)
# ------------------------------------------------------------------------------------------------
def replay_generator(count: int, seed: int) -> List[dict]:
    """Re-draw, with private generators, exactly what make_problems draws from `random` and `np.random`."""
    py = random.Random(seed)
    rs = np.random.RandomState(seed)
    out = []
    for _ in range(count):
        latent = py.randint(1, 10)
        observed = py.randint(1, 10)
        n = py.randint(100, 1000)
        ratio = max(0.5, min(py.random(), 0.7))
        z = rs.uniform(low=-np.pi / 2, high=np.pi / 2, size=(n, latent))
        p_in = rs.randn(latent, observed)
        p_out = rs.randn(latent, 1)
        x = np.sin(np.dot(z, p_in)) + rs.normal(scale=SIGMA, size=(n, observed))
        y = np.tanh(np.dot(z, p_out)) + rs.normal(scale=SIGMA, size=(n, 1))
        cut = int(n * ratio)
        out.append(dict(latent=latent, observed=observed, n=n, ratio=ratio, cut=cut, p_in=p_in, p_out=p_out, x=x, y=y))
    return out


def draw_from_generator(par: dict, n: int, rng: np.random.Generator):
    z = rng.uniform(-np.pi / 2, np.pi / 2, size=(n, par["latent"]))
    x = np.sin(z @ par["p_in"]) + rng.normal(scale=SIGMA, size=(n, par["observed"]))
    y = np.tanh(z @ par["p_out"]) + rng.normal(scale=SIGMA, size=(n, 1))
    return x, y


# ------------------------------------------------------------------------------------------------
# Generic single-vector problem and runner
# ------------------------------------------------------------------------------------------------
class VProblem:
    """A problem over ONE parameter vector theta. forward(theta, x) -> prediction."""

    def __init__(self, forward, theta0, loss, batch, xv, yv, info=None, err=None, family=""):
        self.forward, self.theta0, self.loss, self.batch = forward, theta0, loss, batch
        self.xv, self.yv, self.info, self.err, self.family = xv, yv, (info or {}), err, family


def split_layout(shapes: Sequence[torch.Size]):
    layout, offset = [], 0
    for shape in shapes:
        count = int(np.prod(shape)) if len(shape) else 1
        layout.append((offset, offset + count, tuple(shape)))
        offset += count
    return layout, offset


def module_forward(module: torch.nn.Module, names: Sequence[str], shapes: Sequence[torch.Size]) -> Callable:
    """forward(theta, x) that runs `module` with its parameters taken from slices of theta."""
    layout, _ = split_layout(shapes)

    def forward(theta, x):
        parameters = {name: theta[a:b].view(shape) for name, (a, b, shape) in zip(names, layout)}
        return functional_call(module, parameters, (x,))

    return forward


def mlp_forward(sizes: Sequence[int], activations: Sequence[Optional[Callable]]) -> Callable:
    shapes = []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        shapes += [(fan_out, fan_in), (fan_out,)]
    layout, total = split_layout(shapes)

    def forward(theta, x):
        for layer, activation in enumerate(activations):
            (a, b, shape_w), (c, d, _) = layout[2 * layer], layout[2 * layer + 1]
            x = torch.nn.functional.linear(x, theta[a:b].view(shape_w), theta[c:d])
            if activation is not None:
                x = activation(x)
        return x

    forward.parameter_count = total
    return forward


def mlp_init(sizes: Sequence[int], generator: torch.Generator, gain: float = 1.0) -> torch.Tensor:
    """U(-1/sqrt(fan_in), 1/sqrt(fan_in)) for weights and biases (the distribution nn.Linear uses)."""
    parts = []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        bound = gain / math.sqrt(fan_in)
        parts.append((2 * torch.rand(fan_out * fan_in, generator=generator) - 1) * bound)
        parts.append((2 * torch.rand(fan_out, generator=generator) - 1) * bound)
    return torch.cat(parts)


def run(optimizer: UpdateRuleOptimizer, problem: VProblem, steps: int, validate_every_step: bool = True):
    """The loop of evolve_update_rules.run_rule_on_problem over one vector; returns train[steps], val[steps+1], diverged."""
    optimizer.reset()
    theta = problem.theta0.clone().requires_grad_(True)
    train = np.full(steps, np.nan)
    val = np.full(steps + 1, np.nan)
    err = np.full(steps + 1, np.nan)

    def validate(index, theta):
        with torch.no_grad():
            prediction = problem.forward(theta, problem.xv)
            val[index] = float(problem.loss(prediction, problem.yv))
            if problem.err is not None:
                err[index] = float(problem.err(prediction, problem.yv))

    validate(0, theta)
    previous = torch.zeros(())
    diverged = False
    for step in range(steps):
        x, y = problem.batch(step)
        loss = problem.loss(problem.forward(theta, x), y)
        value = float(loss.detach())
        if not math.isfinite(value):
            diverged = True
            break
        train[step] = value
        (gradient,) = torch.autograd.grad(loss, [theta], allow_unused=True)
        new = optimizer.step(loss.detach(), previous, [("theta", theta.detach())], [gradient])["theta"]
        if not bool(torch.isfinite(new).all()):
            diverged = True
            break
        theta = new.detach().requires_grad_(True)
        previous = loss.detach()
        if validate_every_step or step == steps - 1:
            validate(step + 1, theta)
    return train, val, diverged, err


def clog(value: float, reference: float, floor: float = -CAP) -> float:
    """The repository's _capped_log_ratio, with the lower clip as an argument."""
    if not math.isfinite(value) or value <= 0.0:
        return CAP if not math.isfinite(value) else floor
    return max(floor, min(CAP, math.log(value / reference)))


OBJECTIVES = ("training_area", "final_validation", "validation_area", "best_validation")


def objectives(train, val, diverged, horizon: int, floor: float = -CAP) -> Dict[str, float]:
    tr, va = train[:horizon], val[: horizon + 1]
    if np.isnan(tr).any() or np.isnan(va[-1]):  # the repository returns (cap, cap) when a run diverges within the horizon
        return {key: CAP for key in OBJECTIVES}
    known = va[~np.isnan(va)]
    return {
        "training_area": clog(float(np.mean(tr)), float(tr[0]), floor),
        "final_validation": clog(float(va[-1]), float(va[0]), floor),
        "validation_area": clog(float(np.mean(known[1:])), float(va[0]), floor),
        "best_validation": clog(float(np.min(known)), float(va[0]), floor),
    }


def make_optimizer(genome, config):
    try:
        return UpdateRuleOptimizer(genome, config.genome_config)
    except ValueError:
        return None


# ------------------------------------------------------------------------------------------------
# Rules and statistics
# ------------------------------------------------------------------------------------------------
def two_mutation_children(config, parents: Sequence, count: int, seed: int, mutations: int = 2) -> List:
    state = random.getstate()
    random.seed(seed)
    children = []
    for index in range(count):
        parent = parents[index % len(parents)]
        child = copy.deepcopy(parent)
        child.key = 50_000 + index
        for _ in range(mutations):
            child.mutate(config.genome_config)
        child.parent_name = getattr(parent, "seed_name", "?")
        children.append(child)
    random.setstate(state)
    return children


def rho(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b)[0])


def layout_statistics(matrix: np.ndarray) -> Dict[str, float]:
    """rules x problems: SD of rule means, range, SD of problem means, SD of the interaction residual."""
    rules, problems = matrix.shape
    rule_mean, problem_mean, grand = matrix.mean(1), matrix.mean(0), matrix.mean()
    residual = matrix - rule_mean[:, None] - problem_mean[None, :] + grand
    return dict(
        rule_sd=float(np.std(rule_mean, ddof=1)),
        rule_range=float(np.ptp(rule_mean)),
        problem_sd=float(np.std(problem_mean, ddof=1)),
        residual_sd=float(np.sqrt((residual**2).sum() / ((rules - 1) * (problems - 1)))),
    )


def pairs_separated(matrix: np.ndarray, alpha: float = 0.05):
    hits = total = 0
    for i in range(len(matrix)):
        for j in range(i + 1, len(matrix)):
            total += 1
            d = matrix[i] - matrix[j]
            if not np.any(d != 0):
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if wilcoxon(matrix[i], matrix[j]).pvalue < alpha:
                        hits += 1
            except ValueError:
                pass
    return hits, total
