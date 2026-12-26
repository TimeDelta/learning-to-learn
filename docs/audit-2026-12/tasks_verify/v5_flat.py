"""Finding tasks-6: is a single concatenated parameter vector equivalent to the per-tensor loop, and how much faster?
Run with cwd=/home/user/learning-to-learn, PYTHONPATH=/home/user/learning-to-learn:/tmp/.../tasks_verify"""
import math
import sys
import time
import warnings

warnings.simplefilter("ignore")
import numpy as np
import torch

import evolve_update_rules as eur
import vlib
from update_rule_graph import ACTIVATION_FUNCTIONS, AGGREGATION_FUNCTIONS, UpdateRuleOptimizer, scale_learning_rate

torch.set_num_threads(1)
config = vlib.load_config()
seeds = vlib.build_seed_genomes(config.genome_config)
problems = eur.make_problems(8, 1000)
STEPS = 30


# Variant A: the model evaluated from slices of one vector (my own wrapper around the repository's model)
def as_vector_problem(p):
    names = list(p.initial_parameters.keys())
    shapes = [p.initial_parameters[n].shape for n in names]
    theta0 = torch.cat([p.initial_parameters[n].reshape(-1) for n in names])
    forward = vlib.module_forward(p.model, names, shapes)
    batch = (p.train_inputs, p.train_targets)
    return vlib.VProblem(forward, theta0, torch.nn.functional.mse_loss, lambda step: batch, p.validation_inputs, p.validation_targets)


vector_problems = [as_vector_problem(p) for p in problems]


# Variant B: the repository's loop with parameters and gradients concatenated around optimizer.step
def run_concat(optimizer, problem, steps):
    optimizer.reset()
    parameters = {name: value.clone().requires_grad_(True) for name, value in problem.initial_parameters.items()}
    names = list(parameters.keys())
    sizes = [parameters[n].numel() for n in names]
    shapes = [parameters[n].shape for n in names]
    with torch.no_grad():
        initial = float(eur._mean_squared_error(problem, parameters, problem.validation_inputs, problem.validation_targets))
    previous = torch.zeros(())
    losses = []
    for _ in range(steps):
        loss = eur._mean_squared_error(problem, parameters, problem.train_inputs, problem.train_targets)
        value = float(loss.detach())
        if not math.isfinite(value):
            return eur.LOG_RATIO_CAP, eur.LOG_RATIO_CAP
        losses.append(value)
        gradients = torch.autograd.grad(loss, [parameters[n] for n in names], allow_unused=True)
        flat_p = torch.cat([parameters[n].detach().reshape(-1) for n in names])
        flat_g = torch.cat([(g if g is not None else torch.zeros_like(parameters[n])).reshape(-1) for g, n in zip(gradients, names)])
        new = optimizer.step(loss.detach(), previous, [("all", flat_p)], [flat_g])["all"]
        if not bool(torch.isfinite(new).all()):
            return eur.LOG_RATIO_CAP, eur.LOG_RATIO_CAP
        parameters = {n: piece.view(shape).requires_grad_(True) for n, piece, shape in zip(names, torch.split(new, sizes), shapes)}
        previous = loss.detach()
    with torch.no_grad():
        final = float(eur._mean_squared_error(problem, parameters, problem.validation_inputs, problem.validation_targets))
    return eur._capped_log_ratio(final, initial), eur._capped_log_ratio(float(np.mean(losses)), losses[0])


rules = [(name, genome) for name, genome in seeds.items()]
rules += [(name + " x10", scale_learning_rate(genome, 10.0)) for name, genome in seeds.items()]
children = vlib.two_mutation_children(config, list(seeds.values()), 40, seed=20261225, mutations=3)
rules += [("child%d(%s)" % (i, c.parent_name), c) for i, c in enumerate(children)]

# which activations do the children apply (to see whether transcendental functions on tensors are exercised)
used = {}
for name, genome in rules:
    optimizer = vlib.make_optimizer(genome, config)
    if optimizer is None:
        continue
    for node_key in optimizer.required:
        used[genome.nodes[node_key].activation] = used.get(genome.nodes[node_key].activation, 0) + 1
print("activations among required nodes of the rule set:", dict(sorted(used.items())))

worst_a = worst_b = 0.0
t_repo = t_a = t_b = 0.0
c_repo = c_a = c_b = 0.0
checked = 0
nonidentical = []
for name, genome in rules:
    optimizer = vlib.make_optimizer(genome, config)
    if optimizer is None:
        continue
    w, c = time.perf_counter(), time.process_time()
    reference = [eur.run_rule_on_problem(optimizer, p, STEPS) for p in problems]
    t_repo += time.perf_counter() - w
    c_repo += time.process_time() - c

    w, c = time.perf_counter(), time.process_time()
    variant_a = []
    for vp in vector_problems:
        train, val, diverged, _ = vlib.run(optimizer, vp, STEPS, validate_every_step=False)
        o = vlib.objectives(train, val, diverged, STEPS)
        variant_a.append((o["final_validation"], o["training_area"]))
    t_a += time.perf_counter() - w
    c_a += time.process_time() - c

    w, c = time.perf_counter(), time.process_time()
    variant_b = [run_concat(optimizer, p, STEPS) for p in problems]
    t_b += time.perf_counter() - w
    c_b += time.process_time() - c

    da = max(max(abs(x[0] - y[0]), abs(x[1] - y[1])) for x, y in zip(reference, variant_a))
    db = max(max(abs(x[0] - y[0]), abs(x[1] - y[1])) for x, y in zip(reference, variant_b))
    worst_a, worst_b = max(worst_a, da), max(worst_b, db)
    checked += 1
    if da > 0 or db > 0:
        nonidentical.append((name, da, db))
print("rules checked: %d ; largest |difference| of either objective: vector model %.3e, concatenate-around-step %.3e" % (checked, worst_a, worst_b))
print("rules with a non-zero difference:", nonidentical[:12], "... total", len(nonidentical))
print(
    "seconds per rule evaluation (8 problems x %d steps), mean over %d rules: wall  repository %.3f | vector model %.3f | concatenate %.3f"
    % (STEPS, checked, t_repo / checked, t_a / checked, t_b / checked)
)
print(
    "                                                                      CPU   repository %.3f | vector model %.3f | concatenate %.3f ; ratio repo/vector %.2f, repo/concat %.2f"
    % (c_repo / checked, c_a / checked, c_b / checked, c_repo / c_a, c_repo / c_b)
)

# per-seed cost with the repository loop and with the vector model (CPU seconds, best of 3)
print("per-seed CPU seconds per rule evaluation (best of 3):")
for name in ("sgd", "momentum", "lion", "adabelief", "adam"):
    optimizer = UpdateRuleOptimizer(seeds[name], config.genome_config)
    best_repo = best_vec = 1e9
    for _ in range(3):
        c = time.process_time()
        for p in problems:
            eur.run_rule_on_problem(optimizer, p, STEPS)
        best_repo = min(best_repo, time.process_time() - c)
        c = time.process_time()
        for vp in vector_problems:
            vlib.run(optimizer, vp, STEPS, validate_every_step=False)
        best_vec = min(best_vec, time.process_time() - c)
    print("   %-10s repository %.3f (%.2f ms/step) | vector %.3f (%.2f ms/step) | ratio %.2f" % (name, best_repo, 1000 * best_repo / 240, best_vec, 1000 * best_vec / 240, best_repo / best_vec))

# cost of forward+backward alone (no rule), per step
c = time.process_time()
for p in problems:
    parameters = {n: v.clone().requires_grad_(True) for n, v in p.initial_parameters.items()}
    for _ in range(STEPS):
        loss = eur._mean_squared_error(p, parameters, p.train_inputs, p.train_targets)
        torch.autograd.grad(loss, list(parameters.values()))
print("forward + backward only: %.2f ms/step" % (1000 * (time.process_time() - c) / 240))
