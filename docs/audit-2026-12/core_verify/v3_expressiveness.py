"""core-3: expressiveness claims, verifier's own constructions."""
import copy
import itertools
import math
import random
import sys

sys.path.insert(0, "/tmp/claude-0/s/053510900313/scratchpad/audit/core_verify")
from vcommon import make_config

import torch

import evolve_update_rules as eur
import update_rule_graph as urg

config = make_config()
gc = config.genome_config
seeds = urg.build_seed_genomes(gc)
UPDATE = urg.OUTPUT_KEY_BY_NAME["parameter_update"]


def builder(key, start):
    return urg._RuleBuilder(gc, key, itertools.count(start))


def quadratic(parameters):
    return sum(((parameter - 0.5) ** 2 * (index + 1)).sum() for index, parameter in enumerate(parameters))


def run_genome(genome, start, steps, record=False):
    optimizer = urg.UpdateRuleOptimizer(genome, gc)
    values = {f"p{i}": value.clone() for i, value in enumerate(start)}
    previous = torch.zeros(())
    for _ in range(steps):
        leaves = {name: value.clone().requires_grad_(True) for name, value in values.items()}
        loss = quadratic(list(leaves.values()))
        gradients = torch.autograd.grad(loss, list(leaves.values()))
        values = optimizer.step(loss.detach(), previous, [(name, leaf.detach()) for name, leaf in leaves.items()], gradients)
        previous = loss.detach()
    return list(values.values())


def run_torch(make, start, steps):
    parameters = [torch.nn.Parameter(value.clone()) for value in start]
    optimizer = make(parameters)
    for _ in range(steps):
        optimizer.zero_grad()
        quadratic(parameters).backward()
        optimizer.step()
    return [parameter.detach() for parameter in parameters]


def worst(a, b):
    return max(float((x.double() - y.double()).abs().max()) for x, y in zip(a, b))


torch.manual_seed(0)
start = [torch.randn(3, 2), torch.randn(4)]

print("1. every activation and aggregation applied to a (2,3) tensor returns shape (2,3) and acts coordinate-wise:")
x = torch.tensor([[0.3, -1.2, 2.0], [0.0, 5.0, -0.1]])
y = x.clone()
y[1, 2] = 7.0  # change one coordinate
ok = True
for name, function in urg.ACTIVATION_FUNCTIONS.items():
    a, b = function(x), function(y)
    ok &= a.shape == x.shape and bool(torch.equal(a.flatten()[:5], b.flatten()[:5]))
for name, function in urg.AGGREGATION_FUNCTIONS.items():
    a, b = function([x, 0.5 * x, x + 1]), function([y, 0.5 * y, y + 1])
    ok &= a.shape == x.shape and bool(torch.equal(a.flatten()[:5], b.flatten()[:5]))
print("  ", ok)

print("2. seeds and mutated children: does changing one gradient coordinate change the update of the others?")
random.seed(8)
cross = tested = 0
parameter = torch.tensor([0.3, -1.2, 2.0, 0.7], dtype=torch.float64)
gradient_a = torch.tensor([0.5, -0.25, 1.5, 0.9], dtype=torch.float64)
gradient_b = gradient_a.clone()
gradient_b[3] = -4.0
for seed in seeds.values():
    for index in range(40):
        child = copy.deepcopy(seed)
        for _ in range(0 if index == 0 else random.randint(1, 5)):
            child.mutate(gc)
        try:
            results = []
            for gradient in (gradient_a, gradient_b):
                optimizer = urg.UpdateRuleOptimizer(child, gc)
                value = parameter
                for _ in range(3):  # three steps so that state is involved
                    value = optimizer.step(torch.tensor(0.8, dtype=torch.float64), torch.tensor(1.1, dtype=torch.float64), [("w", parameter)], [gradient])["w"]
                results.append(value)
        except ValueError:
            continue
        tested += 1
        a, b = results
        cross += not torch.equal(torch.nan_to_num(a[:3], nan=9e99), torch.nan_to_num(b[:3], nan=9e99))
print(f"   {tested} rules: coordinates 0..2 changed in {cross}")

print("3. AMSGrad with the max aggregation (my construction) against torch.optim.Adam(amsgrad=True)")
b = builder(301, 3000)
m = b.node([("state_0", 0.9), ("gradient", 0.1)])
g2 = b.node([("gradient", 1.0)], activation="square")
v = b.node([("state_1", 0.999), (g2, 0.001)])
vmax = b.node([("state_2", 1.0), (v, 1.0)], aggregation="max")
b.output("next_state_0", [(m, 1.0)])
b.output("next_state_1", [(v, 1.0)])
b.output("next_state_2", [(vmax, 1.0)])
m_hat = urg._bias_corrected(b, m, 0.9)
vmax_hat = urg._bias_corrected(b, vmax, 0.999)
root = b.node([(vmax_hat, 1.0)], activation="sqrt")
inverse = b.node([(root, 1.0)], activation="reciprocal", bias=1e-8)
direction = b.node([(m_hat, 1.0), (inverse, 1.0)], aggregation="product")
b.output("parameter_update", [], learning_rate_inputs=[(direction, -0.001)])
amsgrad = b.finish()
# a loss whose gradient shrinks then matters: use the quadratic for 60 steps with lr 1e-3; also a noisy variant
expected = run_torch(lambda p: torch.optim.Adam(p, lr=0.001, betas=(0.9, 0.999), eps=1e-8, amsgrad=True), start, 60)
plain = run_torch(lambda p: torch.optim.Adam(p, lr=0.001, betas=(0.9, 0.999), eps=1e-8), start, 60)
print(f"   60 steps: max|graph - torch amsgrad| = {worst(run_genome(amsgrad, start, 60), expected):.2e}; plain Adam differs from AMSGrad by {worst(plain, expected):.2e}; rule_complexity {urg.rule_complexity(amsgrad)}")

print("4. linear warm-up with a constant node and the min aggregation")
b = builder(302, 3100)
one = b.node([], bias=1.0)
ramp = b.node([("step", 0.1), (one, 1.0)], aggregation="min")
scaled = b.node([("gradient", 1.0), (ramp, 1.0)], aggregation="product")
b.output("parameter_update", [], learning_rate_inputs=[(scaled, -0.1)])
warmup = b.finish()
values = [value.clone() for value in start]
for step in range(1, 26):
    leaves = [value.clone().requires_grad_(True) for value in values]
    gradients = torch.autograd.grad(quadratic(leaves), leaves)
    values = [value - 0.1 * min(0.1 * step, 1.0) * gradient for value, gradient in zip(values, gradients)]
print(f"   25 steps: max|graph - reference| = {worst(run_genome(warmup, start, 25), values):.2e}; formula: {urg.describe_update_rule(warmup)}")

print("5. reductions registered at run time: norm and mean returning 0-dim tensors")
gc.activation_defs.add("norm", lambda value: torch.linalg.vector_norm(value))
gc.activation_defs.add("mean", lambda value: value.mean())
b = builder(303, 3200)
weight_norm = b.node([("parameter", 1.0)], activation="norm")
gradient_norm = b.node([("gradient", 1.0)], activation="norm")
denominator = b.node([(gradient_norm, 1.0), (weight_norm, 0.001)], activation="reciprocal")
decayed = b.node([("gradient", 1.0), ("parameter", 0.001)])
lars_update = b.node([(weight_norm, 0.02), (denominator, 1.0), (decayed, 1.0)], aggregation="product")
b.output("parameter_update", [], learning_rate_inputs=[(lars_update, -1.0)])
lars = b.finish()
values = [value.double().clone() for value in start]
for _ in range(40):  # LARS (You et al. 2017) without momentum: local lr = eta*||w|| / (||g|| + wd*||w||)
    leaves = [value.clone().requires_grad_(True) for value in values]
    gradients = torch.autograd.grad(quadratic(leaves), leaves)
    values = [value - 0.02 * value.norm() / (gradient.norm() + 0.001 * value.norm()) * (gradient + 0.001 * value) for value, gradient in zip(values, gradients)]
print(f"   LARS, 40 steps: max|graph - reference| = {worst(run_genome(lars, start, 40), values):.2e}; rule_complexity {urg.rule_complexity(lars)}")
print("   " + urg.describe_update_rule(lars).replace("\n", "\n   "))

print("6. is Adafactor's factored second moment reachable with 0-dim norm/mean? Two coordinates with the same gradient,")
print("   parameter and history but different rows must get the same update from any rule built from elementwise nodes")
print("   and whole-tensor scalars; Adafactor gives them different updates.")
g = torch.tensor([[1.0, 0.1, 0.1], [1.0, 3.0, 3.0]], dtype=torch.float64)  # g[0,0] == g[1,0], rows differ
p = torch.tensor([[0.5, 0.2, -0.3], [0.5, 1.0, 2.0]], dtype=torch.float64)  # p[0,0] == p[1,0]
row = (g**2 + 1e-30).mean(dim=1, keepdim=True)
column = (g**2 + 1e-30).mean(dim=0, keepdim=True)
factored = row * column / row.mean()
adafactor_update = g / factored.sqrt()
print(f"   Adafactor (first step, factored): update[0,0] = {float(adafactor_update[0, 0]):.4f}, update[1,0] = {float(adafactor_update[1, 0]):.4f}")
options = list(gc.activation_options)
gc.activation_options = options + ["norm", "mean"]
random.seed(21)
different = tested = used_reduction = 0
for seed in seeds.values():
    for _ in range(60):
        child = copy.deepcopy(seed)
        for _ in range(random.randint(1, 5)):
            child.mutate(gc)
        hidden = [key for key in child.nodes if key not in urg.PIN_NAME_BY_KEY]
        for key in random.sample(hidden, k=min(len(hidden), 2)):  # force reductions into the rule
            child.nodes[key].activation = random.choice(["norm", "mean"])
        try:
            optimizer = urg.UpdateRuleOptimizer(child, gc)
            value = p
            for _ in range(3):
                value = optimizer.step(torch.tensor(0.8, dtype=torch.float64), torch.tensor(1.1, dtype=torch.float64), [("w", p)], [g])["w"]
        except ValueError:
            continue
        tested += 1
        used_reduction += any(child.nodes[key].activation in ("norm", "mean") for key in urg.required_node_keys(child))
        update = value - p
        a, b_ = update[0, 0], update[1, 0]
        different += not (bool(a == b_) or (bool(torch.isnan(a)) and bool(torch.isnan(b_))))
gc.activation_options = options
print(f"   {tested} mutated rules with norm/mean available ({used_reduction} use one): update[0,0] != update[1,0] in {different}")

print("7. per-tensor norm cannot give clipping by the global norm: the interpreter visits each tensor separately")
b = builder(304, 3300)
gradient_norm = b.node([("gradient", 1.0)], activation="norm")
inverse_norm = b.node([(gradient_norm, 1.0)], activation="reciprocal")
one = b.node([], bias=1.0)
clip = b.node([(inverse_norm, 0.5), (one, 1.0)], aggregation="min")  # min(1, 0.5/||g||)
clipped = b.node([("gradient", 1.0), (clip, 1.0)], aggregation="product")
b.output("parameter_update", [], learning_rate_inputs=[(clipped, -1.0)])
clip_rule = b.finish()
ga, gb = torch.tensor([3.0, 4.0]), torch.tensor([0.3, 0.4])
out = urg.UpdateRuleOptimizer(clip_rule, gc).step(torch.tensor(1.0), torch.tensor(0.0), [("a", torch.zeros(2)), ("b", torch.zeros(2))], [ga, gb])
total = math.sqrt(float((ga**2).sum() + (gb**2).sum()))
print(f"   per-tensor clip to 0.5: a -> {out['a'].tolist()}, b -> {out['b'].tolist()} (b's norm is 0.5, left unscaled)")
print(f"   torch.nn.utils.clip_grad_norm_ (global norm {total:.3f}) would scale both by {0.5 / total:.4f}: a -> {(-ga * 0.5 / total).tolist()}, b -> {(-gb * 0.5 / total).tolist()}")

print("8. scale of the loss input across problems")
for label, problems in (("meta-train (8)", eur.make_problems(8, random_seed=1_000)), ("held-out (40)", eur.make_problems(40, random_seed=2_000_000))):
    losses = []
    for problem in problems:
        with torch.no_grad():
            losses.append(float(eur._mean_squared_error(problem, problem.initial_parameters, problem.train_inputs, problem.train_targets)))
    print(f"   initial training loss, {label}: min {min(losses):.3g}, max {max(losses):.3g}, max/min {max(losses) / min(losses):.2f}")
print("9. counts: INPUT_NAMES", len(urg.INPUT_NAMES), "| STATE_SLOT_COUNT", urg.STATE_SLOT_COUNT, "| activations", sorted(urg.ACTIVATION_FUNCTIONS), "| aggregations", sorted(urg.AGGREGATION_FUNCTIONS))
