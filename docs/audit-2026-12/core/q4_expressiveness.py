"""Q4: which known optimizers fit the search space, and the smallest extension for those that do not.

Run:  cd /home/user/learning-to-learn && PYTHONDONTWRITEBYTECODE=1 /home/user/.venvs/ltl/bin/python \
        /tmp/claude-0/s/053510900313/scratchpad/audit/core/q4_expressiveness.py
"""
import itertools
import math
import sys

sys.path.insert(0, "/tmp/claude-0/s/053510900313/scratchpad/audit/core")
from common import make_config, max_absolute_difference, run_reference, run_rule, run_torch

import numpy as np
import torch

import evolve_update_rules as eur
import update_rule_graph as urg

config = make_config()
genome_config = config.genome_config
urg.build_seed_genomes(genome_config)
torch.manual_seed(0)
initial_values = [torch.randn(3, 2), torch.randn(4)]


def builder(key):
    return urg._RuleBuilder(genome_config, key, itertools.count(10_000 * key))


print("=== expressible with the current node set ===")
# AMSGrad (Reddi et al. 2018) as torch.optim.Adam(amsgrad=True): uses all three state slots and a max node.
b = builder(1)
m = b.node([("state_0", 0.9), ("gradient", 0.1)])
g2 = b.node([("gradient", 1.0)], activation="square")
v = b.node([("state_1", 0.999), (g2, 0.001)])
v_max = b.node([("state_2", 1.0), (v, 1.0)], aggregation="max")
b.output("next_state_0", [(m, 1.0)])
b.output("next_state_1", [(v, 1.0)])
b.output("next_state_2", [(v_max, 1.0)])
m_hat = urg._bias_corrected(b, m, 0.9)
v_hat = urg._bias_corrected(b, v_max, 0.999)
root = b.node([(v_hat, 1.0)], activation="sqrt")
inverse = b.node([(root, 1.0)], activation="reciprocal", bias=1e-8)
direction = b.node([(m_hat, 1.0), (inverse, 1.0)], aggregation="product")
b.output("parameter_update", [], learning_rate_inputs=[(direction, -0.01)])
amsgrad = b.finish()
expected = run_torch(lambda p: torch.optim.Adam(p, lr=0.01, amsgrad=True), initial_values, 60)
actual = run_rule(amsgrad, genome_config, initial_values, 60)
plain = run_torch(lambda p: torch.optim.Adam(p, lr=0.01), initial_values, 60)
print(f"  AMSGrad, 60 steps: max|graph - torch.optim.Adam(amsgrad=True)| = {max_absolute_difference(expected, actual):.2e}"
      f" (plain Adam differs from AMSGrad by {max_absolute_difference(expected, plain):.2e});"
      f" rule_complexity {urg.rule_complexity(amsgrad)}")

# Linear warm-up: lr * min(step / W, 1)
b = builder(2)
one = b.node([], bias=1.0)
warm = b.node([("step", 1.0 / 10.0), (one, 1.0)], aggregation="min")
scaled = b.node([("gradient", 1.0), (warm, 1.0)], aggregation="product")
b.output("parameter_update", [], learning_rate_inputs=[(scaled, -0.1)])
warmup = b.finish()
expected = run_reference(lambda state, p, g, step: p - 0.1 * min(step / 10.0, 1.0) * g, initial_values, 25)
actual = run_rule(warmup, genome_config, initial_values, 25)
print(f"  SGD with 10-step linear warm-up, 25 steps: max|graph - reference| = {max_absolute_difference(expected, actual):.2e};"
      f" formula: {urg.describe_update_rule(warmup).splitlines()[-1]}")

print("\n=== not expressible: every node is elementwise, so no value can depend on a whole-tensor statistic ===")
# Demonstration: an update produced by any graph is equivariant to permuting the coordinates of one tensor and
# coordinate i of the update depends only on coordinate i of the inputs. LARS/LAMB need ||w|| and ||g||,
# Adafactor needs row and column means.
probe = torch.tensor([1.0, 2.0, 3.0, 4.0])
gradient = torch.tensor([0.5, -1.0, 0.25, 2.0])
import copy
import random

random.seed(0)
seeds = urg.build_seed_genomes(genome_config)
dependent = checked = 0
for seed in seeds.values():
    for _ in range(30):
        child = copy.deepcopy(seed)
        for _ in range(random.randint(0, 6)):
            child.mutate(genome_config)
        optimizer = urg.UpdateRuleOptimizer(child, genome_config)
        base = optimizer.step(torch.tensor(1.0), torch.tensor(1.5), [("w", probe)], [gradient])["w"]
        changed_gradient = gradient.clone()
        changed_gradient[3] = -7.0  # change coordinate 3 only
        optimizer.reset()
        other = optimizer.step(torch.tensor(1.0), torch.tensor(1.5), [("w", probe)], [changed_gradient])["w"]
        checked += 1
        both = torch.stack([base[:3], other[:3]])
        if not torch.equal(torch.nan_to_num(both[0], nan=7.7), torch.nan_to_num(both[1], nan=7.7)):
            dependent += 1
print(f"  {checked} seeds and mutated children: coordinates 0..2 of the update changed when only coordinate 3 of the"
      f" gradient changed in {dependent} (a norm-based rule would change all of them)")

print("\n=== smallest extension: one reduction activation (a 0-dim value already broadcasts in the interpreter) ===")


def norm_activation(value):
    return torch.linalg.vector_norm(value)


genome_config.activation_defs.add("norm", norm_activation)  # runtime only; nothing in the repository is edited
# LARS without momentum (You et al. 2017): w <- w - lr * eta*||w|| / (||g|| + wd*||w||) * (g + wd*w)
eta, weight_decay, learning_rate = 0.02, 1e-3, 1.0
b = builder(3)
norm_w = b.node([("parameter", 1.0)], activation="norm")
norm_g = b.node([("gradient", 1.0)], activation="norm")
inverse = b.node([(norm_g, 1.0), (norm_w, weight_decay)], activation="reciprocal")
decayed = b.node([("gradient", 1.0), ("parameter", weight_decay)])
scaled = b.node([(norm_w, eta), (inverse, 1.0), (decayed, 1.0)], aggregation="product")
b.output("parameter_update", [], learning_rate_inputs=[(scaled, -learning_rate)])
lars = b.finish()


def lars_reference(state, p, g, step):
    local = eta * p.norm() / (g.norm() + weight_decay * p.norm())
    return p - learning_rate * local * (g + weight_decay * p)


expected = run_reference(lars_reference, initial_values, 40)
actual = run_rule(lars, genome_config, initial_values, 40)
print(f"  LARS with a 'norm' activation, 40 steps: max|graph - reference| = {max_absolute_difference(expected, actual):.2e};"
      f" rule_complexity {urg.rule_complexity(lars)}")
print("  " + urg.describe_update_rule(lars).replace("\n", "\n  "))

print("\n=== the scalar input `loss` is not scale-free across the benchmark's problems ===")
meta_train = eur.make_problems(8, random_seed=1_000)
held_out = eur.make_problems(40, random_seed=2_000_000)
for label, problems in (("meta-train (8)", meta_train), ("held-out (40)", held_out)):
    losses = []
    for problem in problems:
        with torch.no_grad():
            losses.append(float(eur._mean_squared_error(problem, problem.initial_parameters, problem.train_inputs,
                                                         problem.train_targets)))
    losses = np.array(losses)
    print(f"  initial training loss, {label}: min {losses.min():.3g}, median {np.median(losses):.3g},"
          f" max {losses.max():.3g}, max/min {losses.max() / losses.min():.3g}")
