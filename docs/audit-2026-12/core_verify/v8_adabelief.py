"""core-8: which AdaBelief is the seed? Verifier's own references and pipeline variants.

    v8_adabelief.py reference     -> seed against hand-written references on the test quadratic and on a sparse-gradient problem
    v8_adabelief.py pipeline      -> variants tuned on meta-train, scored on held-out (30 and 150 steps)
"""
import itertools
import math
import pickle
import sys

sys.path.insert(0, "/tmp/claude-0/s/053510900313/scratchpad/audit/core_verify")
from vcommon import VERIFY, make_config

import numpy as np
import torch
from scipy.stats import wilcoxon

import evolve_update_rules as eur
import update_rule_graph as urg

config = make_config()
gc = config.genome_config
seeds = urg.build_seed_genomes(gc)


def quadratic(parameters):
    return sum(((parameter - 0.5) ** 2 * (index + 1)).sum() for index, parameter in enumerate(parameters))


def sparse(parameters):  # half of the coordinates of every tensor never get a gradient (exactly zero)
    total = 0.0
    for parameter in parameters:
        flat = parameter.flatten()
        total = total + ((flat[::2] - 0.5) ** 2).sum()
    return total


def run_genome(genome, start, steps, loss_function):
    optimizer = urg.UpdateRuleOptimizer(genome, gc)
    values = {f"p{i}": value.clone() for i, value in enumerate(start)}
    previous = torch.zeros(())
    for _ in range(steps):
        leaves = {name: value.clone().requires_grad_(True) for name, value in values.items()}
        loss = loss_function(list(leaves.values()))
        gradients = torch.autograd.grad(loss, list(leaves.values()))
        values = optimizer.step(loss.detach(), previous, [(name, leaf.detach()) for name, leaf in leaves.items()], gradients)
        previous = loss.detach()
    return list(values.values())


def run_adabelief_reference(start, steps, loss_function, learning_rate, eps_in_s, eps_root, beta1=0.9, beta2=0.999, dtype=torch.float64):
    """Zhuang et al. 2020 Algorithm 2 when eps_in_s == eps_root == epsilon; eps_in_s = 0 drops the '+ epsilon' in s_t."""
    values = [value.to(dtype).clone() for value in start]
    m = [torch.zeros_like(value) for value in values]
    s = [torch.zeros_like(value) for value in values]
    for t in range(1, steps + 1):
        leaves = [value.clone().requires_grad_(True) for value in values]
        gradients = torch.autograd.grad(loss_function(leaves), leaves)
        for i, gradient in enumerate(gradients):
            m[i] = beta1 * m[i] + (1 - beta1) * gradient
            s[i] = beta2 * s[i] + (1 - beta2) * (gradient - m[i]) ** 2 + eps_in_s
            m_hat = m[i] / (1 - beta1**t)
            s_hat = s[i] / (1 - beta2**t)
            values[i] = values[i] - learning_rate * m_hat / (torch.sqrt(s_hat) + eps_root)
    return values


def run_sign_sgd_reference(start, steps, loss_function, learning_rate):
    values = [value.double().clone() for value in start]
    for _ in range(steps):
        leaves = [value.clone().requires_grad_(True) for value in values]
        gradients = torch.autograd.grad(loss_function(leaves), leaves)
        values = [value - learning_rate * torch.sign(gradient) for value, gradient in zip(values, gradients)]
    return values


def run_lion_reference(start, steps, loss_function, learning_rate, beta1=0.9, beta2=0.99):
    """Chen et al. 2023, Lion without weight decay: update = sign(beta1*m + (1-beta1)*g); m = beta2*m + (1-beta2)*g."""
    values = [value.double().clone() for value in start]
    m = [torch.zeros_like(value) for value in values]
    for _ in range(steps):
        leaves = [value.clone().requires_grad_(True) for value in values]
        gradients = torch.autograd.grad(loss_function(leaves), leaves)
        for i, gradient in enumerate(gradients):
            values[i] = values[i] - learning_rate * torch.sign(beta1 * m[i] + (1 - beta1) * gradient)
            m[i] = beta2 * m[i] + (1 - beta2) * gradient
    return values


def compare(actual, expected, start):
    difference = max(float((a.double() - e.double()).abs().max()) for a, e in zip(actual, expected))
    displacement = max(float((e.double() - s.double()).abs().max()) for e, s in zip(expected, start))
    close = all(torch.allclose(e.float(), a.float(), rtol=1e-4, atol=1e-6) for a, e in zip(actual, expected))
    return f"max|diff|={difference:.2e} diff/displacement={difference / displacement:.2e} allclose(rtol=1e-4,atol=1e-6)={close}"


def adabelief_variant(learning_rate, eps_in_s, eps_root, key=700, start=7000):
    """The seed's graph, with an optional bias (epsilon) on the second-moment node."""
    b = urg._RuleBuilder(gc, key, itertools.count(start))
    first = b.node([("state_0", 0.9), ("gradient", 0.1)])
    deviation = b.node([("gradient", 1.0), (first, -1.0)], activation="square")
    second = b.node([("state_1", 0.999), (deviation, 0.001)], bias=eps_in_s)
    b.output("next_state_0", [(first, 1.0)])
    b.output("next_state_1", [(second, 1.0)])
    first_hat = urg._bias_corrected(b, first, 0.9)
    second_hat = urg._bias_corrected(b, second, 0.999)
    root = b.node([(second_hat, 1.0)], activation="sqrt")
    inverse = b.node([(root, 1.0)], activation="reciprocal", bias=eps_root)
    direction = b.node([(first_hat, 1.0), (inverse, 1.0)], aggregation="product")
    b.output("parameter_update", [], learning_rate_inputs=[(direction, -learning_rate)])
    return b.finish()


mode = sys.argv[1]
if mode == "reference":
    torch.manual_seed(0)
    start = [torch.randn(3, 2), torch.randn(4)]
    for loss_name, loss_function in (("test quadratic", quadratic), ("half the coordinates have zero gradient", sparse)):
        for steps in (12, 300):
            seed_result = run_genome(seeds["adabelief"], start, steps, loss_function)
            print(f"{loss_name}, {steps} steps: adabelief seed against")
            for label, eps_in_s in (("no epsilon inside s_t", 0.0), ("Algorithm 2 (epsilon 1e-8 inside s_t)", 1e-8), ("epsilon 1e-16 inside s_t and on the root", None)):
                if eps_in_s is None:
                    expected = run_adabelief_reference(start, steps, loss_function, 0.001, 1e-16, 1e-16)
                else:
                    expected = run_adabelief_reference(start, steps, loss_function, 0.001, eps_in_s, 1e-8)
                print(f"    {label:45s} {compare(seed_result, expected, start)}")
            variant = run_genome(adabelief_variant(0.001, 1e-8, 1e-8), start, steps, loss_function)
            print(f"    my graph variant with bias 1e-8 on s_t vs Algorithm 2: {compare(variant, run_adabelief_reference(start, steps, loss_function, 0.001, 1e-8, 1e-8), start)}")
    for steps in (12, 300):
        print(f"sign_sgd seed vs reference, {steps} steps:", compare(run_genome(seeds["sign_sgd"], start, steps, quadratic), run_sign_sgd_reference(start, steps, quadratic, 0.01), start))
        print(f"lion seed vs reference, {steps} steps:    ", compare(run_genome(seeds["lion"], start, steps, quadratic), run_lion_reference(start, steps, quadratic, 0.0001), start))
    print("steady-state size of the accumulated epsilon on the root: sqrt(1e-8 / (1 - 0.999)) =", math.sqrt(1e-8 / (1 - 0.999)))
else:
    meta_train = eur.make_problems(8, random_seed=1_000)
    held_out = eur.make_problems(40, random_seed=2_000_000)
    with open(f"{VERIFY}/tuned_mine.pkl", "rb") as handle:
        tuned = pickle.load(handle)
    variants = {
        "seed graph rebuilt (no eps in s_t, 1e-8 on root)": (0.0, 1e-8),
        "Algorithm 2: eps 1e-8 in s_t and on root": (1e-8, 1e-8),
        "reference default: eps 1e-16 in s_t and on root": (1e-16, 1e-16),
    }
    rules = {"adabelief seed (tuned)": tuned["adabelief"], "adam seed (tuned)": tuned["adam"]}
    for label, (eps_in_s, eps_root) in variants.items():
        table = {}
        for factor in eur.LEARNING_RATE_FACTORS:
            table[factor] = eur.score_rule(adabelief_variant(0.001 * factor, eps_in_s, eps_root), gc, meta_train, 30).training_area_log_ratio
        best = min(table, key=table.get)
        print(f"{label}: best factor {best} (meta-train area log ratio {table[best]:.4f})")
        rules[label] = adabelief_variant(0.001 * best, eps_in_s, eps_root)
    for steps in (30, 150):
        scores = {label: eur.score_rule(rule, gc, held_out, steps) for label, rule in rules.items()}
        print(f"held-out, {steps} steps, 40 problems:")
        reference = np.array(scores["adabelief seed (tuned)"].per_problem_training_area_log_ratio)
        for label, score in scores.items():
            mine = np.array(score.per_problem_training_area_log_ratio)
            extra = ""
            if label != "adabelief seed (tuned)":
                p_value = wilcoxon(reference, mine).pvalue if np.any(reference != mine) else 1.0
                extra = f"  seed faster on {int((reference < mine).sum())}/40 (p={p_value:.3g})"
            print(f"    {label:52s} area={np.exp(score.training_area_log_ratio):.4f} validation={np.exp(score.final_validation_log_ratio):.4f}{extra}")
