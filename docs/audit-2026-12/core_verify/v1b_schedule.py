"""core-1 (3) and (4): finer learning-rate grid, hand-written sqrt(step) schedule, effective step-size schedule of
the control rules. Verifier's own implementation."""
import glob
import itertools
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
urg.build_seed_genomes(gc)
with open(f"{VERIFY}/tuned_mine.pkl", "rb") as handle:
    tuned = pickle.load(handle)
meta_train = eur.make_problems(8, random_seed=1_000)
held_out = eur.make_problems(40, random_seed=2_000_000)
default_seeds = urg.build_seed_genomes(make_config().genome_config)

print("A. AdaBelief seed, finer learning-rate factors (meta-train area log ratio, 30 steps)")
row = {}
for factor in (15, 20, 25, 30, 35, 40, 50, 60, 80):
    row[factor] = eur.score_rule(urg.scale_learning_rate(default_seeds["adabelief"], factor), gc, meta_train, 30).training_area_log_ratio
print("   " + "  ".join(f"{factor}: {value:.4f}" for factor, value in row.items()), "| best:", min(row, key=row.get))


def scheduled(centered, learning_rate, power_node="sqrt", key=800, start=8000):
    b = urg._RuleBuilder(gc, key, itertools.count(start))
    direction = urg._adam_direction(b, 0.9, 0.999, 1e-8, centered=centered)
    schedule = b.node([("step", 1.0)], activation=power_node)
    product = b.node([(direction, 1.0), (schedule, 1.0)], aggregation="product")
    b.output("parameter_update", [], learning_rate_inputs=[(product, -learning_rate)])
    return b.finish()


print("B. direction * sqrt(step), tuned over the same ten factors on meta-train")
rules = {"adabelief (tuned seed)": tuned["adabelief"], "adam (tuned seed)": tuned["adam"]}
for label, centered in (("adam * sqrt(step)", False), ("adabelief * sqrt(step)", True)):
    table = {factor: eur.score_rule(scheduled(centered, 0.001 * factor), gc, meta_train, 30).training_area_log_ratio for factor in eur.LEARNING_RATE_FACTORS}
    best = min(table, key=table.get)
    print(f"   {label}: best factor {best}, meta-train area log ratio {table[best]:.4f} (tuned adabelief seed {eur.score_rule(tuned['adabelief'], gc, meta_train, 30).training_area_log_ratio:.4f})")
    rules[f"{label} (factor {best})"] = scheduled(centered, 0.001 * best)
    print("     complexity", urg.rule_complexity(rules[f"{label} (factor {best})"]), "vs seed", urg.rule_complexity(tuned["adabelief" if centered else "adam"]))
controls = {}
for path in sorted(glob.glob(f"{VERIFY}/evolve_weights_only_*.pkl")) + sorted(glob.glob(f"{VERIFY}/evolve_full_*.pkl")):
    with open(path, "rb") as handle:
        data = pickle.load(handle)
    generation_count = max(data["results"])
    controls[path.split("/")[-1].replace("evolve_", "").replace(".pkl", "")] = data["results"][generation_count]["genome"]
for steps in (30, 150):
    scores = {label: eur.score_rule(rule, gc, held_out, steps) for label, rule in rules.items()}
    reference = np.array(scores["adabelief (tuned seed)"].per_problem_training_area_log_ratio)
    print(f"   held-out, {steps} steps:")
    for label, score in scores.items():
        mine = np.array(score.per_problem_training_area_log_ratio)
        extra = ""
        if label != "adabelief (tuned seed)":
            p_value = wilcoxon(mine, reference).pvalue if np.any(mine != reference) else 1.0
            extra = f"  faster than tuned adabelief on {int((mine < reference).sum())}/40 (p={p_value:.3g})"
        print(f"     {label:36s} area={np.exp(score.training_area_log_ratio):.4f} validation={np.exp(score.final_validation_log_ratio):.4f}{extra}")

print("C. effective schedule: sum|update| of a rule / sum|update| of the tuned AdaBelief seed, both fed the gradient")
print("   sequence that tuned AdaBelief produces on a held-out problem (mean over the first 10 held-out problems)")


def gradient_sequence(problem, rule, steps=30):
    optimizer = urg.UpdateRuleOptimizer(rule, gc)
    parameters = {name: value.clone().requires_grad_(True) for name, value in problem.initial_parameters.items()}
    previous = torch.zeros(())
    sequence = []
    for _ in range(steps):
        loss = eur._mean_squared_error(problem, parameters, problem.train_inputs, problem.train_targets)
        names = list(parameters)
        gradients = torch.autograd.grad(loss, [parameters[name] for name in names])
        sequence.append((loss.detach(), previous, [(name, parameters[name].detach()) for name in names], gradients))
        new = optimizer.step(loss.detach(), previous, [(name, parameters[name].detach()) for name in names], gradients)
        parameters = {name: new[name].detach().requires_grad_(True) for name in names}
        previous = loss.detach()
    return sequence


def update_sizes(rule, sequence):
    optimizer = urg.UpdateRuleOptimizer(rule, gc)
    sizes = []
    for loss, previous, named, gradients in sequence:
        new = optimizer.step(loss, previous, named, gradients)
        sizes.append(sum(float((new[name] - value).abs().sum()) for name, value in named))
    return np.array(sizes)


sequences = [gradient_sequence(problem, tuned["adabelief"]) for problem in held_out[:10]]
base = [update_sizes(tuned["adabelief"], sequence) for sequence in sequences]
candidates = {"tuned adam seed": tuned["adam"], "adabelief * sqrt(step), factor 30": scheduled(True, 0.03)}
candidates.update(controls)
show = (1, 2, 3, 5, 10, 15, 20, 30)
print("   " + " " * 36 + "".join(f"{step:>7d}" for step in show) + "   log-log slope over steps 2..30")
for label, rule in candidates.items():
    ratios = np.mean([update_sizes(rule, sequence) / reference for sequence, reference in zip(sequences, base)], axis=0)
    slope = np.polyfit(np.log(np.arange(2, 31)), np.log(ratios[1:30]), 1)[0]
    print(f"   {label:36s}" + "".join(f"{ratios[step - 1]:7.2f}" for step in show) + f"   {slope:5.2f}")
