"""Effective step-size schedule of the 10-generation seed-0 weights-only rule, as it is and with the weight of its
connection into next_state_1 set to 1: the L1 norm of its update divided by that of tuned AdaBelief, both fed the
gradients of tuned AdaBelief's own run, mean over the first 10 held-out problems of run 0, and the log-log slope
over steps 2 to 30. The method is that of the verifier's v1b_schedule.py, section C. Runs on the code of commit
57d8c65, extracted next to this script."""

import copy
import os
import pickle
import sys

CODE_DIRECTORY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "code_57d8c65")
sys.path.insert(0, CODE_DIRECTORY)

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)

import warnings  # noqa: E402

import neat  # noqa: E402

import evolve_update_rules as eur  # noqa: E402
import update_rule_graph as urg  # noqa: E402

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    config = neat.Config(
        urg.UpdateRuleGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        os.path.join(CODE_DIRECTORY, "neat-config-update-rules"),
    )
genome_config = config.genome_config


def with_next_state_1_weight_one(genome):
    output_key = urg.OUTPUT_KEY_BY_NAME["next_state_1"]
    for key, gene in genome.connections.items():
        if gene.enabled and key[1] == output_key:
            print(f"connection {key} into next_state_1: weight {gene.weight:.4f} -> 1")
            gene.weight = 1.0
    return genome


VERIFIER_DIRECTORY = "/tmp/claude-0/s/053510900313/scratchpad/audit/core_verify"
with open(os.path.join(VERIFIER_DIRECTORY, "tuned_mine.pkl"), "rb") as handle:
    tuned_seed_rules = pickle.load(handle)
with open(os.path.join(VERIFIER_DIRECTORY, "evolve_weights_only_g10_s0.pkl"), "rb") as handle:
    rule_after_10_generations = pickle.load(handle)["results"][10]["genome"]
held_out_problems = eur.make_problems(40, random_seed=2_000_000)


def gradient_sequence(problem, rule, steps=30):
    optimizer = urg.UpdateRuleOptimizer(rule, genome_config)
    parameters = {name: value.clone().requires_grad_(True) for name, value in problem.initial_parameters.items()}
    previous_loss = torch.zeros(())
    sequence = []
    for _ in range(steps):
        loss = eur._mean_squared_error(problem, parameters, problem.train_inputs, problem.train_targets)
        names = list(parameters)
        gradients = torch.autograd.grad(loss, [parameters[name] for name in names])
        named_parameters = [(name, parameters[name].detach()) for name in names]
        sequence.append((loss.detach(), previous_loss, named_parameters, gradients))
        new_values = optimizer.step(loss.detach(), previous_loss, named_parameters, gradients)
        parameters = {name: new_values[name].detach().requires_grad_(True) for name in names}
        previous_loss = loss.detach()
    return sequence


def update_norms(rule, sequence):
    optimizer = urg.UpdateRuleOptimizer(rule, genome_config)
    norms = []
    for loss, previous_loss, named_parameters, gradients in sequence:
        new_values = optimizer.step(loss, previous_loss, named_parameters, gradients)
        norms.append(sum(float((new_values[name] - value).abs().sum()) for name, value in named_parameters))
    return np.array(norms)


sequences = [gradient_sequence(problem, tuned_seed_rules["adabelief"]) for problem in held_out_problems[:10]]
reference_norms = [update_norms(tuned_seed_rules["adabelief"], sequence) for sequence in sequences]
shown_steps = (1, 2, 3, 5, 10, 15, 20, 30)
print(" " * 44 + "".join(f"{step:>7d}" for step in shown_steps) + "   log-log slope over steps 2..30")
for label, rule in (
    ("10-generation seed-0 rule, as it is", rule_after_10_generations),
    ("same rule, next_state_1 weight set to 1", with_next_state_1_weight_one(copy.deepcopy(rule_after_10_generations))),
):
    ratios = np.mean([update_norms(rule, sequence) / reference for sequence, reference in zip(sequences, reference_norms)],
                     axis=0)
    slope = np.polyfit(np.log(np.arange(2, 31)), np.log(ratios[1:30]), 1)[0]
    print(f"{label:44s}" + "".join(f"{ratios[step - 1]:7.2f}" for step in shown_steps) + f"   {slope:5.2f}")
