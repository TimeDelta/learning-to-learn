"""Check which seed-0 weights-only rule the core-1 verifier changed: score the 5- and 10-generation seed-0 rules
on the 40 held-out problems of run 0 at 30 steps, as they are and with the weight of the connection into
next_state_1 set back to 1. Runs on the code of commit 57d8c65, extracted next to this script."""

import copy
import os
import pickle
import sys
import warnings

CODE_DIRECTORY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "code_57d8c65")
sys.path.insert(0, CODE_DIRECTORY)

import math  # noqa: E402

import neat  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)

import evolve_update_rules as eur  # noqa: E402
import update_rule_graph as urg  # noqa: E402

VERIFIER_DIRECTORY = "/tmp/claude-0/s/053510900313/scratchpad/audit/core_verify"
AUDITOR_DIRECTORY = "/tmp/claude-0/s/053510900313/scratchpad/audit/core"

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
held_out_problems = eur.make_problems(40, random_seed=2_000_000)


def held_out_area_ratio(genome) -> float:
    score = eur.score_rule(genome, genome_config, held_out_problems, 30)
    return math.exp(score.training_area_log_ratio)


def with_next_state_1_weight_one(genome):
    changed = copy.deepcopy(genome)
    output_key = urg.OUTPUT_KEY_BY_NAME["next_state_1"]
    into_output = [key for key, gene in changed.connections.items() if gene.enabled and key[1] == output_key]
    for key in into_output:
        print(f"      connection {key} into next_state_1: weight {changed.connections[key].weight:.4f} -> 1")
        changed.connections[key].weight = 1.0
    return changed


with open(os.path.join(VERIFIER_DIRECTORY, "evolve_weights_only_g10_s0.pkl"), "rb") as handle:
    verifier_run = pickle.load(handle)
print("verifier pickle keys:", list(verifier_run.keys()))
print("verifier results keys:", list(verifier_run["results"].keys()))

rules = {f"verifier, weights-only seed 0, after {generation} generations": verifier_run["results"][generation]["genome"]
         for generation in sorted(verifier_run["results"])}
for file_name in ("dynamics_weights_only_g5_s0.pkl", "dynamics_weights_only_g10_s0.pkl"):
    with open(os.path.join(AUDITOR_DIRECTORY, file_name), "rb") as handle:
        rules[f"auditor, {file_name}"] = pickle.load(handle)["best"]

for name, genome in rules.items():
    print(name)
    print(f"   held-out training area at 30 steps, as it is: {held_out_area_ratio(genome):.4f}")
    print(f"   with next_state_1 weight set to 1: {held_out_area_ratio(with_next_state_1_weight_one(genome)):.4f}")
