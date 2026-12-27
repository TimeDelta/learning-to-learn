"""Reproduce evaluate_latent_guidance.main() up to the train/test split (--rules 12, seed 0) and cache the ten
training rules with their real fitness targets, so the other verifier scripts train on the README's data."""
import random
import sys

import numpy as np
import torch

from vcommon import elg, genome_to_graph_data, neat
from evolve_update_rules import make_problems, tune_seed_learning_rates
from update_rule_graph import SEED_RULES, UpdateRuleGenome

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
config = neat.Config(UpdateRuleGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet, neat.DefaultStagnation,
                     "/home/user/learning-to-learn/neat-config-update-rules")
problems = make_problems(8, random_seed=0)
tuned_seeds, _ = tune_seed_learning_rates(config.genome_config, problems, 30)
rules, scores = elg.build_scored_rules(config, tuned_seeds, problems, 30, 12, 4)
order = list(range(len(rules)))
random.shuffle(order)
test_size = max(1, len(order) // 5)
train_indices = order[test_size:]
tuned_ids = {id(g): name for name, g in tuned_seeds.items()}
train = []
for index in train_indices:
    genome, score = rules[index], scores[index]
    train.append({"name": tuned_ids.get(id(genome), "mutant"), "genome": genome, "fitness": elg.fitness_dictionary(genome, score), "valid": bool(score.valid)})
order_by_size = sorted(train, key=lambda item: list(SEED_RULES).index(item["name"]) if item["name"] in SEED_RULES else 99)
print("training rules in the script's order:", [item["name"] for item in train])
print("test rules are tuned seeds:", [tuned_ids.get(id(rules[i]), "mutant") for i in order[:test_size]])
for item in order_by_size:
    graph = genome_to_graph_data(item["genome"])
    print("  %-10s nodes %2d edges %2d valid %s fitness %s" % (item["name"], graph.node_types.numel(), graph.edge_index.size(1), item["valid"], [round(v, 4) for v in item["fitness"].values()]))
torch.save({"train": train, "by_seed_order": order_by_size}, sys.argv[1])
