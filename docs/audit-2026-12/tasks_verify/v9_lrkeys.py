"""Does an evolved genome keep the attribute that scale_learning_rate needs (tasks-5 proposal (d), tasks-4 item 8)?"""
import copy
import random
import warnings

warnings.simplefilter("ignore")
import torch

import vlib
from update_rule_graph import UpdateRuleGenome, build_seed_genomes, scale_learning_rate

torch.set_num_threads(1)
config = vlib.load_config()
seeds = build_seed_genomes(config.genome_config)
random.seed(11)
p1, p2 = copy.deepcopy(seeds["adam"]), copy.deepcopy(seeds["adam"])
p1.fitness, p2.fitness = 1.0, 0.5
child = UpdateRuleGenome(999_001)
child.configure_crossover(p1, p2, config.genome_config)
print("seed 'adam' has learning_rate_connection_keys:", hasattr(seeds["adam"], "learning_rate_connection_keys"), getattr(seeds["adam"], "learning_rate_connection_keys", None))
print("crossover child (as neat.DefaultReproduction.reproduce builds it) has the attribute:", hasattr(child, "learning_rate_connection_keys"))
scaled = scale_learning_rate(child, 10.0)
same = all(abs(scaled.connections[k].weight - child.connections[k].weight) == 0 for k in child.connections)
print("scale_learning_rate(child, 10) leaves every weight unchanged (silent no-op):", same)
# a deep-copied, mutated seed keeps the attribute, but a structural mutation can split the learning-rate edge
lost = 0
trials = 300
for t in range(trials):
    g = copy.deepcopy(seeds["adam"])
    for _ in range(3):
        g.mutate(config.genome_config)
    keys = getattr(g, "learning_rate_connection_keys", [])
    if any((k not in g.connections) or (not g.connections[k].enabled) for k in keys):
        lost += 1
print("deep-copied adam after 3 mutations: learning-rate edge missing or disabled in %d of %d genomes" % (lost, trials))
