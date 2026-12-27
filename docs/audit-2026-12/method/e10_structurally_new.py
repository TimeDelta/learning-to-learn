"""E10: what does 'structurally new' (evolve_update_rules.structure_signature) measure?
(1) A neutral edge split (neat's mutate_add_node: identity node, weights 1 and w) on tuned AdaBelief.
(2) Generation 0 of run 0 rebuilt exactly as evolve() builds it: how many of the valid 'structurally new'
    rules have exactly the scores of the seed they were copied from?"""
import copy
import pickle
import random

from common import *
from update_rule_graph import build_seed_genomes, describe_update_rule, rule_complexity, scale_learning_rate

run = 0
config = make_config()
seed_all(run)
meta = eur.make_problems(8, random_seed=1000 + run)
saved = pickle.load(open(os.path.join(SCRATCH, f"tuned_run{run}.pkl"), "rb"))
seeds = build_seed_genomes(config.genome_config)
tuned = {}
for name, seed in seeds.items():
    g = scale_learning_rate(seed, saved["table"][name]["best_factor"])
    g.seed_name = name
    tuned[name] = g
seed_list = list(tuned.values())
signatures = {eur.structure_signature(s) for s in seed_list}

# (2) first, so that the RNG stream is the one evolve() sees
population = neat.Population(config)
next_key = max(population.population) + 1
initial = []
for index in range(config.pop_size):
    genome = copy.deepcopy(seed_list[index % len(seed_list)])
    genome.key = next_key + index
    genome.fitness = None
    if index >= len(seed_list):
        genome.mutate(config.genome_config)
    initial.append((genome, seed_list[index % len(seed_list)].seed_name))
seed_scores = {name: eur.score_rule(g, config.genome_config, meta, 30) for name, g in tuned.items()}
valid = new = new_identical = new_valid = unchanged_formula = 0
for genome, parent in initial:
    s = eur.score_rule(genome, config.genome_config, meta, 30)
    is_new = eur.structure_signature(genome) not in signatures
    ref = seed_scores[parent]
    identical = (s.per_problem_training_area_log_ratio == ref.per_problem_training_area_log_ratio
                 and s.per_problem_final_validation_log_ratio == ref.per_problem_final_validation_log_ratio)
    valid += s.valid
    new += is_new
    if s.valid and is_new:
        new_valid += 1
        new_identical += identical
print(f"generation 0 of run 0: valid {valid}/60 (run log: 46), structurally new among valid {new_valid} (run log: 17);"
      f" of those, scores bit-identical to the seed they were copied from: {new_identical}")

# (1)
random.seed(1)
base = tuned["adabelief"]
child = copy.deepcopy(base)
before = len(child.nodes)
while len(child.nodes) == before:
    child.mutate_add_node(config.genome_config)
a = eur.score_rule(base, config.genome_config, meta, 30)
b = eur.score_rule(child, config.genome_config, meta, 30)
print("neutral edge split of tuned AdaBelief: structure_signature in seed signatures:", eur.structure_signature(child) in signatures,
      "| complexity %d -> %d" % (rule_complexity(base), rule_complexity(child)),
      "| max |score difference| over 8 problems: %.1e" % max(abs(x - y) for x, y in zip(
          a.per_problem_training_area_log_ratio + a.per_problem_final_validation_log_ratio,
          b.per_problem_training_area_log_ratio + b.per_problem_final_validation_log_ratio)))
