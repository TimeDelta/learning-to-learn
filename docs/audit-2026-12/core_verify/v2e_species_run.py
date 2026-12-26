"""core-2 (3): number of species in the real evolve() of the repository, per generation.

    v2e_species_run.py THRESHOLD GENERATIONS RANDOM_SEED

evolve_update_rules.evolve is called unchanged; neat.Population.run is wrapped only to attach a reporter
that records the species sizes and, per genome, which seed it descends from (through the first parent
that neat-python's reproduce() drew, and through both parents).
"""
import logging
import os
import pickle
import random
import sys
import time

sys.path.insert(0, "/tmp/claude-0/s/053510900313/scratchpad/audit/core_verify")
from vcommon import VERIFY, make_config, write_config

import neat
import numpy as np
import torch

import evolve_update_rules as eur
import update_rule_graph as urg

threshold, generations, random_seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
path = write_config(f"cfg-species-run-{threshold}-{os.getpid()}", {"compatibility_threshold": threshold})
config = make_config(path)
os.remove(path)
urg.build_seed_genomes(config.genome_config)
with open(f"{VERIFY}/tuned_mine.pkl", "rb") as handle:
    tuned = pickle.load(handle)
problems = eur.make_problems(8, random_seed=1_000)
seed_names = list(tuned)
SEED_OF_HIDDEN_KEY = {key: name for name, genome in tuned.items() for key in genome.nodes if key >= len(urg.OUTPUT_NAMES)}
rows = []


class SpeciesReporter(neat.reporting.BaseReporter):
    def __init__(self, population):
        self.population = population
        self.first_key = min(population.population)
        self.origin = {}  # genome key -> frozenset of seed names it descends from (both parents)

    def origins(self, key):
        if key in self.origin:
            return self.origin[key]
        parents = self.population.reproduction.ancestors.get(key)
        if not parents:  # generation-0 genome: copy or one-mutation child of seed (index % 10)
            value = frozenset([seed_names[(key - self.first_key) % len(seed_names)]])
        else:
            value = frozenset().union(*(self.origins(parent) for parent in parents))
        self.origin[key] = value
        return value

    def post_evaluate(self, neat_config, population, species_set, best_genome):
        sizes = sorted((len(s.members) for s in species_set.species.values()), reverse=True)
        pure = [next(iter(self.origins(key))) for key in population if len(self.origins(key)) == 1]
        present = set().union(*(self.origins(key) for key in population))
        rows.append((self.population.generation, sizes, len(set(pure)), len(present)))
        # the seed whose hidden node keys a genome still carries (sgd has none)
        carried = {}
        for genome in population.values():
            names = sorted({SEED_OF_HIDDEN_KEY[key] for key in genome.nodes if key in SEED_OF_HIDDEN_KEY})
            label = "+".join(names) if names else "sgd/none"
            carried[label] = carried.get(label, 0) + 1
        print(f"generation {self.population.generation}: species {len(sizes)} sizes {sizes} | seeds with at least one unmixed descendant: {len(set(pure))}"
              f" | seeds present in any ancestry: {len(present)} | by carried hidden keys: {len(carried)} groups {dict(sorted(carried.items(), key=lambda item: -item[1]))}", flush=True)


original_run = neat.Population.run


def run_with_reporter(self, fitness_function, n=None):
    print(f"after evolve()'s own speciate call, before generation 0: species {len(self.species.species)},"
          f" sizes {sorted((len(s.members) for s in self.species.species.values()), reverse=True)}", flush=True)
    self.add_reporter(SpeciesReporter(self))
    return original_run(self, fitness_function, n)


neat.Population.run = run_with_reporter
logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
random.seed(random_seed)
np.random.seed(random_seed)
torch.manual_seed(random_seed)
start = time.perf_counter()
print(f"compatibility_threshold {threshold}, {generations} generations, random seed {random_seed}")
eur.evolve(config, tuned, problems, 30, generations)
print(f"done in {time.perf_counter() - start:.0f}s")
