"""Show that GuidedPopulation hands out child keys that collide with the keys of the seed genomes."""
import copy
import logging
import sys
import warnings

REPO = "/home/user/learning-to-learn"
sys.path.insert(0, REPO)
sys.path.insert(0, REPO + "/scripts")
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

import torch

torch.set_num_threads(1)
from diagnose_offspring_validity import build_population  # noqa: E402

population, config = build_population("neat-config")
keys = sorted(population.population)
print("seed genome keys:", keys[0], "..", keys[-1], "count", len(keys), "pop_size in config", config.pop_size)
indexer = copy.copy(population.reproduction.genome_indexer)
upcoming = [next(indexer) for _ in range(30)]
print("next 30 keys GuidedReproduction will give to NEAT children:", upcoming)
print("of these, keys already owned by a seed genome:", sum(1 for key in upcoming if key in population.population))
