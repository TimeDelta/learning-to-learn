"""Reviewer: build the legacy population exactly as main.py does and run only the generation-0 evaluation.

usage: python gen0_eval.py SEED OUT.json     (cwd: scratch dir with neat-config and computation_graphs/)
"""
import json
import logging
import random
import sys
import warnings

REPO = "/home/user/learning-to-learn"
sys.path.insert(0, REPO)
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import torch  # noqa: E402

seed = int(sys.argv[1])
out_path = sys.argv[2]
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.set_num_threads(1)
logging.disable(logging.CRITICAL)

import neat  # noqa: E402

from genome import OptimizerGenome  # noqa: E402
from main import GUIDED_POPULATION_FIELDS, load_guided_population_overrides, override_initial_population  # noqa: E402
from pareto import nondominated_sort  # noqa: E402
from population import GuidedPopulation  # noqa: E402
from relative_rank_stagnation import RelativeRankStagnation  # noqa: E402
from reproduction import GuidedReproduction  # noqa: E402

config = neat.Config(OptimizerGenome, GuidedReproduction, neat.DefaultSpeciesSet, RelativeRankStagnation, "neat-config")
overrides = load_guided_population_overrides("neat-config")
for key in GUIDED_POPULATION_FIELDS:  # same loop as main.py:913-919
    value = overrides.get(key)
    if value is None and hasattr(config, "reproduction_config"):
        value = getattr(config.reproduction_config, key, None)
    if value is not None:
        setattr(config, key, value)
setattr(config, "test_mode", True)
setattr(config, "trainer_max_batch_size", 256)
population = GuidedPopulation(config)
override_initial_population(population, config)

# prelude of GuidedPopulation.run (population.py:3295-3313)
population.generation = 0
population.reporters.start_generation(0)
population._reset_guided_offspring_stats()
if not population._decoder_replay_seeded:
    population._seed_decoder_replay_from_population()
if not population._latent_structure_seeded:
    population._seed_latent_structure_from_population()
steps = population._generation_eval_steps()
population.eval_genomes(list(population.population.items()), config, steps=steps)

metric_keys = population.metric_keys
rows = []
pareto_metrics = {}
for gid, g in population.population.items():
    fits = {m.name: float(v) for m, v in g.fitnesses.items()}
    pareto_metrics[gid] = {m: g.fitnesses[m] for m in metric_keys}
    rows.append({"key": gid, "name": g.optimizer_path.split("/")[-1].replace("_backprop.pt", ""),
                 "fitness": float(g.fitness), "metrics": fits})
fronts = nondominated_sort(pareto_metrics)
front_of = {gid: i for i, front in enumerate(fronts, start=1) for gid in front}
for row in rows:
    row["front"] = front_of[row["key"]]
json.dump({"seed": seed, "steps": steps, "fronts": [len(f) for f in fronts], "rows": rows,
           "metric_keys": [m.name for m in metric_keys],
           "objectives": {m.name: m.objective for m in metric_keys}}, open(out_path, "w"), indent=1)
print("seed", seed, "steps", steps, "front sizes", [len(f) for f in fronts])
