"""Verifier's reproduction of the tuned-seed cells of the README results table for one --random-seed.

Follows evolve_update_rules.main() up to (but not including) evolution: seed RNGs, build the config, draw the
problems, tune every seed on the meta-training problems, then score the tuned seeds on the held-out problems.
"""
import json
import math
import random
import sys
import time
import warnings

import neat
import numpy as np
import torch

import evolve_update_rules as eur
from update_rule_graph import UpdateRuleGenome

random_seed = int(sys.argv[1])
out_path = sys.argv[2]
torch.set_num_threads(1)
random.seed(random_seed)
np.random.seed(random_seed)
torch.manual_seed(random_seed)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    config = neat.Config(
        UpdateRuleGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet, neat.DefaultStagnation,
        "neat-config-update-rules",
    )
meta_train = eur.make_problems(8, random_seed=1_000 + random_seed)
held_out = eur.make_problems(40, random_seed=2_000_000 + random_seed)
start = time.perf_counter()
tuned, table = eur.tune_seed_learning_rates(config.genome_config, meta_train, 30, "training_area")
result = {"best_factor": {name: row["best_factor"] for name, row in table.items()}}
for steps in (30, 150):
    rows = {}
    for name, genome in tuned.items():
        score = eur.score_rule(genome, config.genome_config, held_out, steps)
        rows[name] = {
            "area": math.exp(score.training_area_log_ratio),
            "validation": math.exp(score.final_validation_log_ratio),
        }
    result[f"{steps}_steps"] = rows
    best_area = min(rows, key=lambda n: rows[n]["area"])
    ranked_validation = sorted(rows, key=lambda n: rows[n]["validation"])
    print(f"seed {random_seed}, {steps} steps: best training area {rows[best_area]['area']:.6f} ({best_area}); "
          f"validation ranking: " + ", ".join(f"{n} {rows[n]['validation']:.6f}" for n in ranked_validation[:3]))
print(f"elapsed {time.perf_counter() - start:.1f}s")
json.dump(result, open(out_path, "w"), indent=1)
