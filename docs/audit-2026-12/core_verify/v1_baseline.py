"""core-1 premise: tuned-seed baseline on README run 0's problem sets, and is the auditor's pickle what it says?"""
import os
import pickle
import sys
import time

sys.path.insert(0, "/tmp/claude-0/s/053510900313/scratchpad/audit/core_verify")
from vcommon import AUDIT, VERIFY, make_config

import numpy as np
import torch

import evolve_update_rules as eur

config = make_config()
genome_config = config.genome_config
meta_train = eur.make_problems(8, random_seed=1_000)
held_out = eur.make_problems(40, random_seed=2_000_000)

start = time.perf_counter()
tuned, table = eur.tune_seed_learning_rates(genome_config, meta_train, 30)
print(f"tuned in {time.perf_counter() - start:.0f}s")
for name, row in table.items():
    print(f"  {name:10s} best factor {row['best_factor']:>6}  meta-train area log ratio "
          f"{row['selection_value_by_factor'][str(row['best_factor'])]:.4f}")
with open(os.path.join(VERIFY, "tuned_mine.pkl"), "wb") as handle:
    pickle.dump(tuned, handle)

with open(os.path.join(AUDIT, "tuned_pipeline8.pkl"), "rb") as handle:
    theirs = pickle.load(handle)
same = True
for name, genome in tuned.items():
    other = theirs[name]
    if set(genome.connections) != set(other.connections) or set(genome.nodes) != set(other.nodes):
        same = False
        continue
    for key, connection in genome.connections.items():
        if connection.weight != other.connections[key].weight or connection.enabled != other.connections[key].enabled:
            same = False
    for key, node in genome.nodes.items():
        o = other.nodes[key]
        if (node.bias, node.response, node.activation, node.aggregation) != (o.bias, o.response, o.activation, o.aggregation):
            same = False
print("auditor's tuned_pipeline8.pkl equals my tuning result gene for gene:", same)

start = time.perf_counter()
scores30 = {name: eur.score_rule(genome, genome_config, held_out, 30) for name, genome in tuned.items()}
print(f"held-out 30 steps ({time.perf_counter() - start:.0f}s): geometric-mean training area, validation ratio")
for name, score in sorted(scores30.items(), key=lambda item: item[1].training_area_log_ratio):
    print(f"  {name:10s} area={np.exp(score.training_area_log_ratio):.4f} validation={np.exp(score.final_validation_log_ratio):.4f} valid={score.valid}")
start = time.perf_counter()
for name in ("adabelief", "adam", "sgd"):
    score = eur.score_rule(tuned[name], genome_config, held_out, 150)
    print(f"  150 steps {name:10s} area={np.exp(score.training_area_log_ratio):.4f} validation={np.exp(score.final_validation_log_ratio):.4f}")
print(f"({time.perf_counter() - start:.0f}s)")
with open(os.path.join(VERIFY, "held_out30_seed_scores.pkl"), "wb") as handle:
    pickle.dump({name: score.per_problem_training_area_log_ratio for name, score in scores30.items()}, handle)
