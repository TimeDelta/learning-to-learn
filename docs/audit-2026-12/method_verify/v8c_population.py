"""Speed-up of my cross-problem batched scorer on whole populations (not single seeds): generation 0 of run 0 as
evolve() builds it, and a population of one-mutation children of the 40-generation run-0 result (AdaBelief descendants).
Also checks that all scores are identical."""
import copy
import pickle
import runpy
import sys
import time

sys.argv = ["v8_batched.py", "none"]
ns = runpy.run_path("/tmp/claude-0/s/053510900313/scratchpad/audit/method_verify/v8_batched.py")
eur, urg, neat, np = ns["eur"], ns["urg"], ns["neat"], ns["np"]
batched_score, meta = ns["batched_score"], ns["meta"]
OUT = ns["OUT"]
import os
import random

import torch

base = pickle.load(open(os.path.join(OUT, "base_run0.pkl"), "rb"))
random.seed(0); np.random.seed(0); torch.manual_seed(0)
config = ns["new_config"]()
gc = config.genome_config
seeds = urg.build_seed_genomes(gc)
seed_list = []
for name, seed in seeds.items():
    g = urg.scale_learning_rate(seed, base["table"][name]["best_factor"]); g.seed_name = name
    seed_list.append(g)
population = neat.Population(config)
next_key = max(population.population) + 1
gen0 = []
for index in range(config.pop_size):
    g = copy.deepcopy(seed_list[index % 10]); g.key = next_key + index; g.fitness = None
    if index >= 10:
        g.mutate(gc)
    gen0.append(g)
best = pickle.load(open("/tmp/claude-0/s/053510900313/scratchpad/baseline_run0/best_genome.pkl", "rb"))
late = [best]
for i in range(59):
    c = copy.deepcopy(best); c.key = 9000 + i; c.mutate(gc)
    late.append(c)


def same(a, b):
    return (a.valid == b.valid and a.per_problem_training_area_log_ratio == b.per_problem_training_area_log_ratio
            and a.per_problem_final_validation_log_ratio == b.per_problem_final_validation_log_ratio)


for label, pop in (("generation 0 of run 0 (10 families)", gen0), ("60 one-mutation children of the run-0 result", late)):
    tr = tb = float("inf")
    for rep in range(3):
        t = time.perf_counter(); ref = [eur.score_rule(g, gc, meta, 30) for g in pop]; tr = min(tr, time.perf_counter() - t)
        t = time.perf_counter(); bat = [batched_score(g, meta, 30) for g in pop]; tb = min(tb, time.perf_counter() - t)
    identical = sum(same(a, b) for a, b in zip(ref, bat))
    worst = max(max((abs(u - v) for u, v in zip(a.per_problem_training_area_log_ratio, b.per_problem_training_area_log_ratio)), default=0.0) for a, b in zip(ref, bat))
    print("%-46s valid %2d/60 | score_rule %.1fs, batched %.1fs -> %.2fx | identical results %d/60 (largest area difference %.1e)" % (
        label, sum(s.valid for s in ref), tr, tb, tr / tb, identical, worst), flush=True)
