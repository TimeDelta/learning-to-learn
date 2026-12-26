"""Timing of one optimizer step and check that protolib.run_curve reproduces run_rule_on_problem."""
import sys
import time
import warnings

sys.path.insert(0, "/tmp/claude-0/s/053510900313/scratchpad/audit/tasks")
warnings.simplefilter("ignore")
import numpy as np
import torch

import evolve_update_rules as eur
import protolib as pl
from update_rule_graph import UpdateRuleOptimizer, scale_learning_rate

config = pl.neat_config()
seeds = pl.seed_genomes(config)
problems = eur.make_problems(8, 1000)

for name in ("sgd", "momentum", "adam", "adabelief", "lion"):
    opt = UpdateRuleOptimizer(seeds[name], config.genome_config)
    t = time.perf_counter()
    out = [eur.run_rule_on_problem(opt, p, 30) for p in problems]
    dt = time.perf_counter() - t
    t = time.perf_counter()
    mine = []
    for p in problems:
        c = pl.run_curve(opt, pl.from_repo_problem(p), 30)
        o = pl.objectives_from_curve(c, 30)
        mine.append((o["final_validation"], o["training_area"]))
    dt2 = time.perf_counter() - t
    err = max(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(out, mine))
    print(
        "%-10s repo run_rule_on_problem: %.3f s per rule evaluation (8 problems x 30 steps) = %.2f ms/step ; run_curve with validation each step: %.3f s ; max abs difference of objectives %.2e"
        % (name, dt, 1000 * dt / 240, dt2, err)
    )
