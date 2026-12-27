"""Check that the flat-parameter formulation reproduces evolve_update_rules.run_rule_on_problem, and time it."""
import sys, time, warnings
sys.path.insert(0, "/tmp/claude-0/s/053510900313/scratchpad/audit/tasks")
warnings.simplefilter("ignore")
import numpy as np, torch
import evolve_update_rules as eur
import protolib as pl
from update_rule_graph import UpdateRuleOptimizer

config = pl.neat_config()
seeds = pl.seed_genomes(config)
problems = eur.make_problems(8, 1000)
flat = [pl.flat_from_repo_problem(p) for p in problems]
children = pl.mutated_children(config, list(seeds.values()), 30, 3, 7)
rules = list(seeds.items()) + [("child%d" % i, c) for i, c in enumerate(children)]
worst = 0.0
t_repo = t_flat = 0.0
n = 0
for name, genome in rules:
    try:
        opt = UpdateRuleOptimizer(genome, config.genome_config)
    except ValueError:
        continue
    t = time.perf_counter(); a = [eur.run_rule_on_problem(opt, p, 30) for p in problems]; t_repo += time.perf_counter() - t
    t = time.perf_counter()
    b = []
    for p in flat:
        o = pl.objectives_from_curve(pl.run_curve(opt, p, 30), 30)
        b.append((o["final_validation"], o["training_area"]))
    t_flat += time.perf_counter() - t
    d = max(abs(x[0] - y[0]) + abs(x[1] - y[1]) for x, y in zip(a, b))
    worst = max(worst, d); n += 1
    if name in seeds:
        print("%-10s max |difference| of (final validation, training area) log ratios over 8 problems: %.2e" % (name, d))
print("rules checked: %d (10 seeds + %d three-mutation children); worst difference %.2e" % (n, n - 10, worst))
print("seconds per rule evaluation (8 problems x 30 steps), mean over these rules: repository per-tensor %.3f, flat %.3f (flat includes a validation pass every step)" % (t_repo / n, t_flat / n))
