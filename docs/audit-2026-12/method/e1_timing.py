"""E1: how long does score_rule take per seed rule, and how does it scale with steps/problems?"""
import time

from common import *
from update_rule_graph import build_seed_genomes, rule_complexity

config = make_config()
seed_all(0)
t = time.perf_counter()
problems = eur.make_problems(8, random_seed=1000)
print("make_problems(8): %.2fs" % (time.perf_counter() - t))
for p in problems:
    print("  train", tuple(p.train_inputs.shape), "valid", tuple(p.validation_inputs.shape),
          "params", sum(v.numel() for v in p.initial_parameters.values()))
seeds = build_seed_genomes(config.genome_config)
total = 0.0
for name, genome in seeds.items():
    t = time.perf_counter()
    score = eur.score_rule(genome, config.genome_config, problems, 30)
    dt = time.perf_counter() - t
    total += dt
    print(f"{name:10s} complexity={rule_complexity(genome):2d} score_rule={dt*1000:7.1f} ms "
          f"({dt/(8*30)*1e3:.3f} ms/step) area={score.training_area_log_ratio:+.4f} final={score.final_validation_log_ratio:+.4f} valid={score.valid}")
print("mean score_rule over 10 seeds: %.1f ms" % (total / 10 * 1000))
