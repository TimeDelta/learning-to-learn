"""E8c: the 60-evaluation (lr, beta1, beta2) random search for standard AdaBelief, for runs 1 and 2
(the same 60 settings as in E8). No evolved genome is available for these runs; the README values are printed."""
import itertools
import math
import pickle
import random as pyrandom
import sys
import time

from common import *
from scipy.stats import wilcoxon
from update_rule_graph import _adam_direction, _RuleBuilder, build_seed_genomes

run = int(sys.argv[1])
README = {1: {30: (0.715, 0.695), 150: (0.602, 0.356)}, 2: {30: (0.579, 0.604), 150: (0.253, 0.332)}, 0: {30: (0.595, 0.651), 150: (0.233, 0.326)}}[run]
config = make_config()
seed_all(run)
meta = eur.make_problems(8, random_seed=1000 + run)
held = eur.make_problems(40, random_seed=2_000_000 + run)
build_seed_genomes(config.genome_config)
counter = itertools.count(1000)


def adabelief(lr, beta1, beta2, eps=1e-8):
    builder = _RuleBuilder(config.genome_config, next(counter), itertools.count(10_000))
    direction = _adam_direction(builder, beta1, beta2, eps, centered=True)
    builder.output("parameter_update", [], learning_rate_inputs=[(direction, -lr)])
    return builder.finish()


rng = pyrandom.Random(20261225)
trials = [(0.03, 0.9, 0.999)]
while len(trials) < 60:
    lr = 10 ** rng.uniform(math.log10(0.005), math.log10(0.3))
    beta1 = rng.choice([0.3, 0.5, 0.7, 0.8, 0.9, 0.95])
    beta2 = 1.0 - 10 ** rng.uniform(-3.3, -0.3)
    trials.append((lr, beta1, beta2))
t0 = time.perf_counter()
results = []
for lr, beta1, beta2 in trials:
    s = eur.score_rule(adabelief(lr, beta1, beta2), config.genome_config, meta, 30)
    results.append((s.training_area_log_ratio if s.valid else float("inf"), s.training_area_log_ratio, s.final_validation_log_ratio, lr, beta1, beta2))
best = sorted(results)[0]
print("run %d: 60 evaluations in %.0fs; grid-tuned AdaBelief meta area %+.4f; best: meta area %+.4f final %+.4f lr=%.4g beta1=%.2f beta2=%.4f" % (
    run, time.perf_counter() - t0, results[0][1], best[1], best[2], best[3], best[4], best[5]))
grid, tuned_hp = adabelief(0.03, 0.9, 0.999), adabelief(best[3], best[4], best[5])
for steps in (30, 150):
    g = eur.score_rule(grid, config.genome_config, held, steps)
    h = eur.score_rule(tuned_hp, config.genome_config, held, steps)
    ga, ha = np.array(g.per_problem_training_area_log_ratio), np.array(h.per_problem_training_area_log_ratio)
    print(f"   held-out {steps:3d} steps: grid-tuned AdaBelief area {math.exp(ga.mean()):.4f} (README {README[steps][1]}), validation {math.exp(g.final_validation_log_ratio):.4f};"
          f" (lr, beta1, beta2)-tuned AdaBelief area {math.exp(ha.mean()):.4f}, validation {math.exp(h.final_validation_log_ratio):.4f}, capped {int((ha >= eur.LOG_RATIO_CAP - 1e-9).sum())};"
          f" faster than grid-tuned on {int((ha < ga).sum())}/40 (p = {wilcoxon(ha, ga).pvalue:.3g}); README evolved area {README[steps][0]}")
