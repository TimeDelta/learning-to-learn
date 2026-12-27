"""The auditor's 60 (lr, beta1, beta2) settings for standard AdaBelief (their definition of control A), evaluated with
my own helpers for runs 1 and 2: which setting wins on the meta-training problems and its held-out area."""
import itertools
import math
import random as pyrandom
import sys
import time

from vc import *
from scipy.stats import wilcoxon

run = int(sys.argv[1])
README_EVOLVED = {0: {30: 0.595, 150: 0.233}, 1: {30: 0.715, 150: 0.602}, 2: {30: 0.579, 150: 0.253}}[run]
seed_like_main(run)
config = new_config()
gc = config.genome_config
meta, held = problems_like_main(run)
urg.build_seed_genomes(gc)
kc = itertools.count(3000)


def adabelief(lr, b1, b2, eps=1e-8):
    b = urg._RuleBuilder(gc, next(kc), itertools.count(30_000))
    d = urg._adam_direction(b, b1, b2, eps, centered=True)
    b.output("parameter_update", [], learning_rate_inputs=[(d, -lr)])
    return b.finish()


rng = pyrandom.Random(20261225)
trials = [(0.03, 0.9, 0.999)]
while len(trials) < 60:
    lr = 10 ** rng.uniform(math.log10(0.005), math.log10(0.3))
    b1 = rng.choice([0.3, 0.5, 0.7, 0.8, 0.9, 0.95])
    b2 = 1.0 - 10 ** rng.uniform(-3.3, -0.3)
    trials.append((lr, b1, b2))
t0 = time.perf_counter()
rows = []
for lr, b1, b2 in trials:
    s = eur.score_rule(adabelief(lr, b1, b2), gc, meta, 30)
    rows.append((s.training_area_log_ratio if s.valid else float("inf"), lr, b1, b2))
best = min(rows)
print("run %d: 60 settings in %.0fs; valid %d; grid-tuned meta area %+.4f; best %+.4f at lr=%.4g b1=%.2f b2=%.4f" % (
    run, time.perf_counter() - t0, sum(r[0] < float("inf") for r in rows), rows[0][0], *best), flush=True)
grid, ctrl = adabelief(0.03, 0.9, 0.999), adabelief(*best[1:])
for steps in (30, 150):
    g = eur.score_rule(grid, gc, held, steps)
    c = eur.score_rule(ctrl, gc, held, steps)
    ga, ca = np.array(g.per_problem_training_area_log_ratio), np.array(c.per_problem_training_area_log_ratio)
    print("   held-out %3d: grid-tuned %.4f | control %.4f (validation %.4f) | control faster on %d/40, p = %.3g | README evolved %.3f -> evolved %s the control by %.1f%%" % (
        steps, gm(ga), gm(ca), math.exp(c.final_validation_log_ratio), (ca < ga).sum(), wilcoxon(ca, ga).pvalue, README_EVOLVED[steps],
        "ahead of" if README_EVOLVED[steps] < gm(ca) else "behind", 100 * abs(1 - README_EVOLVED[steps] / gm(ca))), flush=True)
