"""Run 0: local refinement after my own 240 random trials (my RNG, my code): 6 rounds x 30 children around the best 5,
perturbing lr, beta1, beta2, eps. Total budget 240 + 180 = 420 evaluations (17.5% of one evolution run).
Also reports the result after the first 0, 2, 4, 6 rounds."""
import itertools
import math
import pickle
import time

from vc import *
from scipy.stats import wilcoxon

run = 0
seed_like_main(run)
config = new_config()
gc = config.genome_config
meta, held = problems_like_main(run)
base = pickle.load(open(os.path.join(OUT, "base_run0.pkl"), "rb"))
prev = pickle.load(open(os.path.join(OUT, "hp_run0_n60_s424242.pkl"), "rb"))
rows = pickle.load(open(os.path.join(OUT, "hp240_run0_s99.pkl"), "rb"))["rows"]
urg.build_seed_genomes(gc)
kc = itertools.count(5000)


def adabelief(lr, b1, b2, eps):
    b = urg._RuleBuilder(gc, next(kc), itertools.count(20_000))
    d = urg._adam_direction(b, b1, b2, eps, centered=True)
    b.output("parameter_update", [], learning_rate_inputs=[(d, -lr)])
    return b.finish()


def start_pool(source):
    return sorted((r[0], r[2], r[3], r[4], r[5]) for r in source)[:5]


ga = {s: base["res"][s]["adabelief"]["area"] for s in (30, 150)}
ev = {s: prev["out"][s]["evolved"][0] for s in (30, 150)}


def held_report(label, setting, steps_list=(30,)):
    for steps in steps_list:
        s = eur.score_rule(adabelief(*setting), gc, held, steps)
        a = np.array(s.per_problem_training_area_log_ratio)
        d = ev[steps] - a
        print("   %-22s held-out %3d: area %.4f val %.4f | gap closed %3.0f%% | evolved faster on %d/40, diff %+.4f, p=%.3g" % (
            label, steps, gm(a), math.exp(s.final_validation_log_ratio), 100 * (ga[steps].mean() - a.mean()) / (ga[steps].mean() - ev[steps].mean()), (d < 0).sum(), d.mean(), wilcoxon(ev[steps], a).pvalue))


import sys
VARIANTS = {"60": ("after 60 random", rows[:60], 5), "240": ("after 240 random", rows, 6), "60b": ("after 60 random (trials 61-120)", rows[60:120], 8)}
for label, source, rng_seed in [VARIANTS[v] for v in sys.argv[1:]]:
    pool = start_pool(source)
    rng = np.random.default_rng(rng_seed)
    t0 = time.perf_counter()
    n_eval = 0
    print("%s: start best meta area %+.4f" % (label, pool[0][0]))
    for rnd in range(6):
        kids = []
        for _ in range(30):
            _, lr, b1, b2, eps = pool[int(rng.integers(0, len(pool)))]
            lr = lr * math.exp(rng.normal(0, 0.25))
            b1 = 1 - min(0.9, max(0.02, (1 - b1) * math.exp(rng.normal(0, 0.3))))
            b2 = 1 - min(0.9, max(0.0005, (1 - b2) * math.exp(rng.normal(0, 0.4))))
            eps = min(0.3, eps * math.exp(rng.normal(0, 0.7))) if rng.random() > 0.3 else 10 ** rng.uniform(-8, -1)
            s = eur.score_rule(adabelief(lr, b1, b2, eps), gc, meta, 30)
            n_eval += 1
            kids.append((s.training_area_log_ratio if s.valid else float("inf"), lr, b1, b2, eps))
        pool = sorted(pool + kids)[:5]
        if rnd in (1, 5):
            print("   round %d (%d refinement evaluations, %.0fs): best meta area %+.4f lr=%.4g b1=%.3f b2=%.4f eps=%.2g" % (rnd + 1, n_eval, time.perf_counter() - t0, *pool[0]))
            held_report("refined (%d + %d)" % (len(source), n_eval), pool[0][1:], (30, 150) if rnd == 5 else (30,))
