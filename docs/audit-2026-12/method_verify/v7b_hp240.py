"""Run 0: verifier's own 240-evaluation random search over (lr, beta1, beta2, eps) for standard AdaBelief, plain random
search (no refinement), different RNG from the auditor. Reports each 60-trial chunk separately (seed sensitivity)."""
import itertools
import math
import pickle
import sys
import time

from vc import *
from scipy.stats import wilcoxon

search_seed = int(sys.argv[1])
run = 0
seed_like_main(run)
config = new_config()
gc = config.genome_config
meta, held = problems_like_main(run)
base = pickle.load(open(os.path.join(OUT, "base_run0.pkl"), "rb"))
prev = pickle.load(open(os.path.join(OUT, "hp_run0_n60_s424242.pkl"), "rb"))
urg.build_seed_genomes(gc)
kc = itertools.count(5000)


def adabelief(lr, b1, b2, eps):
    b = urg._RuleBuilder(gc, next(kc), itertools.count(20_000))
    d = urg._adam_direction(b, b1, b2, eps, centered=True)
    b.output("parameter_update", [], learning_rate_inputs=[(d, -lr)])
    return b.finish()


rng = np.random.default_rng(search_seed)
trials = []
while len(trials) < 240:
    eps = 1e-8 if rng.random() < 0.5 else 10 ** rng.uniform(-8, -1)
    trials.append((10 ** rng.uniform(math.log10(0.003), math.log10(0.3)), 1 - 10 ** rng.uniform(-1.3, -0.1), 1 - 10 ** rng.uniform(-3.3, -0.3), eps))
t0 = time.perf_counter()
rows = []
for lr, b1, b2, eps in trials:
    s = eur.score_rule(adabelief(lr, b1, b2, eps), gc, meta, 30)
    rows.append((s.training_area_log_ratio if s.valid else float("inf"), s.final_validation_log_ratio, lr, b1, b2, eps))
print("240 evaluations in %.0fs; valid %d; grid-tuned AdaBelief meta area %+.4f; evolved meta area -0.3923" % (time.perf_counter() - t0, sum(math.isfinite(r[0]) for r in rows), base["meta"]["adabelief"][0]))
ga30 = base["res"][30]["adabelief"]["area"]
ev30 = prev["out"][30]["evolved"][0]
gap30 = ga30.mean() - ev30.mean()
cache = {}


def held_area(setting, steps):
    key = (setting, steps)
    if key not in cache:
        s = eur.score_rule(adabelief(*setting), gc, held, steps)
        cache[key] = (np.array(s.per_problem_training_area_log_ratio), np.array(s.per_problem_final_validation_log_ratio))
    return cache[key]


for label, chunk in [("trials 1-60", rows[:60]), ("trials 61-120", rows[60:120]), ("trials 121-180", rows[120:180]), ("trials 181-240", rows[180:]), ("first 120", rows[:120]), ("all 240", rows)]:
    best = min(chunk)
    a, f = held_area(best[2:], 30)
    d = ev30 - a
    print("%-15s best meta area %+.4f (final %+.4f) lr=%.4g b1=%.3f b2=%.4f eps=%.2g | held-out 30: area %.4f val %.4f | gap closed %3.0f%% | evolved faster on %d/40, diff %+.4f, p=%.3g" % (
        label, best[0], best[1], best[2], best[3], best[4], best[5], gm(a), gm(f), 100 * (ga30.mean() - a.mean()) / gap30, (d < 0).sum(), d.mean(), wilcoxon(ev30, a).pvalue))
best = min(rows)
a150, f150 = held_area(best[2:], 150)
ga150 = base["res"][150]["adabelief"]["area"]; ev150 = prev["out"][150]["evolved"][0]
d = ev150 - a150
print("all 240, held-out 150: area %.4f val %.4f | gap closed %.0f%% | evolved faster on %d/40, diff %+.4f, p=%.3g" % (
    gm(a150), gm(f150), 100 * (ga150.mean() - a150.mean()) / (ga150.mean() - ev150.mean()), (d < 0).sum(), d.mean(), wilcoxon(ev150, a150).pvalue))
# how the meta-training area depends on beta2 among valid trials
arr = np.array([(r[0], r[4]) for r in rows if math.isfinite(r[0])])
for lo, hi in ((0.0, 0.8), (0.8, 0.95), (0.95, 0.99), (0.99, 1.0)):
    sel = arr[(arr[:, 1] >= lo) & (arr[:, 1] < hi)]
    if len(sel):
        print("   beta2 in [%.2f, %.2f): %3d valid trials, best meta area %+.4f, median %+.4f" % (lo, hi, len(sel), sel[:, 0].min(), np.median(sel[:, 0])))
pickle.dump(dict(rows=rows, cache={str(k): v for k, v in cache.items()}), open(os.path.join(OUT, f"hp240_run0_s{search_seed}.pkl"), "wb"))
