"""Finer learning-rate grid around each seed's coarse optimum (run 0): 9 extra log-spaced factors between the two
coarse neighbours; gain in meta-training area of the best fine factor over the coarse optimum."""
import pickle
import time

from vc import *

seed_like_main(0)
config = new_config()
gc = config.genome_config
meta, _ = problems_like_main(0, 8, 1)
base = pickle.load(open(os.path.join(OUT, "base_run0.pkl"), "rb"))
seeds = urg.build_seed_genomes(gc)
F = list(eur.LEARNING_RATE_FACTORS)
t0 = time.perf_counter()
gains = {}
for name, seed in seeds.items():
    row = base["table"][name]
    best = row["best_factor"]
    i = F.index(best)
    lo = F[i - 1] if i > 0 else best / 3
    hi = F[i + 1] if i + 1 < len(F) else best * 3
    coarse = row["selection_value_by_factor"][str(best)]
    fine = {}
    for k in range(1, 10):
        f = lo * (hi / lo) ** (k / 10)
        s = eur.score_rule(urg.scale_learning_rate(seed, f), gc, meta, 30)
        fine[f] = s.training_area_log_ratio
    fb = min(fine, key=fine.get)
    gains[name] = coarse - min(coarse, fine[fb])
    print("%-9s coarse factor %-5g area %+.4f | best of 9 fine factors %.4g area %+.4f | gain %.4f" % (name, best, coarse, fb, fine[fb], gains[name]))
print("largest gain over the 10 seeds: %.4f (%s); best seed after fine tuning: %.4f  [%.0fs]" % (max(gains.values()), max(gains, key=gains.get), min(base["table"][n]["selection_value_by_factor"][str(base["table"][n]["best_factor"])] - gains[n] for n in seeds), time.perf_counter() - t0))
