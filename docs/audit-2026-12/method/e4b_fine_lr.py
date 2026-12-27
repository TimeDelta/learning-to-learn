"""E4b: how much does a finer learning-rate grid (same single constant, no structure change) gain?
For each seed: 9 extra log-spaced factors between the two grid neighbours of the best coarse factor.
Selection on the 8 meta-training problems (training area), evaluation on the 40 held-out problems."""
import math
import pickle
import sys
import time

from common import *
from update_rule_graph import build_seed_genomes, scale_learning_rate

run = int(sys.argv[1]) if len(sys.argv) > 1 else 0
config = make_config()
seed_all(run)
meta = eur.make_problems(8, random_seed=1000 + run)
held = eur.make_problems(40, random_seed=2_000_000 + run)
saved = pickle.load(open(os.path.join(SCRATCH, f"tuned_run{run}.pkl"), "rb"))
table, held30 = saved["table"], saved["held30"]
seeds = build_seed_genomes(config.genome_config)
factors = list(eur.LEARNING_RATE_FACTORS)
t0 = time.perf_counter()
rows = {}
for name, seed in seeds.items():
    best = table[name]["best_factor"]
    i = factors.index(best)
    lo = factors[i - 1] if i > 0 else best / 3
    hi = factors[i + 1] if i + 1 < len(factors) else best * 3
    fine = [lo * (hi / lo) ** (k / 10) for k in range(1, 10)]
    results = {best: table[name]["selection_value_by_factor"][str(best)]}
    for f in fine:
        results[f] = eur.score_rule(scale_learning_rate(seed, f), config.genome_config, meta, 30).training_area_log_ratio
    fine_best = min(results, key=results.get)
    s = eur.score_rule(scale_learning_rate(seed, fine_best), config.genome_config, held, 30)
    coarse_area = float(np.mean(held30[name]["area"]))
    coarse_final = float(np.mean(held30[name]["final"]))
    rows[name] = dict(fine_best=fine_best, held_area=s.training_area_log_ratio, held_final=s.final_validation_log_ratio,
                      per_area=s.per_problem_training_area_log_ratio, per_final=s.per_problem_final_validation_log_ratio)
    print(f"{name:10s} coarse factor {best:<6g} meta {results[best]:+.4f} | fine factor {fine_best:<8.4g} meta {results[fine_best]:+.4f}"
          f" (meta gain {results[fine_best]-results[best]:+.4f}) | held-out area ratio {math.exp(coarse_area):.4f} -> {math.exp(s.training_area_log_ratio):.4f}"
          f" (log gain {s.training_area_log_ratio-coarse_area:+.4f}) | held-out validation ratio {math.exp(coarse_final):.4f} -> {math.exp(s.final_validation_log_ratio):.4f}"
          f" | capped {sum(1 for v in s.per_problem_training_area_log_ratio if v >= eur.LOG_RATIO_CAP - 1e-9)}")
print("total %.1fs" % (time.perf_counter() - t0))
best_coarse = min(held30, key=lambda n: np.mean(held30[n]["area"]))
best_fine = min(rows, key=lambda n: rows[n]["held_area"])
print("best held-out area, coarse grid: %s %.4f ; fine grid: %s %.4f" % (
    best_coarse, math.exp(np.mean(held30[best_coarse]["area"])), best_fine, math.exp(rows[best_fine]["held_area"])))
# selection by meta-training value (what the script would do): which seed is the 'fastest tuned seed'?
pickle.dump(rows, open(os.path.join(SCRATCH, f"fine_lr_run{run}.pkl"), "wb"))
