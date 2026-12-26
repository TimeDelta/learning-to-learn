"""E7b: tune every seed for FINAL VALIDATION loss (--selection-objective final_validation) on the 8 meta-training
problems of run 0, then ask whether validation loss separates the tuned seeds on the 40 held-out problems."""
import itertools
import math
import pickle
import time

from common import *
from scipy.stats import friedmanchisquare, wilcoxon

run = 0
config = make_config()
seed_all(run)
meta = eur.make_problems(8, random_seed=1000 + run)
held = eur.make_problems(40, random_seed=2_000_000 + run)
t = time.perf_counter()
tuned, table = eur.tune_seed_learning_rates(config.genome_config, meta, 30, "final_validation")
print("tuning by final_validation: %.1fs" % (time.perf_counter() - t))
final, area = {}, {}
for name, genome in tuned.items():
    s = eur.score_rule(genome, config.genome_config, held, 30)
    final[name] = np.array(s.per_problem_final_validation_log_ratio)
    area[name] = np.array(s.per_problem_training_area_log_ratio)
    vals = table[name]["selection_value_by_factor"]
    print(f"{name:10s} best_factor={table[name]['best_factor']:<6g} meta validation {vals[str(table[name]['best_factor'])]:+.4f} |"
          f" held-out validation ratio {math.exp(final[name].mean()):.4f} area ratio {math.exp(area[name].mean()):.4f}"
          f" capped {int((final[name] >= eur.LOG_RATIO_CAP - 1e-9).sum())}")
names = list(tuned)
print("Friedman over 10 validation-tuned seeds, held-out final validation: p = %.3g" % friedmanchisquare(*[final[n] for n in names]).pvalue)
rows = []
for a, b in itertools.combinations(names, 2):
    d = final[a] - final[b]
    p = wilcoxon(final[a], final[b]).pvalue if np.any(d != 0) else 1.0
    rows.append((p, a, b, float(d.mean()), int((d < 0).sum())))
rows.sort()
bonf = 0.05 / len(rows)
print(f"pairwise Wilcoxon: {sum(1 for r in rows if r[0] < 0.05)} of {len(rows)} pairs p < 0.05; {sum(1 for r in rows if r[0] < bonf)} pass Bonferroni ({bonf:.2g})")
for p, a, b, d, wins in rows[:8]:
    print(f"   {a:9s} vs {b:9s}: mean log-ratio difference {d:+.4f}, {a} lower on {wins}/40, p = {p:.3g}")
best = min(names, key=lambda n: final[n].mean())
worst = max(names, key=lambda n: final[n].mean())
print(f"best {best} {math.exp(final[best].mean()):.4f}, worst {worst} {math.exp(final[worst].mean()):.4f}")
mat = np.stack([final[n] for n in names])
print("per-problem (max - min) across validation-tuned seeds: median %.4f; share of problems where all 10 seeds are within 0.02 log units: %.2f" % (
    float(np.median(mat.max(0) - mat.min(0))), float(((mat.max(0) - mat.min(0)) < 0.02).mean())))
pickle.dump(dict(final=final, area=area, table=table), open(os.path.join(SCRATCH, "validation_tuned_run0.pkl"), "wb"))
