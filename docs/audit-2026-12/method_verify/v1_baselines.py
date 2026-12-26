"""Baseline columns of the README table, from the repository alone: tune seeds as main() does, score on held-out
at 30 and 150 steps. Saves per-problem values."""
import json
import math
import pickle
import sys
import time

from vc import *

run = int(sys.argv[1])
t0 = time.perf_counter()
seed_like_main(run)
config = new_config()
meta, held = problems_like_main(run)
tuned, table = eur.tune_seed_learning_rates(config.genome_config, meta, 30, "training_area")
t_tune = time.perf_counter() - t0
res = {}
for steps in (30, 150):
    res[steps] = {}
    for name, g in tuned.items():
        s = eur.score_rule(g, config.genome_config, held, steps)
        res[steps][name] = dict(area=np.array(s.per_problem_training_area_log_ratio), final=np.array(s.per_problem_final_validation_log_ratio))
meta_scores = {name: eur.score_rule(g, config.genome_config, meta, 30) for name, g in tuned.items()}
print(f"run {run}: tuning {t_tune:.1f}s total {time.perf_counter()-t0:.1f}s")
F = eur.LEARNING_RATE_FACTORS
for name in tuned:
    row = table[name]
    vals = [row["selection_value_by_factor"][str(f)] for f in F]
    i = F.index(row["best_factor"])
    nxt = vals[i + 1] if i + 1 < len(F) else float("nan")
    ms = meta_scores[name]
    print(f"  {name:9s} factor {row['best_factor']:<6g} meta area {ms.training_area_log_ratio:+.4f} meta final {ms.final_validation_log_ratio:+.4f} valid={ms.valid}"
          f" next factor area {nxt:+.3f} (cap {eur.LOG_RATIO_CAP:.3f}) | held30 area {gm(res[30][name]['area']):.4f} val {gm(res[30][name]['final']):.5f}"
          f" capped {int((res[30][name]['area'] >= eur.LOG_RATIO_CAP - 1e-9).sum())}"
          f" | held150 area {gm(res[150][name]['area']):.4f} val {gm(res[150][name]['final']):.5f} capped {int((res[150][name]['area'] >= eur.LOG_RATIO_CAP - 1e-9).sum())}")
    print("            grid:", " ".join(f"{v:+.3f}" for v in vals))
for steps in (30, 150):
    ba = min(tuned, key=lambda n: res[steps][n]["area"].mean())
    bv = min(tuned, key=lambda n: res[steps][n]["final"].mean())
    print(f"  held-out {steps}: best area {ba} {gm(res[steps][ba]['area']):.4f}; best validation {bv} {gm(res[steps][bv]['final']):.5f}")
bm = min(tuned, key=lambda n: meta_scores[n].training_area_log_ratio)
print("  best seed on meta-training by area:", bm, f"{meta_scores[bm].training_area_log_ratio:+.4f}")
pickle.dump(dict(tuned=tuned, table=table, res=res, meta={n: (s.training_area_log_ratio, s.final_validation_log_ratio, s.valid) for n, s in meta_scores.items()}),
            open(os.path.join(OUT, f"base_run{run}.pkl"), "wb"))
