"""E4a: reproduce the seed tuning of run 0 and the README's 30-step baseline columns; look at the tuning grid."""
import json
import math
import pickle
import sys
import time

from common import *
from update_rule_graph import SEED_RULES, rule_complexity

run = int(sys.argv[1]) if len(sys.argv) > 1 else 0
config = make_config()
seed_all(run)
meta = eur.make_problems(8, random_seed=1000 + run)
held = eur.make_problems(40, random_seed=2_000_000 + run)
t = time.perf_counter()
tuned, table = eur.tune_seed_learning_rates(config.genome_config, meta, 30, "training_area")
print("tuning: %.1fs" % (time.perf_counter() - t))
factors = eur.LEARNING_RATE_FACTORS
print("factors:", factors)
for name, row in table.items():
    vals = [row["selection_value_by_factor"][str(f)] for f in factors]
    best = row["best_factor"]
    idx = factors.index(best)
    srt = sorted(vals)
    edge = "EDGE" if idx in (0, len(factors) - 1) else ""
    capped = sum(1 for v in vals if v >= eur.LOG_RATIO_CAP - 1e-9)
    print(f"{name:10s} default_lr={row['default_learning_rate']:<7g} best_factor={best:<6g} -> lr={row['default_learning_rate']*best:<8.4g} {edge}"
          f" best={srt[0]:+.4f} runner_up={srt[1]:+.4f} gap={srt[1]-srt[0]:.4f} neighbours=({vals[idx-1] if idx>0 else float('nan'):+.4f},{vals[idx+1] if idx+1<len(vals) else float('nan'):+.4f})"
          f" factors_at_cap={capped}")
    print("           ", " ".join(f"{v:+.3f}" for v in vals))
t = time.perf_counter()
out = {}
for name, genome in tuned.items():
    s = eur.score_rule(genome, config.genome_config, held, 30)
    out[name] = dict(area=s.per_problem_training_area_log_ratio, final=s.per_problem_final_validation_log_ratio)
    cap_n = sum(1 for v in s.per_problem_training_area_log_ratio if v >= eur.LOG_RATIO_CAP - 1e-9)
    print(f"held-out 30 steps {name:10s} area_ratio={math.exp(s.training_area_log_ratio):.4f} validation_ratio={math.exp(s.final_validation_log_ratio):.4f}"
          f" capped_problems={cap_n} meta_area={table[name]['selection_value_by_factor'][str(table[name]['best_factor'])]:+.4f}")
print("held-out 30: %.1fs" % (time.perf_counter() - t))
with open(os.path.join(SCRATCH, f"tuned_run{run}.pkl"), "wb") as h:
    pickle.dump(dict(tuned=tuned, table=table, held30=out), h)
