"""E4c: seed tuning of runs 1 and 2: README baseline columns (30 steps), grid-edge optima, tuned seeds that are
'invalid' by the script's own rule on the meta-training problems, and tuned seeds that diverge on held-out problems."""
import math
import pickle
import sys
import time

from common import *

run = int(sys.argv[1])
config = make_config()
seed_all(run)
meta = eur.make_problems(8, random_seed=1000 + run)
held = eur.make_problems(40, random_seed=2_000_000 + run)
t = time.perf_counter()
tuned, table = eur.tune_seed_learning_rates(config.genome_config, meta, 30, "training_area")
factors = eur.LEARNING_RATE_FACTORS
held30 = {}
for name, genome in tuned.items():
    m = eur.score_rule(genome, config.genome_config, meta, 30)
    s = eur.score_rule(genome, config.genome_config, held, 30)
    held30[name] = dict(area=s.per_problem_training_area_log_ratio, final=s.per_problem_final_validation_log_ratio)
    idx = factors.index(table[name]["best_factor"])
    vals = [table[name]["selection_value_by_factor"][str(f)] for f in factors]
    nxt = vals[idx + 1] if idx + 1 < len(vals) else float("nan")
    print(f"run {run} {name:10s} factor {table[name]['best_factor']:<5g} {'EDGE' if idx in (0, len(factors)-1) else '    '} meta area {m.training_area_log_ratio:+.4f} meta final {m.final_validation_log_ratio:+.4f} valid_on_meta={m.valid}"
          f" next-larger factor area {nxt:+.3f} | held-out area ratio {math.exp(s.training_area_log_ratio):.4f} validation ratio {math.exp(s.final_validation_log_ratio):.4f}"
          f" capped {sum(1 for v in s.per_problem_training_area_log_ratio if v >= eur.LOG_RATIO_CAP - 1e-9)}/40")
best_area = min(held30, key=lambda n: np.mean(held30[n]["area"]))
best_val = min(held30, key=lambda n: np.mean(held30[n]["final"]))
print(f"run {run}: best seed by held-out area: {best_area} {math.exp(np.mean(held30[best_area]['area'])):.3f}; by validation: {best_val} {math.exp(np.mean(held30[best_val]['final'])):.3f}"
      f"  ({time.perf_counter()-t:.0f}s)")
pickle.dump(dict(tuned=tuned, table=table, held30=held30), open(os.path.join(SCRATCH, f"tuned_run{run}.pkl"), "wb"))
