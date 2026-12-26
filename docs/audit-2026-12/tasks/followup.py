"""Follow-ups on the repository benchmark (README run 0: meta-train seed 1000, held-out seed 2000000):
(1) the tuned momentum seed on the 40 held-out problems; (2) how much a finer learning-rate grid gains."""
import sys, time, math, warnings
sys.path.insert(0, "/tmp/claude-0/s/053510900313/scratchpad/audit/tasks")
warnings.simplefilter("ignore")
import numpy as np, torch
import evolve_update_rules as eur
import protolib as pl
from update_rule_graph import SEED_RULES, UpdateRuleOptimizer, scale_learning_rate

t0 = time.perf_counter()
config = pl.neat_config(); seeds = pl.seed_genomes(config)
meta = [pl.flat_from_repo_problem(p) for p in eur.make_problems(8, 1000)]
held = [pl.flat_from_repo_problem(p) for p in eur.make_problems(40, 2_000_000)]
CAP = eur.LOG_RATIO_CAP

def table(genome, problems, steps, horizons):
    curves = pl.score_matrix(config, [genome], problems, steps)
    return {h: {k: v[0] for k, v in pl.objective_table(curves, problems, h).items()} for h in horizons}

# (1) momentum tuned by training area on the meta-training problems = factor 30 (lr 0.3), see q3_regression_fixed.out
m = table(scale_learning_rate(seeds["momentum"], 30.0), held, 30, [30])[30]
capped = m["training_area"] >= CAP
print("(1) tuned momentum (lr 0.3) on 40 held-out problems, 30 steps: diverged (capped at log 1000) on %d problems %s ; geometric mean training-area ratio with them %.3f, without them %.3f ; on the 8 meta-training problems it diverged on %d"
      % (int(capped.sum()), list(np.where(capped)[0]), math.exp(m["training_area"].mean()), math.exp(m["training_area"][~capped].mean()),
         int((table(scale_learning_rate(seeds["momentum"], 30.0), meta, 30, [30])[30]["training_area"] >= CAP).sum())))

# (2) coarse grid (the repository's) vs a grid six times finer around the coarse optimum
coarse_best, fine_best = {}, {}
print("(2) training-area objective on the 8 meta-training problems at 30 steps (mean log ratio): repository grid vs fine grid (factor 10^(1/6) = 1.47 between points)")
for name in seeds:
    values = {f: table(scale_learning_rate(seeds[name], f), meta, 30, [30])[30]["training_area"].mean() for f in eur.LEARNING_RATE_FACTORS}
    b = min(values, key=values.get)
    fine = {b: values[b]}
    for k in (-2, -1, 1, 2):
        f = b * 10 ** (k / 6)
        fine[f] = table(scale_learning_rate(seeds[name], f), meta, 30, [30])[30]["training_area"].mean()
    fb = min(fine, key=fine.get)
    coarse_best[name], fine_best[name] = (b, values[b]), (fb, fine[fb])
    print("    %-10s coarse factor %-6g -> %.4f (ratio %.3f) | fine factor %-7.4g -> %.4f (ratio %.3f) | gain %.4f"
          % (name, b, values[b], math.exp(values[b]), fb, fine[fb], math.exp(fine[fb]), values[b] - fine[fb]))
print("    [%.0fs]" % (time.perf_counter() - t0))

print("(3) held-out, 40 problems: geometric mean training-area ratio / final-validation ratio at 30 and 150 steps")
rows = [("adabelief coarse", "adabelief", coarse_best["adabelief"][0]), ("adabelief fine", "adabelief", fine_best["adabelief"][0]),
        ("adam fine", "adam", fine_best["adam"][0]), ("sgd coarse", "sgd", coarse_best["sgd"][0])]
keep = {}
for label, name, f in rows:
    r = table(scale_learning_rate(seeds[name], f), held, 150, [30, 150])
    keep[label] = r
    print("    %-17s factor %-7.4g | 30 steps: area %.3f validation %.3f | 150 steps: area %.3f validation %.3f | diverged cells %d"
          % (label, f, math.exp(r[30]["training_area"].mean()), math.exp(r[30]["final_validation"].mean()),
             math.exp(r[150]["training_area"].mean()), math.exp(r[150]["final_validation"].mean()), int((r[150]["training_area"] >= CAP).sum())))
from scipy.stats import wilcoxon
for h in (30, 150):
    a, b = keep["adabelief fine"][h]["training_area"], keep["adabelief coarse"][h]["training_area"]
    print("    fine vs coarse AdaBelief, training area at %d steps: fine better on %d/40 problems, Wilcoxon p = %.2g, mean log-ratio difference %.4f"
          % (h, int((a < b).sum()), wilcoxon(a, b).pvalue, float((a - b).mean())))
print("    README run 0: evolved 0.595 / best tuned seed 0.651 (AdaBelief) at 30 steps; evolved 0.233 / 0.326 (AdaBelief) at 150 steps; validation best seed 0.697 and 0.720 (SGD)")
print("    [%.0fs]" % (time.perf_counter() - t0))
