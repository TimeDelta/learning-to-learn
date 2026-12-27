"""Cheap checks: (a) front order of assign_pareto_fitness, (b) relative fitness, (c) scipy wilcoxon behaviour."""
import copy
import inspect
import math

from vc import *
from pareto import dominates, nondominated_sort
from scipy.stats import wilcoxon
import scipy

config = new_config()
seeds = urg.build_seed_genomes(config.genome_config)
seed_list = list(seeds.values())
rng = np.random.default_rng(12345)

# (a) brute-force front index (peeling) vs fitness
def brute_fronts(vals):
    remaining = dict(vals)
    fronts = []
    while remaining:
        front = [k for k in remaining if not any(dominates(remaining, q, k) for q in remaining if q != k)]
        fronts.append(front)
        for k in front:
            del remaining[k]
    return fronts

viol_between = viol_range = viol_within = mismatch = 0
n_pop = 300
best_not_099 = 0
for trial in range(n_pop):
    genomes, scores = [], {}
    n = int(rng.integers(5, 61))
    for key in range(n):
        g = copy.deepcopy(seed_list[int(rng.integers(0, 10))])
        g.key = key
        mode = trial % 3
        if mode == 0:
            area, final = float(rng.normal(-0.2, 0.1)), float(rng.normal(-0.15, 0.15))
        elif mode == 1:  # heavy ties
            area, final = float(rng.integers(-3, 1)) / 10, float(rng.integers(-3, 2)) / 10
        else:  # anti-correlated objectives
            a = float(rng.uniform(0, 1)); area, final = -0.4 * a + float(rng.normal(0, 0.02)), -0.3 * (1 - a) + float(rng.normal(0, 0.05))
        genomes.append(g)
        scores[key] = eur.RuleScore(final < 0.0, final, area, [], [])
    eur.assign_pareto_fitness(genomes, scores, "training_area")
    valid = {g.key: {eur.FinalValidationLoss: scores[g.key].final_validation_log_ratio, eur.TrainingLossArea: scores[g.key].training_area_log_ratio,
                     eur.RuleComplexity: float(urg.rule_complexity(g))} for g in genomes if scores[g.key].valid}
    fit = {g.key: g.fitness for g in genomes}
    for g in genomes:
        if not scores[g.key].valid:
            assert g.fitness == eur.INVALID_FITNESS
    if not valid:
        continue
    fronts = brute_fronts(valid)
    lib = nondominated_sort(valid)
    mismatch += [sorted(f) for f in fronts] != [sorted(f) for f in lib]
    for k, front in enumerate(fronts):
        for key in front:
            if not (-k < fit[key] <= -k + 0.99 + 1e-12):
                viol_range += 1
    for a, b in zip(fronts, fronts[1:]):
        viol_between += min(fit[k] for k in a) <= max(fit[k] for k in b)
    for front in fronts:
        order = sorted(front, key=lambda k: -fit[k])
        ar = [scores[k].training_area_log_ratio for k in order]
        viol_within += any(x > y for x, y in zip(ar, ar[1:]))
    best_not_099 += abs(max(fit[k] for k in valid) - 0.99) > 1e-12
print(f"(a) populations {n_pop}: library fronts != brute-force peeling: {mismatch}; fitness outside (-k, -k+0.99]: {viol_range}; adjacent-front order violations: {viol_between};"
      f" within-front area-order violations: {viol_within}; populations whose max fitness != 0.99: {best_not_099}")

# (b) relative fitness
def fit_of(spec):
    genomes, scores = [], {}
    for key, area, final in spec:
        g = copy.deepcopy(seeds["sgd"]); g.key = key
        genomes.append(g); scores[key] = eur.RuleScore(final < 0, final, area, [], [])
    eur.assign_pareto_fitness(genomes, scores, "training_area")
    return {g.key: round(g.fitness, 4) for g in genomes}
print("(b) B has area -0.20, validation -0.2, same complexity in each case")
print("   {A:-0.3, B, C:-0.1}:", fit_of([("A", -0.3, -0.2), ("B", -0.2, -0.2), ("C", -0.1, -0.2)]))
print("   + D,E,F worse:      ", fit_of([("A", -0.3, -0.2), ("B", -0.2, -0.2), ("C", -0.1, -0.2), ("D", -0.05, -0.2), ("E", -0.04, -0.2), ("F", -0.03, -0.2)]))
print("   all shift by -0.5:  ", fit_of([("A", -0.8, -0.2), ("B", -0.7, -0.2), ("C", -0.6, -0.2)]))
print("   A invalid:          ", fit_of([("A", -0.3, 0.1), ("B", -0.2, -0.2), ("C", -0.1, -0.2)]))

# (c) scipy wilcoxon
print("(c) scipy", scipy.__version__)
r2 = np.random.default_rng(99)
d = r2.normal(-0.06, 0.1, 40)
z = np.zeros(40)
print("   n=40, no zeros: default %.6g exact %.6g asymptotic %.6g" % (wilcoxon(d, z).pvalue, wilcoxon(d, z, method="exact").pvalue, wilcoxon(d, z, method="asymptotic").pvalue))
d0 = d.copy(); d0[[3, 17]] = 0.0
p_def = wilcoxon(d0, z).pvalue
nz = d0[d0 != 0]
print("   two zeros: default %.6g | asymptotic %.6g | exact on the 38 non-zero %.6g | asymptotic on the 38 non-zero %.6g | pratt asymptotic %.6g" % (
    p_def, wilcoxon(d0, z, method="asymptotic").pvalue, wilcoxon(nz, np.zeros(38), method="exact").pvalue, wilcoxon(nz, np.zeros(38), method="asymptotic").pvalue,
    wilcoxon(d0, z, zero_method="pratt", method="asymptotic").pvalue))
dt = d.copy(); dt[5] = -dt[6]  # a tie in |d| without zeros
print("   one tie in |d|, no zeros: default %.6g exact %.6g asymptotic %.6g" % (wilcoxon(dt, z).pvalue, wilcoxon(dt, z, method="exact").pvalue, wilcoxon(dt, z, method="asymptotic").pvalue))
print("   floor n=40: %.4g ; floor n=6: %.4g" % (wilcoxon(-np.arange(1.0, 41), z).pvalue, wilcoxon(-np.arange(1.0, 7), np.zeros(6)).pvalue))
try:
    print("   all-zero differences:", wilcoxon(z, z))
except Exception as e:
    print("   all-zero differences raise:", type(e).__name__, e)
try:
    print("   NaN input:", wilcoxon(np.array([np.nan, 1.0, 2.0]), np.zeros(3)))
except Exception as e:
    print("   NaN raise:", type(e).__name__, e)
try:
    wilcoxon(np.arange(3.0), np.arange(4.0))
except Exception as e:
    print("   unequal lengths raise:", type(e).__name__, str(e)[:80])
