"""E11: (1) assign_pareto_fitness is relative: the fitness of an unchanged genome moves when other genomes change.
(2) scipy.stats.wilcoxon as called in compare_on_held_out: which method runs, what zeros do.
(3) Holm correction of the 40 tests of run 0 (lead's reproduction) and a bootstrap interval for one effect."""
import copy
import json
import pickle

from common import *
from scipy.stats import wilcoxon
from update_rule_graph import build_seed_genomes

config = make_config()
seeds = build_seed_genomes(config.genome_config)


def fake(key, area, final=-0.2):
    g = copy.deepcopy(seeds["sgd"])
    g.key = key
    return g, eur.RuleScore(final < 0, final, area, [], [])


def fitness_of(spec):
    genomes, scores = [], {}
    for key, area, final in spec:
        g, s = fake(key, area, final)
        genomes.append(g)
        scores[key] = s
    eur.assign_pareto_fitness(genomes, scores, "training_area")
    return {g.key: round(g.fitness, 4) for g in genomes}


print("(1) genome B has area -0.20 in every case; same complexity and validation for all")
print("   A=-0.30, B, C=-0.10                      ->", fitness_of([("A", -0.30, -0.2), ("B", -0.20, -0.2), ("C", -0.10, -0.2)]))
print("   three more valid genomes worse than C   ->", fitness_of([("A", -0.30, -0.2), ("B", -0.20, -0.2), ("C", -0.10, -0.2), ("D", -0.05, -0.2), ("E", -0.04, -0.2), ("F", -0.03, -0.2)]))
print("   A becomes invalid (B is now the best)   ->", fitness_of([("A", -0.30, +0.1), ("B", -0.20, -0.2), ("C", -0.10, -0.2)]))
print("   everyone improves by 0.5 (B=-0.70 etc.) ->", fitness_of([("A", -0.80, -0.2), ("B", -0.70, -0.2), ("C", -0.60, -0.2)]))

print("\n(2) wilcoxon(x, y) with scipy defaults, n = 40")
rng = np.random.default_rng(0)
x = rng.normal(-0.05, 0.1, 40)
y = np.zeros(40)
print("   no zeros/ties: p = %.6g (exact: %.6g, asymptotic: %.6g)" % (wilcoxon(x, y).pvalue, wilcoxon(x, y, method="exact").pvalue, wilcoxon(x, y, method="asymptotic").pvalue))
x2 = x.copy(); x2[:2] = 0.0  # two problems where both rules hit LOG_RATIO_CAP -> difference exactly 0
print("   two zero differences: default p = %.6g; equals asymptotic with zeros dropped: %s; pratt: %.6g" % (
    wilcoxon(x2, y).pvalue, np.isclose(wilcoxon(x2, y).pvalue, wilcoxon(x2, y, method="asymptotic").pvalue), wilcoxon(x2, y, zero_method="pratt", method="asymptotic").pvalue))
print("   smallest two-sided p reachable with n = 40 (all differences one sign): %.3g" % wilcoxon(-np.arange(1, 41.0), np.zeros(40)).pvalue)
x6 = -np.arange(1, 7.0)
print("   n = 6 (the README's 'final_validation' run used 6 held-out problems): smallest reachable two-sided p = %.4f" % wilcoxon(x6, np.zeros(6)).pvalue)

base = "/tmp/claude-0/s/053510900313/scratchpad/baseline_run0/summary.json"
if os.path.exists(base):
    summary = json.load(open(base))
    tests = []
    for horizon, table in summary["comparison"].items():
        for name, row in table.items():
            if name == "evolved":
                continue
            for objective in ("training_area", "final_validation"):
                r = row[objective]
                tests.append((r["wilcoxon_two_sided_p"], horizon, name, objective, r["evolved_minus_this_mean_log_ratio"]))
    tests.sort()
    m = len(tests)
    rejected, still = [], True
    for i, t in enumerate(tests):
        still = still and t[0] <= 0.05 / (m - i)
        rejected.append(still)
    print("\n(3) run 0: %d tests; p < 0.05 uncorrected: %d; rejected by Holm at 0.05: %d" % (m, sum(1 for t in tests if t[0] < 0.05), sum(rejected)))
    for objective in ("training_area", "final_validation"):
        for horizon in summary["comparison"]:
            sub = [(t, r) for t, r in zip(tests, rejected) if t[1] == horizon and t[3] == objective]
            print("   %-18s %-16s Holm-significant with evolved better: %2d, with evolved worse: %2d, not significant: %2d" % (
                horizon, objective, sum(1 for t, r in sub if r and t[4] < 0), sum(1 for t, r in sub if r and t[4] > 0), sum(1 for t, r in sub if not r)))
hp = pickle.load(open(os.path.join(SCRATCH, "hp_control_run0_stage2.pkl"), "rb"))["out"]
rng = np.random.default_rng(1)
for steps in (30, 150):
    names = list(hp[steps])
    ev = np.array(hp[steps][names[2]][0]); gr = np.array(hp[steps][names[0]][0]); ct = np.array(hp[steps][names[1]][0])
    for label, other in (("grid-tuned AdaBelief", gr), ("hyperparameter-tuned AdaBelief (240 evaluations)", ct)):
        d = ev - other
        boot = np.array([d[rng.integers(0, 40, 40)].mean() for _ in range(10000)])
        print("   %3d steps, evolved minus %-48s mean log-ratio difference %+.4f, 95%% bootstrap interval [%+.4f, %+.4f], ratio of geometric means %.3f" % (
            steps, label + ":", d.mean(), np.quantile(boot, 0.025), np.quantile(boot, 0.975), float(np.exp(d.mean()))))
