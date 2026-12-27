"""From my own per-problem pickles: Spearman area vs validation across tuned seeds, momentum under different caps,
direction of the significant momentum validation test, bootstrap interval evolved - AdaBelief, Wilcoxon exact/approx
on the auditor's stated example."""
import math
import pickle

from vc import *
from scipy.stats import spearmanr, wilcoxon, friedmanchisquare

CAP = eur.LOG_RATIO_CAP
for run in (0, 1, 2):
    b = pickle.load(open(os.path.join(OUT, f"base_run{run}.pkl"), "rb"))
    for steps in (30, 150):
        names = list(b["res"][steps])
        a = [b["res"][steps][n]["area"].mean() for n in names]
        f = [b["res"][steps][n]["final"].mean() for n in names]
        r = spearmanr(a, f)
        nine = [n for n in names if n != "momentum"]
        r9 = spearmanr([b["res"][steps][n]["area"].mean() for n in nine], [b["res"][steps][n]["final"].mean() for n in nine])
        print(f"run {run} {steps:3d} steps: Spearman(area, validation) over 10 tuned seeds {r.statistic:+.2f} (p={r.pvalue:.2f}); without momentum {r9.statistic:+.2f} (p={r9.pvalue:.2f})")
b = pickle.load(open(os.path.join(OUT, "base_run0.pkl"), "rb"))
m = b["res"][30]["momentum"]["area"]
capped = m >= CAP - 1e-9
print("momentum run 0, 30 steps: capped %d/40; reported %.4f; uncapped-38 %.4f; cap 1e1 -> %.4f; cap 1e6 -> %.4f; median %.4f; max uncapped log ratio %.3f" % (
    capped.sum(), gm(m), gm(m[~capped]), gm(np.where(capped, math.log(1e1), m)), gm(np.where(capped, math.log(1e6), m)), math.exp(np.median(m)), m[~capped].max()))
mf = b["res"][30]["momentum"]["final"]
print("   momentum validation: capped %d; uncapped validation ratios: geometric mean %.4f" % ((mf >= CAP - 1e-9).sum(), gm(mf[mf < CAP - 1e-9])))
h = pickle.load(open(os.path.join(OUT, "hp_run0_n60_s424242.pkl"), "rb"))
ev_a, ev_f = h["out"][30]["evolved"]
d = ev_f - mf
w = wilcoxon(ev_f, mf)
w_less = wilcoxon(ev_f, mf, alternative="less").pvalue
w_greater = wilcoxon(ev_f, mf, alternative="greater").pvalue
print("evolved vs momentum, validation, 30 steps: mean diff %+.4f, evolved lower on %d/40, two-sided p %.3g; one-sided p(evolved lower) %.3g; one-sided p(evolved higher) %.3g; median diff %+.4f" % (
    d.mean(), (d < 0).sum(), w.pvalue, w_less, w_greater, np.median(d)))
ga = b["res"][30]["adabelief"]["area"]
d = ev_a - ga
rng = np.random.default_rng(2026)
boot = np.array([d[rng.integers(0, 40, 40)].mean() for _ in range(50000)])
print("evolved - grid AdaBelief, area, 30 steps: mean %+.4f, percentile bootstrap 95%% [%+.4f, %+.4f]; t-interval [%+.4f, %+.4f]" % (
    d.mean(), np.quantile(boot, 0.025), np.quantile(boot, 0.975), d.mean() - 2.0227 * d.std(ddof=1) / math.sqrt(40), d.mean() + 2.0227 * d.std(ddof=1) / math.sqrt(40)))
# validation separation among AREA-tuned seeds (9 without momentum) as a side check
names = [n for n in b["res"][30]]
print("Friedman over 10 area-tuned seeds, validation, 30 steps: p = %.3g" % friedmanchisquare(*[b["res"][30][n]["final"] for n in names]).pvalue)
# the auditor's stated example data set: default_rng(0).normal(-0.05, 0.1, 40) vs zeros
x = np.random.default_rng(0).normal(-0.05, 0.1, 40)
print("auditor's example (rng(0) normal(-0.05,0.1,40)): exact %.3g, asymptotic %.3g" % (wilcoxon(x, np.zeros(40), method="exact").pvalue, wilcoxon(x, np.zeros(40), method="asymptotic").pvalue))
# nesterov at the next grid factor on meta problems: how many problems capped?
seed_like_main(0)
config = new_config()
meta, _ = problems_like_main(0, 8, 1)
seeds = urg.build_seed_genomes(config.genome_config)
for name, f in (("sgd", 10.0), ("momentum", 100.0), ("nesterov", 30.0)):
    s = eur.score_rule(urg.scale_learning_rate(seeds[name], f), config.genome_config, meta, 30)
    print("   %s at next grid factor %g: mean area %+.3f; problems at cap %d/8; valid %s" % (name, f, s.training_area_log_ratio, sum(v >= CAP - 1e-9 for v in s.per_problem_training_area_log_ratio), s.valid))
