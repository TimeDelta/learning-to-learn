"""Evaluate the auditor's 60-trial best setting for run 0 (data from their pickle) with my own code path."""
import itertools, pickle
from vc import *
from scipy.stats import wilcoxon
seed_like_main(0)
config = new_config(); gc = config.genome_config
meta, held = problems_like_main(0)
base = pickle.load(open(os.path.join(OUT, "base_run0.pkl"), "rb"))
prev = pickle.load(open(os.path.join(OUT, "hp_run0_n60_s424242.pkl"), "rb"))
urg.build_seed_genomes(gc)
best = pickle.load(open("/tmp/claude-0/s/053510900313/scratchpad/audit/method/hp_control_run0_b60.pkl", "rb"))["best"]
lr, b1, b2 = best[3], best[4], best[5]
b = urg._RuleBuilder(gc, 7000, itertools.count(20_000))
d = urg._adam_direction(b, b1, b2, 1e-8, centered=True)
b.output("parameter_update", [], learning_rate_inputs=[(d, -lr)])
g = b.finish()
m = eur.score_rule(g, gc, meta, 30)
print("auditor's 60-trial setting lr=%.4g b1=%.2f b2=%.4f: my meta area %+.4f (auditor %+.4f) valid %s" % (lr, b1, b2, m.training_area_log_ratio, best[1], m.valid))
for steps in (30, 150):
    s = eur.score_rule(g, gc, held, steps)
    a = np.array(s.per_problem_training_area_log_ratio)
    ga = base["res"][steps]["adabelief"]["area"]; ev = prev["out"][steps]["evolved"][0]
    print("   held-out %d: area %.4f val %.4f | faster than grid-tuned on %d/40 (p=%.3g) | gap closed %.0f%% | evolved faster on %d/40 (p=%.3g)" % (
        steps, gm(a), np.exp(s.final_validation_log_ratio), (a < ga).sum(), wilcoxon(a, ga).pvalue, 100 * (ga.mean() - a.mean()) / (ga.mean() - ev.mean()), (ev < a).sum(), wilcoxon(ev, a).pvalue))
