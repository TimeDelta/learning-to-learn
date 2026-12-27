"""E7: (a) check the README run-0 row against the lead's reproduction (read only);
(b) does final validation loss separate the tuned seeds on the 40 held-out problems? (uses tuned_run0.pkl)"""
import itertools
import json
import math
import pickle

from common import *
from scipy.stats import friedmanchisquare, wilcoxon

base = "/tmp/claude-0/s/053510900313/scratchpad/baseline_run0/summary.json"
if os.path.exists(base):
    summary = json.load(open(base))
    for horizon in ("held_out_30_steps", "held_out_150_steps"):
        table = summary["comparison"][horizon]
        seeds = {k: v for k, v in table.items() if k != "evolved"}
        best_area = min(seeds, key=lambda k: seeds[k]["mean_training_area_log_ratio"])
        best_val = min(seeds, key=lambda k: seeds[k]["mean_final_validation_log_ratio"])
        ev = table["evolved"]
        print(f"{horizon}: evolved area {ev['geometric_mean_training_area_ratio']:.4f} validation {ev['geometric_mean_final_validation_ratio']:.4f};"
              f" best seed by area {best_area} {seeds[best_area]['geometric_mean_training_area_ratio']:.4f};"
              f" best seed by validation {best_val} {seeds[best_val]['geometric_mean_final_validation_ratio']:.5f}"
              f" (sgd {seeds['sgd']['geometric_mean_final_validation_ratio']:.5f}, nesterov {seeds['nesterov']['geometric_mean_final_validation_ratio']:.5f})")
        ps = {k: v["training_area"]["wilcoxon_two_sided_p"] for k, v in seeds.items()}
        print("   max two-sided p over the 10 seeds (training area):", max(ps, key=ps.get), f"{max(ps.values()):.3g}")
    print("evolved_rule_is_structurally_new:", summary["evolved_rule_is_structurally_new"], "complexity", summary["evolved_rule_complexity"],
          "meta-train area", round(summary["evolved_meta_train_training_area_log_ratio"], 4),
          "meta-train final validation", round(summary["evolved_meta_train_final_validation_log_ratio"], 4))
    hist = summary["history"]
    print("valid fraction over the run: %.3f (min %d, max %d of 60)" % (
        sum(h["valid"] for h in hist) / sum(h["population"] for h in hist), min(h["valid"] for h in hist), max(h["valid"] for h in hist)))
    print("generations in which best-so-far in the population improved:", sum(1 for a, b in zip(hist, hist[1:]) if b["best_selection_value"] < a["best_selection_value"] - 1e-12))
    print("keys stored per comparison row:", sorted(table["adam"].keys()), "| per-problem values stored:", any("per_problem" in k for k in table["adam"]))
    print("summary top-level keys:", sorted(summary.keys()))

saved = pickle.load(open(os.path.join(SCRATCH, "tuned_run0.pkl"), "rb"))
held30 = saved["held30"]
names = [n for n in held30]
final = {n: np.array(held30[n]["final"]) for n in names}
area = {n: np.array(held30[n]["area"]) for n in names}
print("\n(b) tuned seeds (tuned for training area), 40 held-out problems, 30 steps")
print("Friedman test over the 10 seeds, final validation log ratio: p = %.3g" % friedmanchisquare(*[final[n] for n in names]).pvalue)
nine = [n for n in names if n != "momentum"]
print("Friedman test without momentum (which diverges on 2 problems): p = %.3g" % friedmanchisquare(*[final[n] for n in nine]).pvalue)
pairs = list(itertools.combinations(nine, 2))
sig = 0
rows = []
for a, b in pairs:
    p = wilcoxon(final[a], final[b]).pvalue
    rows.append((p, a, b, float((final[a] - final[b]).mean()), int((final[a] < final[b]).sum())))
rows.sort()
bonf = 0.05 / len(pairs)
print(f"pairwise Wilcoxon on validation among 9 seeds: {sum(1 for r in rows if r[0] < 0.05)} of {len(pairs)} pairs p < 0.05; {sum(1 for r in rows if r[0] < bonf)} pass Bonferroni ({bonf:.2g})")
for p, a, b, d, wins in rows[:6]:
    print(f"   {a:9s} vs {b:9s}: mean log-ratio difference {d:+.4f}, {a} lower on {wins}/40, p = {p:.3g}")
p = wilcoxon(final["sgd"], final["adabelief"]).pvalue
print("sgd vs adabelief validation: sgd lower on %d/40, p = %.3g" % (int((final["sgd"] < final["adabelief"]).sum()), p))
# spread of validation floor: per-problem range across the 9 seeds relative to between-problem spread
mat = np.stack([final[n] for n in nine])
print("per-problem (max - min) of validation log ratio across 9 seeds: median %.4f, max %.4f; between-problem sd of the seed-mean: %.4f" % (
    float(np.median(mat.max(0) - mat.min(0))), float((mat.max(0) - mat.min(0)).max()), float(mat.mean(0).std())))
# effect of LOG_RATIO_CAP on a mean: momentum
m = area["momentum"]
capped = m >= eur.LOG_RATIO_CAP - 1e-9
print("\nmomentum (tuned): capped problems %d/40; geometric-mean area ratio with cap=1e3: %.4f; over the %d uncapped problems: %.4f;"
      " with cap=1e1: %.4f; with cap=1e6: %.4f; median ratio: %.4f" % (
          int(capped.sum()), math.exp(m.mean()), int((~capped).sum()), math.exp(m[~capped].mean()),
          math.exp(np.where(capped, math.log(1e1), m).mean()), math.exp(np.where(capped, math.log(1e6), m).mean()), math.exp(np.median(m))))
