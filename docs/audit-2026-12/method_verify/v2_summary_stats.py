"""From the lead's baseline_run0/summary.json only: keys, history, valid fraction, Holm, directions."""
import json
import math

import numpy as np

S = json.load(open("/tmp/claude-0/s/053510900313/scratchpad/baseline_run0/summary.json"))
print("top-level keys:", sorted(S))
print("arguments:", S["arguments"])
H = S["history"]
print("generations:", len(H), "population sum", sum(h["population"] for h in H), "valid sum", sum(h["valid"] for h in H),
      "valid fraction %.4f" % (sum(h["valid"] for h in H) / sum(h["population"] for h in H)))
for g in (0, 11, 12, 38, 39):
    h = H[g]
    print("  gen", g, "best area %.4f best final %.4f complexity %s valid %d new %d" % (h["best_selection_value"], h["best_final_validation_log_ratio"], h["best_complexity"], h["valid"], h["structurally_new"]))
first = next(h["generation"] for h in H if h["best_selection_value"] < -0.3138)
print("first generation whose best area < -0.3138:", first, "-> evaluations", 60 * (first + 1))
print("evolved meta-train: area %.4f final %.4f; structurally new %s complexity %s" % (
    S["evolved_meta_train_training_area_log_ratio"], S["evolved_meta_train_final_validation_log_ratio"], S["evolved_rule_is_structurally_new"], S["evolved_rule_complexity"]))
C = S["comparison"]
row = C["held_out_30_steps"]["adam"]
print("row keys:", sorted(row), "| sub keys:", sorted(row["training_area"]))
print("any per-problem key anywhere:", "per_problem" in json.dumps(S))
tests = []
for horizon, table in C.items():
    for name, r in table.items():
        if name == "evolved":
            continue
        for obj in ("training_area", "final_validation"):
            t = r[obj]
            tests.append(dict(p=t["wilcoxon_two_sided_p"], horizon=horizon, name=name, obj=obj, meandiff=t["evolved_minus_this_mean_log_ratio"],
                              wins=t["evolved_better_on_problems"], n=t["problems"]))
tests.sort(key=lambda t: t["p"])
m = len(tests)
ok = True
for i, t in enumerate(tests):
    ok = ok and t["p"] <= 0.05 / (m - i)
    t["holm"] = ok
print("tests:", m, "p<0.05:", sum(t["p"] < 0.05 for t in tests), "Holm:", sum(t["holm"] for t in tests), "Bonferroni(0.05/40):", sum(t["p"] < 0.05 / 40 for t in tests))
for obj in ("training_area", "final_validation"):
    sub = [t for t in tests if t["obj"] == obj]
    sig = [t for t in sub if t["holm"]]
    print(obj, ": holm-significant", len(sig), "| by MEAN difference: evolved better", sum(t["meandiff"] < 0 for t in sig), "worse", sum(t["meandiff"] > 0 for t in sig),
          "| by WIN COUNT (>n/2): evolved better", sum(t["wins"] > t["n"] / 2 for t in sig), "worse", sum(t["wins"] < t["n"] / 2 for t in sig), "| not significant", len(sub) - len(sig))
    for t in sub:
        flag = "" if (t["meandiff"] < 0) == (t["wins"] > t["n"] / 2) else "  <-- mean and win count disagree"
        if obj == "final_validation" or flag:
            print("    %-18s %-9s p=%.3g meandiff %+.4f wins %d/%d holm=%s%s" % (t["horizon"], t["name"], t["p"], t["meandiff"], t["wins"], t["n"], t["holm"], flag))
for horizon, table in C.items():
    seeds = {k: v for k, v in table.items() if k != "evolved"}
    ba = min(seeds, key=lambda k: seeds[k]["mean_training_area_log_ratio"])
    bv = min(seeds, key=lambda k: seeds[k]["mean_final_validation_log_ratio"])
    print(horizon, "evolved area %.4f val %.4f | best area seed %s %.4f | best val seed %s %.5f | sgd val %.5f nesterov val %.5f" % (
        table["evolved"]["geometric_mean_training_area_ratio"], table["evolved"]["geometric_mean_final_validation_ratio"], ba, seeds[ba]["geometric_mean_training_area_ratio"],
        bv, seeds[bv]["geometric_mean_final_validation_ratio"], seeds["sgd"]["geometric_mean_final_validation_ratio"], seeds["nesterov"]["geometric_mean_final_validation_ratio"]))
    print("   max area p over seeds: %.3g ; adabelief area p %.3g wins %d; sgd validation wins %d" % (
        max(v["training_area"]["wilcoxon_two_sided_p"] for v in seeds.values()), seeds["adabelief"]["training_area"]["wilcoxon_two_sided_p"],
        seeds["adabelief"]["training_area"]["evolved_better_on_problems"], seeds["sgd"]["final_validation"]["evolved_better_on_problems"]))
print("seed tuning best factors:", {k: v["best_factor"] for k, v in S["seed_tuning"].items()})
F = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
CAP = math.log(1e3)
for k, v in S["seed_tuning"].items():
    vals = [v["selection_value_by_factor"][str(f)] for f in F]
    i = F.index(v["best_factor"])
    print("  %-9s best %.4f at factor %g; next factor value %s; number of grid points >= cap-1e-9: %d ; values: %s" % (
        k, vals[i], F[i], ("%.4f" % vals[i + 1]) if i + 1 < len(F) else "n/a", sum(x >= CAP - 1e-9 for x in vals), " ".join("%.3f" % x for x in vals)))
print("2/2**40 = %.4g ; log(1e3)/40 = %.4f; 2/2**6 = %.4f" % (2 / 2 ** 40, CAP / 40, 2 / 2 ** 6))
