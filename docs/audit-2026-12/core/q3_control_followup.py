"""Follow-up to q3_evolve_dynamics.py: (1) the returned rules at the 150-step horizon of the README table,
(2) how far a finer one-dimensional learning-rate grid alone takes the AdaBelief seed.

Needs the pickles written by q3_evolve_dynamics.py (full 5 0, full 5 1, weights_only 5 1, weights_only 10 0).
Run:  cd /home/user/learning-to-learn && PYTHONDONTWRITEBYTECODE=1 /home/user/.venvs/ltl/bin/python \
        /tmp/claude-0/s/053510900313/scratchpad/audit/core/q3_control_followup.py
"""
import os, pickle, sys, time
import numpy as np
S = "/tmp/claude-0/s/053510900313/scratchpad/audit/core"
sys.path.insert(0, S)
from common import make_config
import evolve_update_rules as eur
import update_rule_graph as urg
from scipy.stats import wilcoxon
config = make_config(); gc = config.genome_config
seeds = urg.build_seed_genomes(gc)
tuned = pickle.load(open(os.path.join(S, "tuned_pipeline8.pkl"), "rb"))
meta_train = eur.make_problems(8, random_seed=1_000)
held_out = eur.make_problems(40, random_seed=2_000_000)

print("(2) AdaBelief seed, learning-rate factor on a finer grid (meta-train area log ratio, 30 steps):")
results = {}
for factor in (15, 20, 25, 30, 35, 40, 50, 60, 80):
    results[factor] = eur.score_rule(urg.scale_learning_rate(seeds["adabelief"], factor), gc, meta_train, 30).training_area_log_ratio
print("   " + "  ".join(f"{f}: {v:.4f}" for f, v in results.items()))
best = min(results, key=results.get)
fine = urg.scale_learning_rate(seeds["adabelief"], best)
rules = {"adabelief, grid factor 30": tuned["adabelief"], f"adabelief, finer-grid factor {best}": fine}
for label, path in (("weights-only, 10 generations, seed 0", "dynamics_weights_only_g10_s0.pkl"),
                    ("weights-only, 5 generations, seed 1", "dynamics_weights_only_g5_s1.pkl"),
                    ("full config, 5 generations, seed 0", "dynamics_full_g5_s0.pkl"),
                    ("full config, 5 generations, seed 1", "dynamics_full_g5_s1.pkl")):
    rules[label] = pickle.load(open(os.path.join(S, path), "rb"))["best"]
for steps in (30, 150):
    start = time.perf_counter()
    scores = {name: eur.score_rule(g, gc, held_out, steps) for name, g in rules.items()}
    base = np.array(scores["adabelief, grid factor 30"].per_problem_training_area_log_ratio)
    print(f"\n(1) held-out, {steps} steps, 40 problems ({time.perf_counter() - start:.0f}s):")
    for name, score in scores.items():
        area = np.array(score.per_problem_training_area_log_ratio)
        line = f"   {name:40s} area={np.exp(score.training_area_log_ratio):.4f} validation={np.exp(score.final_validation_log_ratio):.4f}"
        if name != "adabelief, grid factor 30":
            p = wilcoxon(area, base).pvalue if np.any(area != base) else 1.0
            line += f"   faster than grid-tuned adabelief on {int((area < base).sum())}/40 (p={p:.3g})"
        print(line)
