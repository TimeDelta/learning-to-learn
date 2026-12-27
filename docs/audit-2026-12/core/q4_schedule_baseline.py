"""Is the evolved rules' gain a step-size schedule? Adam / AdaBelief seeds with an explicit lr * step**p factor,
learning rate tuned on the same grid and meta-training problems as the seeds (tune_seed_learning_rates logic).

Needs dynamics_weights_only_g10_s0.pkl (q3_evolve_dynamics.py weights_only 10 0) for the comparison row.
Run:  cd /home/user/learning-to-learn && PYTHONDONTWRITEBYTECODE=1 /home/user/.venvs/ltl/bin/python \
        /tmp/claude-0/s/053510900313/scratchpad/audit/core/q4_schedule_baseline.py
"""
import itertools, os, pickle, sys
import numpy as np
S = "/tmp/claude-0/s/053510900313/scratchpad/audit/core"
sys.path.insert(0, S)
from common import make_config
from scipy.stats import wilcoxon
import evolve_update_rules as eur
import update_rule_graph as urg
config = make_config(); gc = config.genome_config
urg.build_seed_genomes(gc)
tuned = pickle.load(open(os.path.join(S, "tuned_pipeline8.pkl"), "rb"))
meta = eur.make_problems(8, random_seed=1_000)
held_out = eur.make_problems(40, random_seed=2_000_000)

def scheduled(centered, power_activation, key):
    b = urg._RuleBuilder(gc, key, itertools.count(20_000 * key))
    direction = urg._adam_direction(b, 0.9, 0.999, 1e-8, centered=centered)
    schedule = b.node([("step", 1.0)], activation=power_activation)      # sqrt(step) or step
    scaled = b.node([(direction, 1.0), (schedule, 1.0)], aggregation="product")
    b.output("parameter_update", [], learning_rate_inputs=[(scaled, -0.001)])
    return b.finish()

candidates = {"adam * sqrt(step)": scheduled(False, "sqrt", 1), "adabelief * sqrt(step)": scheduled(True, "sqrt", 2),
              "adam * step": scheduled(False, "identity", 3), "adabelief * step": scheduled(True, "identity", 4)}
rules = {"adabelief (tuned seed)": tuned["adabelief"], "adam (tuned seed)": tuned["adam"]}
for name, genome in candidates.items():
    results = {f: eur.score_rule(urg.scale_learning_rate(genome, f), gc, meta, 30).training_area_log_ratio for f in eur.LEARNING_RATE_FACTORS}
    best = min(results, key=results.get)
    rules[f"{name} (factor {best})"] = urg.scale_learning_rate(genome, best)
    print(f"  {name:24s} best factor {best:6g}: meta-train area log ratio {results[best]:.4f}   (tuned adabelief seed: -0.2791)")
for label, path in (("weights-only evolution, 10 gen, seed 0", "dynamics_weights_only_g10_s0.pkl"),):
    rules[label] = pickle.load(open(os.path.join(S, path), "rb"))["best"]
for steps in (30, 150):
    scores = {name: eur.score_rule(g, gc, held_out, steps) for name, g in rules.items()}
    base = np.array(scores["adabelief (tuned seed)"].per_problem_training_area_log_ratio)
    print(f"held-out, {steps} steps, 40 problems:")
    for name, score in scores.items():
        area = np.array(score.per_problem_training_area_log_ratio)
        extra = ""
        if name != "adabelief (tuned seed)":
            p = wilcoxon(area, base).pvalue if np.any(area != base) else 1.0
            extra = f"   faster than tuned adabelief on {int((area < base).sum())}/40 (p={p:.3g})"
        print(f"  {name:40s} area={np.exp(score.training_area_log_ratio):.4f} validation={np.exp(score.final_validation_log_ratio):.4f}{extra}")
