"""E8: control for 'new structure' versus 'more constants tuned'.
Standard AdaBelief (unchanged graph, built by update_rule_graph._adam_direction) with (learning rate, beta1, beta2)
chosen by random search on the 8 meta-training problems of run 0 (training area, must be valid), then compared on
the 40 held-out problems with (a) AdaBelief tuned on the repository's 10-point learning-rate grid and
(b) the rule returned by the 40-generation run (the lead's reproduction, loaded read-only)."""
import itertools
import math
import pickle
import random as pyrandom
import sys
import time

from common import *
from scipy.stats import wilcoxon
from update_rule_graph import OUTPUT_NAMES, _adam_direction, _RuleBuilder, build_seed_genomes, rule_complexity

BUDGET = int(sys.argv[1]) if len(sys.argv) > 1 else 60
run = 0
config = make_config()
seed_all(run)
meta = eur.make_problems(8, random_seed=1000 + run)
held = eur.make_problems(40, random_seed=2_000_000 + run)
build_seed_genomes(config.genome_config)
counter = itertools.count(1000)


def adabelief(lr, beta1, beta2, eps=1e-8):
    builder = _RuleBuilder(config.genome_config, next(counter), itertools.count(10_000))
    direction = _adam_direction(builder, beta1, beta2, eps, centered=True)
    builder.output("parameter_update", [], learning_rate_inputs=[(direction, -lr)])
    return builder.finish()


rng = pyrandom.Random(20261225)
t0 = time.perf_counter()
trials = [(0.03, 0.9, 0.999)]  # the repository's tuned AdaBelief (factor 30 on lr 0.001)
while len(trials) < BUDGET:
    lr = 10 ** rng.uniform(math.log10(0.005), math.log10(0.3))
    beta1 = rng.choice([0.3, 0.5, 0.7, 0.8, 0.9, 0.95])
    beta2 = 1.0 - 10 ** rng.uniform(-3.3, -0.3)
    trials.append((lr, beta1, beta2))
results = []
for lr, beta1, beta2 in trials:
    s = eur.score_rule(adabelief(lr, beta1, beta2), config.genome_config, meta, 30)
    results.append((s.training_area_log_ratio if s.valid else float("inf"), s.training_area_log_ratio, s.final_validation_log_ratio, lr, beta1, beta2))
print("random search over (lr, beta1, beta2): %d evaluations in %.1fs; valid %d" % (len(trials), time.perf_counter() - t0, sum(1 for r in results if math.isfinite(r[0]))))
print("repository-tuned AdaBelief on meta-training: area %+.4f final %+.4f" % (results[0][1], results[0][2]))
ranked = sorted(results)
for r in ranked[:5]:
    print("   meta area %+.4f final %+.4f  lr=%.4g beta1=%.2f beta2=%.4f" % (r[1], r[2], r[3], r[4], r[5]))
best = ranked[0]
tuned_hp = adabelief(best[3], best[4], best[5])
grid = adabelief(0.03, 0.9, 0.999)
evolved = pickle.load(open("/tmp/claude-0/s/053510900313/scratchpad/baseline_run0/best_genome.pkl", "rb"))
print("complexity: hyperparameter-tuned AdaBelief %d, evolved %d" % (rule_complexity(tuned_hp), rule_complexity(evolved)))
rules = {"adabelief, lr grid (repository baseline)": grid, "adabelief, (lr, beta1, beta2) random search": tuned_hp, "evolved (40 generations)": evolved}
out = {}
for steps in (30, 150):
    scores = {name: eur.score_rule(g, config.genome_config, held, steps) for name, g in rules.items()}
    out[steps] = {name: (s.per_problem_training_area_log_ratio, s.per_problem_final_validation_log_ratio) for name, s in scores.items()}
    print(f"held-out, {steps} steps:")
    for name, s in scores.items():
        print(f"   {name:44s} area ratio {math.exp(s.training_area_log_ratio):.4f} validation ratio {math.exp(s.final_validation_log_ratio):.4f}"
              f" capped {sum(1 for v in s.per_problem_training_area_log_ratio if v >= eur.LOG_RATIO_CAP - 1e-9)}")
    ev = np.array(scores["evolved (40 generations)"].per_problem_training_area_log_ratio)
    hp = np.array(scores["adabelief, (lr, beta1, beta2) random search"].per_problem_training_area_log_ratio)
    gr = np.array(scores["adabelief, lr grid (repository baseline)"].per_problem_training_area_log_ratio)
    evf = np.array(scores["evolved (40 generations)"].per_problem_final_validation_log_ratio)
    hpf = np.array(scores["adabelief, (lr, beta1, beta2) random search"].per_problem_final_validation_log_ratio)
    print("   evolved vs hyperparameter-tuned AdaBelief: evolved faster on %d/40, mean log-ratio difference %+.4f, two-sided Wilcoxon p = %.3g;"
          " evolved lower validation on %d/40 (p = %.3g)" % (int((ev < hp).sum()), float((ev - hp).mean()), wilcoxon(ev, hp).pvalue,
                                                              int((evf < hpf).sum()), wilcoxon(evf, hpf).pvalue))
    print("   hyperparameter-tuned vs grid-tuned AdaBelief: faster on %d/40, mean log-ratio difference %+.4f, p = %.3g" % (
        int((hp < gr).sum()), float((hp - gr).mean()), wilcoxon(hp, gr).pvalue))
    gap = float(gr.mean() - ev.mean())
    print("   share of the (grid-tuned AdaBelief -> evolved) gap closed by tuning beta1 and beta2 as well: %.0f%%" % (100 * float(gr.mean() - hp.mean()) / gap))
pickle.dump(dict(results=results, out=out, best=best), open(os.path.join(SCRATCH, f"hp_control_run0_b{BUDGET}.pkl"), "wb"))
