"""E8b: second stage of the AdaBelief hyperparameter control: 180 more evaluations (local random search around the
five best stage-1 settings, now also over epsilon). Total 240 evaluations = 10% of the 2400 of one evolution run."""
import itertools
import math
import pickle
import random as pyrandom
import time

from common import *
from scipy.stats import wilcoxon
from update_rule_graph import _adam_direction, _RuleBuilder, build_seed_genomes, rule_complexity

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


stage1 = pickle.load(open(os.path.join(SCRATCH, "hp_control_run0_b60.pkl"), "rb"))
pool = [(r[0], r[3], r[4], r[5], 1e-8) for r in sorted(stage1["results"])[:5]]
rng = pyrandom.Random(7)
t0 = time.perf_counter()
evaluations = 0
for round_index in range(6):
    children = []
    for _ in range(30):
        _, lr, b1, b2, eps = rng.choice(pool)
        lr = lr * math.exp(rng.gauss(0, 0.25))
        b1 = 1 - min(0.9, max(0.02, (1 - b1) * math.exp(rng.gauss(0, 0.3))))
        b2 = 1 - min(0.9, max(0.0005, (1 - b2) * math.exp(rng.gauss(0, 0.4))))
        eps = 10 ** rng.uniform(-8, -1) if rng.random() < 0.3 else min(0.3, eps * math.exp(rng.gauss(0, 0.7)))
        s = eur.score_rule(adabelief(lr, b1, b2, eps), config.genome_config, meta, 30)
        evaluations += 1
        children.append((s.training_area_log_ratio if s.valid else float("inf"), lr, b1, b2, eps))
    pool = sorted(pool + children)[:5]
    print("round %d: best meta area %+.4f  lr=%.4g beta1=%.3f beta2=%.4f eps=%.2g  (%.0fs)" % (round_index, *pool[0], time.perf_counter() - t0))
best = pool[0]
print("stage-2 evaluations: %d (total with stage 1: %d)" % (evaluations, evaluations + 60))
tuned_hp = adabelief(*best[1:])
grid = adabelief(0.03, 0.9, 0.999)
evolved = pickle.load(open("/tmp/claude-0/s/053510900313/scratchpad/baseline_run0/best_genome.pkl", "rb"))
rules = {"adabelief, lr grid (repository baseline)": grid, "adabelief, 4 hyperparameters, 240 evaluations": tuned_hp, "evolved (40 generations, 2400 evaluations)": evolved}
out = {}
for steps in (30, 150):
    scores = {name: eur.score_rule(g, config.genome_config, held, steps) for name, g in rules.items()}
    out[steps] = {name: (s.per_problem_training_area_log_ratio, s.per_problem_final_validation_log_ratio) for name, s in scores.items()}
    print(f"held-out, {steps} steps:")
    for name, s in scores.items():
        print(f"   {name:46s} area ratio {math.exp(s.training_area_log_ratio):.4f} validation ratio {math.exp(s.final_validation_log_ratio):.4f}"
              f" capped {sum(1 for v in s.per_problem_training_area_log_ratio if v >= eur.LOG_RATIO_CAP - 1e-9)}")
    names = list(rules)
    ev, hp, gr = (np.array(scores[n].per_problem_training_area_log_ratio) for n in (names[2], names[1], names[0]))
    evf, hpf = (np.array(scores[n].per_problem_final_validation_log_ratio) for n in (names[2], names[1]))
    print("   evolved vs hyperparameter-tuned AdaBelief: evolved faster on %d/40, mean log-ratio difference %+.4f, two-sided Wilcoxon p = %.3g;"
          " evolved lower validation on %d/40 (p = %.3g)" % (int((ev < hp).sum()), float((ev - hp).mean()), wilcoxon(ev, hp).pvalue,
                                                              int((evf < hpf).sum()), wilcoxon(evf, hpf).pvalue))
    print("   share of the (grid-tuned AdaBelief -> evolved) gap closed: %.0f%%" % (100 * float(gr.mean() - hp.mean()) / float(gr.mean() - ev.mean())))
pickle.dump(dict(best=best, out=out), open(os.path.join(SCRATCH, "hp_control_run0_stage2.pkl"), "wb"))
