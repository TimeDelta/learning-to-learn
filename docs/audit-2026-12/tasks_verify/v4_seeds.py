"""Finding tasks-5 (and the README numbers), with the repository's own score_rule / run_rule_on_problem.
cwd=/home/user/learning-to-learn, PYTHONPATH=/home/user/learning-to-learn:<this directory>"""
import math
import time
import warnings

warnings.simplefilter("ignore")
import numpy as np
import torch
from scipy.stats import wilcoxon

import evolve_update_rules as eur
import vlib
from update_rule_graph import SEED_RULES, UpdateRuleOptimizer, scale_learning_rate

torch.set_num_threads(1)
t0 = time.perf_counter()
CAP = eur.LOG_RATIO_CAP
config = vlib.load_config()
gc = config.genome_config
seeds = vlib.build_seed_genomes(gc)
names = list(seeds)
FACTORS = list(eur.LEARNING_RATE_FACTORS)
meta = eur.make_problems(8, 1000)
held = eur.make_problems(40, 2_000_000)

# ---- the repository's tuning, kept per problem ----
area = np.zeros((len(names), len(FACTORS), len(meta)))
final = np.zeros_like(area)
for si, s in enumerate(names):
    for fi, f in enumerate(FACTORS):
        score = eur.score_rule(scale_learning_rate(seeds[s], f), gc, meta, 30)
        area[si, fi], final[si, fi] = score.per_problem_training_area_log_ratio, score.per_problem_final_validation_log_ratio
best_area = area.mean(2).argmin(1)
best_final = final.mean(2).argmin(1)
print("[%4.0fs] tuned. LOG_RATIO_CAP = %.4f" % (time.perf_counter() - t0, CAP))
# cross-check against the repository's own tune_seed_learning_rates for two seeds
tuned_repo, table_repo = eur.tune_seed_learning_rates(gc, meta[:8], 30, "training_area") if False else (None, None)

print("seed       area-tuned factor (lr) | diverging tuning problems at that factor | at the next larger factor | factor under the margin rule (a)")
margin_factor = {}
for si, s in enumerate(names):
    fi = int(best_area[si])
    here = int((area[si, fi] >= CAP).sum())
    nxt = int((area[si, fi + 1] >= CAP).sum()) if fi + 1 < len(FACTORS) else -1
    # rule (a): among factors whose next larger neighbour diverges on no tuning problem, take the best
    allowed = [k for k in range(len(FACTORS)) if (area[si, k] < CAP).all() and (k + 1 >= len(FACTORS) or (area[si, k + 1] < CAP).all())]
    chosen = min(allowed, key=lambda k: area[si, k].mean())
    margin_factor[s] = chosen
    print(
        "%-10s x%-5g (lr %-7.3g) mean area %.4f | %d of 8 | %d of 8 | x%-5g mean area %.4f (cost %.4f log units)"
        % (s, FACTORS[fi], SEED_RULES[s][1] * FACTORS[fi], area[si, fi].mean(), here, nxt, FACTORS[chosen], area[si, chosen].mean(), area[si, chosen].mean() - area[si, fi].mean())
    )

# ---- held-out, 40 problems ----
def held_scores(genome, steps):
    score = eur.score_rule(genome, gc, held, steps)
    return np.array(score.per_problem_training_area_log_ratio), np.array(score.per_problem_final_validation_log_ratio)


print("\narea-tuned seeds on the 40 held-out problems (geometric mean training-area ratio, validation ratio, problems at the cap)")
rows30, rows150 = {}, {}
for si, s in enumerate(names):
    g = scale_learning_rate(seeds[s], FACTORS[best_area[si]])
    rows30[s] = held_scores(g, 30)
    rows150[s] = held_scores(g, 150)
    a30, v30 = rows30[s]
    a150, v150 = rows150[s]
    print(
        "   %-10s 30 steps: area %.3f validation %.3f capped %d %s | 150 steps: area %.3f validation %.3f capped %d %s | median log ratio @30 area %.3f val %.3f"
        % (s, math.exp(a30.mean()), math.exp(v30.mean()), int((a30 >= CAP).sum()), list(np.where(a30 >= CAP)[0]), math.exp(a150.mean()), math.exp(v150.mean()), int((a150 >= CAP).sum()), list(np.where(a150 >= CAP)[0]), np.median(a30), np.median(v30))
    )
print("[%4.0fs]" % (time.perf_counter() - t0))

# ---- momentum in detail ----
mi = names.index("momentum")
a30, v30 = rows30["momentum"]
capped = a30 >= CAP
print("\nmomentum x%g: capped on %d held-out problems %s ; geometric mean area ratio with %.3f / without %.3f ; validation with %.3f / without %.3f"
      % (FACTORS[best_area[mi]], int(capped.sum()), list(np.where(capped)[0]), math.exp(a30.mean()), math.exp(a30[~capped].mean()), math.exp(v30.mean()), math.exp(v30[~capped].mean())))
print("   on the 8 meta-training problems at that factor: capped %d" % int((area[mi, best_area[mi]] >= CAP).sum()))
# is the cap reached through a non-finite value or through a ratio above 1000?
optimizer = UpdateRuleOptimizer(scale_learning_rate(seeds["momentum"], FACTORS[best_area[mi]]), gc)
for index in np.where(capped)[0]:
    problem = held[index]
    optimizer.reset()
    parameters = {n: v.clone().requires_grad_(True) for n, v in problem.initial_parameters.items()}
    previous = torch.zeros(())
    trace = []
    reason = "finite to the end"
    for step in range(30):
        loss = eur._mean_squared_error(problem, parameters, problem.train_inputs, problem.train_targets)
        trace.append(float(loss))
        if not math.isfinite(trace[-1]):
            reason = "training loss not finite at step %d" % step
            break
        names_p = list(parameters)
        grads = torch.autograd.grad(loss, [parameters[n] for n in names_p])
        new = optimizer.step(loss.detach(), previous, [(n, parameters[n].detach()) for n in names_p], grads)
        if not all(bool(torch.isfinite(v).all()) for v in new.values()):
            reason = "parameters not finite after step %d" % step
            break
        parameters = {n: new[n].detach().requires_grad_(True) for n in names_p}
        previous = loss.detach()
    print("   problem %d (train n %d, d %d): %s ; training loss trace %s" % (index, problem.train_inputs.shape[0], problem.train_inputs.shape[1], reason, ["%.3g" % v for v in trace[:8]] + ["..."] + ["%.3g" % v for v in trace[-3:]]))
# momentum under the margin rule
g = scale_learning_rate(seeds["momentum"], FACTORS[margin_factor["momentum"]])
a, v = held_scores(g, 30)
print("   momentum under rule (a), x%g: held-out capped %d ; area %.3f validation %.3f" % (FACTORS[margin_factor["momentum"]], int((a >= CAP).sum()), math.exp(a.mean()), math.exp(v.mean())))
# every seed under the margin rule: held-out divergences and area
print("\nrule (a) applied to every seed: held-out 40 problems at 30 and 150 steps")
for si, s in enumerate(names):
    k = margin_factor[s]
    if k == best_area[si]:
        a30, v30 = rows30[s]
        a150, v150 = rows150[s]
        tag = "(unchanged)"
    else:
        g = scale_learning_rate(seeds[s], FACTORS[k])
        a30, v30 = held_scores(g, 30)
        a150, v150 = held_scores(g, 150)
        tag = "(was x%g)" % FACTORS[best_area[si]]
    print("   %-10s x%-5g %-12s 30: area %.3f val %.3f capped %d | 150: area %.3f val %.3f capped %d" % (s, FACTORS[k], tag, math.exp(a30.mean()), math.exp(v30.mean()), int((a30 >= CAP).sum()), math.exp(a150.mean()), math.exp(v150.mean()), int((a150 >= CAP).sum())))
print("[%4.0fs]" % (time.perf_counter() - t0))

# ---- fine grid around the coarse optimum (training area, meta-training problems) ----
print("\nfine grid (10^(k/6), k = -2..2) around the coarse optimum, training area on the 8 meta-training problems")
fine_best = {}
for si, s in enumerate(names):
    base = FACTORS[best_area[si]]
    values = {base: area[si, best_area[si]].mean()}
    for k in (-2, -1, 1, 2):
        f = base * 10 ** (k / 6)
        values[f] = eur.score_rule(scale_learning_rate(seeds[s], f), gc, meta, 30).training_area_log_ratio
    fb = min(values, key=values.get)
    fine_best[s] = fb
    print("   %-10s coarse x%-6g %.4f | fine x%-8.4g %.4f | gain %.4f" % (s, base, values[base], fb, values[fb], values[base] - values[fb]))
fb = fine_best["adabelief"]
a30, v30 = held_scores(scale_learning_rate(seeds["adabelief"], fb), 30)
a150, v150 = held_scores(scale_learning_rate(seeds["adabelief"], fb), 150)
print("   AdaBelief at its fine-grid factor x%g on 40 held-out: area %.3f (30 steps) %.3f (150 steps)" % (fb, math.exp(a30.mean()), math.exp(a150.mean())))
print("   README run 0 gap evolved vs AdaBelief at 30 steps: log(0.651/0.595) = %.3f" % math.log(0.651 / 0.595))
print("[%4.0fs] done" % (time.perf_counter() - t0))
