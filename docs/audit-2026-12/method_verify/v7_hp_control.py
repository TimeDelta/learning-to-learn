"""Verifier's own hyperparameter control for standard AdaBelief (graph of the repository's builder, unchanged).

    v7_hp_control.py RUN TRIALS SEARCH_SEED

Random search over (lr, beta1, beta2) on the meta-training problems, selection by the script's rule (valid, lowest
area), comparison on held-out with the grid-tuned AdaBelief (base_run{RUN}.pkl) and, for run 0, with the lead's
evolved genome. Different RNG and sampling ranges from the auditor's e8 script."""
import itertools
import math
import pickle
import sys
import time

from vc import *
from scipy.stats import wilcoxon

run, trials_n, search_seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
seed_like_main(run)
config = new_config()
gc = config.genome_config
meta, held = problems_like_main(run)
base = pickle.load(open(os.path.join(OUT, f"base_run{run}.pkl"), "rb"))
seeds = urg.build_seed_genomes(gc)
key_counter = itertools.count(5000)


def adabelief(lr, beta1, beta2, eps=1e-8):
    b = urg._RuleBuilder(gc, next(key_counter), itertools.count(20_000))
    direction = urg._adam_direction(b, beta1, beta2, eps, centered=True)
    b.output("parameter_update", [], learning_rate_inputs=[(direction, -lr)])
    return b.finish()


def shape(genome):
    """Key-independent multiset of (activation, aggregation, bias, sorted incoming weights) per required node."""
    req = urg.required_node_keys(genome)
    out = []
    for k in req:
        n = genome.nodes[k]
        out.append((n.activation, n.aggregation, round(n.bias, 12), tuple(sorted(round(c.weight, 12) for (s, t), c in genome.connections.items() if t == k and c.enabled))))
    return sorted(out)


factor = base["table"]["adabelief"]["best_factor"]
lr0 = urg.SEED_RULES["adabelief"][1] * factor
grid = adabelief(lr0, 0.9, 0.999)
s_grid = eur.score_rule(grid, gc, meta, 30)
print(f"run {run}: grid-tuned AdaBelief factor {factor} lr {lr0}; my rebuilt genome has the seed's shape: {shape(grid) == shape(base['tuned']['adabelief'])};"
      f" meta area {s_grid.training_area_log_ratio:+.6f} vs tuned seed {base['meta']['adabelief'][0]:+.6f} (equal: {s_grid.training_area_log_ratio == base['meta']['adabelief'][0]})")
rng = np.random.default_rng(search_seed)
trials = [(lr0, 0.9, 0.999)]
while len(trials) < trials_n:
    trials.append((10 ** rng.uniform(math.log10(0.003), math.log10(0.3)), 1 - 10 ** rng.uniform(-1.3, -0.1), 1 - 10 ** rng.uniform(-3.3, -0.3)))
t0 = time.perf_counter()
rows = []
for lr, b1, b2 in trials:
    s = eur.score_rule(adabelief(lr, b1, b2), gc, meta, 30)
    rows.append((s.training_area_log_ratio if s.valid else float("inf"), s.training_area_log_ratio, s.final_validation_log_ratio, lr, b1, b2))
ranked = sorted(rows)
print("   %d evaluations in %.0fs, valid %d; top 3 (meta area, meta final, lr, beta1, beta2):" % (len(rows), time.perf_counter() - t0, sum(math.isfinite(r[0]) for r in rows)))
for r in ranked[:3]:
    print("      %+.4f %+.4f lr=%.4g beta1=%.3f beta2=%.4f" % r[1:])
best = ranked[0]
control = adabelief(best[3], best[4], best[5])
rules = {"control": control}
if run == 0:
    rules["evolved"] = pickle.load(open("/tmp/claude-0/s/053510900313/scratchpad/baseline_run0/best_genome.pkl", "rb"))
    aud = pickle.load(open("/tmp/claude-0/s/053510900313/scratchpad/audit/method/hp_control_run0_stage2.pkl", "rb"))["best"]
    rules["auditor240"] = adabelief(aud[1], aud[2], aud[3], aud[4])
    sa = eur.score_rule(rules["auditor240"], gc, meta, 30)
    print("   auditor's 240-evaluation setting lr=%.4g beta1=%.4f beta2=%.4f eps=%.3g: my meta area %+.4f (auditor %+.4f), meta final %+.4f valid %s" % (aud[1], aud[2], aud[3], aud[4], sa.training_area_log_ratio, aud[0], sa.final_validation_log_ratio, sa.valid))
README = {0: {30: 0.595, 150: 0.233}, 1: {30: 0.715, 150: 0.602}, 2: {30: 0.579, 150: 0.253}}[run]
boot_rng = np.random.default_rng(7)


def compare(label, x, y):
    d = x - y
    boot = np.array([d[boot_rng.integers(0, len(d), len(d))].mean() for _ in range(20000)])
    p = wilcoxon(x, y).pvalue if np.any(d != 0) else 1.0
    print("      %-34s first lower on %2d/%d, mean log difference %+.4f, bootstrap 95%% [%+.4f, %+.4f], Wilcoxon p = %.3g" % (label, int((d < 0).sum()), len(d), d.mean(), np.quantile(boot, 0.025), np.quantile(boot, 0.975), p))


out = {}
for steps in (30, 150):
    sc = {name: eur.score_rule(g, gc, held, steps) for name, g in rules.items()}
    out[steps] = {name: (np.array(s.per_problem_training_area_log_ratio), np.array(s.per_problem_final_validation_log_ratio)) for name, s in sc.items()}
    ga, gf = base["res"][steps]["adabelief"]["area"], base["res"][steps]["adabelief"]["final"]
    print("   held-out %d steps: grid-tuned AdaBelief area %.4f val %.4f | README evolved area %.3f" % (steps, gm(ga), gm(gf), README[steps]))
    for name, (a, f) in out[steps].items():
        print("      %-10s area %.4f val %.4f capped %d" % (name, gm(a), gm(f), int((a >= eur.LOG_RATIO_CAP - 1e-9).sum())))
    compare("control vs grid (area)", out[steps]["control"][0], ga)
    if run == 0:
        ev = out[steps]["evolved"]
        gap = ga.mean() - ev[0].mean()
        for name in ("control", "auditor240"):
            compare(f"evolved vs {name} (area)", ev[0], out[steps][name][0])
            compare(f"evolved vs {name} (validation)", ev[1], out[steps][name][1])
            print("      share of grid->evolved area gap closed by %s: %.0f%%" % (name, 100 * (ga.mean() - out[steps][name][0].mean()) / gap))
        compare("auditor240 vs grid (area)", out[steps]["auditor240"][0], ga)
        compare("evolved vs grid (area)", ev[0], ga)
pickle.dump(dict(rows=rows, best=best, out=out), open(os.path.join(OUT, f"hp_run{run}_n{trials_n}_s{search_seed}.pkl"), "wb"))
