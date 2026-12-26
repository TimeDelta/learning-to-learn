"""tasks-2 title: is training area anti-correlated with final validation 'among the best rules' when the rule set is every
valid seed x learning-rate factor (not only the neighbourhood of the tuned factor)? Spearman among the k best by training area.
usage: v12_topk.py FAMILY"""
import argparse
import sys
import time
import warnings

warnings.simplefilter("ignore")
import numpy as np
import torch

import evolve_update_rules as eur
import v6_families as fam
import vlib
from update_rule_graph import scale_learning_rate

torch.set_num_threads(1)
CAP = vlib.CAP
family = sys.argv[1]
args = argparse.Namespace(batch=64, teacher_gain=2.0)
T, TL = 30, 90
t0 = time.perf_counter()
config = vlib.load_config()
seeds = vlib.build_seed_genomes(config.genome_config)
names = list(seeds)
factors = list(eur.LEARNING_RATE_FACTORS)
meta = fam.FAMILIES[family](8, 1000, TL, args)
held = fam.FAMILIES[family](12, 2_000_000, TL, args)
rows = []
for s in names:
    for f in factors:
        g = scale_learning_rate(seeds[s], f)
        m = fam.table_from(fam.curves_for(config, g, meta, T), T)
        if not (m["final_validation"].mean() < 0 and (m["final_validation"] < CAP).all()):
            continue
        h = fam.table_from(fam.curves_for(config, g, held, T), T)
        rows.append(("%s x%g" % (s, f), m["training_area"].mean(), m["final_validation"].mean(), h["final_validation"].mean()))
area = np.array([r[1] for r in rows])
final = np.array([r[2] for r in rows])
truth = np.array([r[3] for r in rows])
order = np.argsort(area)
print("%s: %d valid seed x factor variants [%.0fs]" % (family, len(rows), time.perf_counter() - t0))
print("  all: Spearman(area, final validation) on meta-training %.2f ; Spearman(area, held-out final validation) %.2f" % (vlib.rho(area, final), vlib.rho(area, truth)))
for k in (10, 15, 20, 30, len(rows) // 2):
    top = order[:k]
    print("  best %2d by training area: Spearman(area, final validation) %.2f ; with held-out final validation %.2f ; members %s" % (k, vlib.rho(area[top], final[top]), vlib.rho(area[top], truth[top]), ", ".join(rows[i][0] for i in top[:10]) if k == 10 else ""))
pick = int(order[0])
print("  best-area rule %s: held-out rank %d of %d, regret %.3f ; best held-out rule %s" % (rows[pick][0], int((truth < truth[pick]).sum()) + 1, len(rows), truth[pick] - truth.min(), rows[int(np.argmin(truth))][0]))
# per seed: does the area-best factor differ from the validation-best factor, and in which direction?
for s in names:
    idx = [i for i, r in enumerate(rows) if r[0].startswith(s + " x")]
    if idx:
        a = min(idx, key=lambda i: area[i])
        v = min(idx, key=lambda i: truth[i])
        print("    %-10s best by area %-16s best by held-out validation %-16s held-out cost of tuning by area %.3f" % (s, rows[a][0], rows[v][0], truth[a] - truth[v]))
