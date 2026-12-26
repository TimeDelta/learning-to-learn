"""Least squares (the reviewer's replicate of the auditor's 'quadratic' family): how low do unclipped final-validation
log ratios go for the ten area-tuned seeds on 12 held-out problems, at 30 and 90 steps? (tasks-5 proposal (c), tasks-3 success test)"""
import argparse
import math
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
args = argparse.Namespace(batch=64, teacher_gain=2.0)
config = vlib.load_config()
seeds = vlib.build_seed_genomes(config.genome_config)
names = list(seeds)
factors = list(eur.LEARNING_RATE_FACTORS)
for meta_seed, held_seed in ((1000, 2_000_000), (31, 4242)):
    meta = fam.FAMILIES["quadratic"](8, meta_seed, 90, args)
    held = fam.FAMILIES["quadratic"](12, held_seed, 90, args)
    raw30, raw90 = [], []
    for s in names:
        best, best_value = None, math.inf
        for f in factors:
            tab = fam.table_from(fam.curves_for(config, scale_learning_rate(seeds[s], f), meta, 30), 30)
            value = tab["training_area"].mean()
            if value < best_value:
                best, best_value = f, value
        curves = fam.curves_for(config, scale_learning_rate(seeds[s], best), held, 90)
        raw30.append(fam.table_from(curves, 30, floor=-math.inf)["final_validation"])
        raw90.append(fam.table_from(curves, 90, floor=-math.inf)["final_validation"])
    raw30, raw90 = np.array(raw30), np.array(raw90)
    print("meta seed %d, held seed %d: 10 area-tuned seeds x 12 held-out least-squares problems" % (meta_seed, held_seed))
    for label, raw in (("30 steps", raw30), ("90 steps", raw90)):
        finite = np.isfinite(raw)
        print(
            "  %s: cells below log(1e-3) = -6.9: %3d | below log(1e-6): %3d | below log(1e-9): %3d | below log(1e-12) = -27.6: %3d | not finite (loss exactly 0): %d | minimum %.2f | of 120"
            % (label, int((raw < -CAP).sum()), int((raw < math.log(1e-6)).sum()), int((raw < math.log(1e-9)).sum()), int((raw < math.log(1e-12)).sum()), int((~finite).sum()), raw[finite].min())
        )
    # ranking of the ten seeds by the mean over problems under three treatments of the lower end, 90 steps
    clip = np.clip(raw90, -CAP, CAP).mean(1)
    floor12 = np.clip(raw90, math.log(1e-12), CAP).mean(1)
    med = np.median(np.clip(raw90, math.log(1e-12), CAP), axis=1)
    print("  90 steps, seed means with the clip at -6.9:", np.round(clip, 2).tolist())
    print("  90 steps, seed means with a floor at log(1e-12):", np.round(floor12, 2).tolist())
    print("  seeds tied at exactly -6.908 under the clip (every problem at the clip): %d of 10 ; Spearman(clip, floor 1e-12) over seeds %.2f ; Spearman(clip, median with the floor) %.2f" % (int((np.clip(raw90, -CAP, CAP) <= -CAP).all(1).sum()), vlib.rho(clip, floor12), vlib.rho(clip, med)))
    # how much of a seed's mean comes from its two most extreme problems under the 1e-12 floor
    part = np.sort(np.clip(raw90, math.log(1e-12), CAP), axis=1)[:, :2].sum(1) / np.clip(raw90, math.log(1e-12), CAP).sum(1)
    print("  share of a seed's summed log ratio contributed by its 2 lowest problems of 12, floor 1e-12: median %.2f, max %.2f" % (np.median(part), part.max()))
