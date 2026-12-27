"""How much do the rank correlations of finding tasks-2 depend on the rule set?
Same seed variants as the auditor's set (tuned factor, its grid neighbours, the validation-tuned factor), with K different
draws of the 12 two-mutation children, plus the set of all valid seed x factor variants.
usage: v7_rulesets.py FAMILY [K]"""
import math
import sys
import time
import warnings

warnings.simplefilter("ignore")
import argparse

import numpy as np
import torch

import evolve_update_rules as eur
import v6_families as fam
import vlib
from update_rule_graph import scale_learning_rate

torch.set_num_threads(1)
CAP = vlib.CAP
family = sys.argv[1]
K = int(sys.argv[2]) if len(sys.argv) > 2 else 5
meta_seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
held_seed = int(sys.argv[4]) if len(sys.argv) > 4 else 2_000_000
args = argparse.Namespace(batch=64, teacher_gain=2.0)
T, TL = 30, 90
t0 = time.perf_counter()
config = vlib.load_config()
seeds = vlib.build_seed_genomes(config.genome_config)
names = list(seeds)
factors = list(eur.LEARNING_RATE_FACTORS)
S, F = len(names), len(factors)
meta = fam.FAMILIES[family](8, meta_seed, TL, args)
held = fam.FAMILIES[family](12, held_seed, TL, args)

tuning = {k: np.full((S, F, len(meta)), CAP) for k in vlib.OBJECTIVES}
genomes = {}
for si, s in enumerate(names):
    for fi, f in enumerate(factors):
        genomes[(si, fi)] = scale_learning_rate(seeds[s], f)
        tab = fam.table_from(fam.curves_for(config, genomes[(si, fi)], meta, T), T)
        for k in vlib.OBJECTIVES:
            tuning[k][si, fi] = tab[k]
best_a = tuning["training_area"].mean(2).argmin(1)
best_v = tuning["final_validation"].mean(2).argmin(1)
print("[%4.0fs] %s tuned (meta seed %d, held seed %d)" % (time.perf_counter() - t0, family, meta_seed, held_seed), flush=True)


def held_table(genome):
    return fam.table_from(fam.curves_for(config, genome, held, T), T)


base = []  # the auditor's seed variants
everything = []  # every valid seed x factor
for si, s in enumerate(names):
    chosen = sorted({max(0, best_a[si] - 1), int(best_a[si]), min(F - 1, best_a[si] + 1), int(best_v[si])})
    for fi in range(F):
        m = {k: tuning[k][si, fi] for k in vlib.OBJECTIVES}
        valid = m["final_validation"].mean() < 0 and (m["final_validation"] < CAP).all()
        if fi in chosen or valid:
            entry = dict(label="%s x%g" % (s, factors[fi]), meta=m, held=held_table(genomes[(si, fi)]))
            if fi in chosen:
                base.append(entry)
            if valid:
                everything.append(entry)
tuned_area = []
for si, s in enumerate(names):
    g = scale_learning_rate(seeds[s], factors[best_a[si]])
    g.seed_name = s
    tuned_area.append(g)
print("[%4.0fs] seed variants: %d in the auditor-style set, %d valid seed x factor variants" % (time.perf_counter() - t0, len(base), len(everything)), flush=True)


def stats(rules):
    n = len(rules)
    mm = {k: np.array([r["meta"][k].mean() for r in rules]) for k in vlib.OBJECTIVES}
    truth = np.array([r["held"]["final_validation"].mean() for r in rules])
    top = np.argsort(mm["training_area"])[: n // 2]
    out = dict(n=n, C=vlib.rho(mm["training_area"], mm["final_validation"]), C_top=vlib.rho(mm["training_area"][top], mm["final_validation"][top]))
    for k in vlib.OBJECTIVES:
        pick = int(np.argmin(mm[k]))
        out[k] = (vlib.rho(mm[k], truth), vlib.rho(mm[k][top], truth[top]), int((truth < truth[pick]).sum()) + 1, float(truth[pick] - truth.min()), rules[pick]["label"])
    return out


def show(label, st):
    print(
        "%-26s n=%2d | C %.2f [top %.2f] | D area %.2f [%.2f] pick rank %2d regret %.3f (%s) | D final %.2f [%.2f] rank %2d regret %.3f | D val-area %.2f rank %2d | D best-val %.2f [%.2f] rank %2d regret %.3f"
        % (label, st["n"], st["C"], st["C_top"], *st["training_area"][:4], st["training_area"][4], *st["final_validation"][:4], st["validation_area"][0], st["validation_area"][2], *st["best_validation"][:4]),
        flush=True,
    )


show("seed variants only", stats(base))
show("all valid seed x factor", stats(everything))
collected = []
for child_seed in range(100, 100 + K):
    rules = list(base)
    kept = 0
    for j, child in enumerate(vlib.two_mutation_children(config, tuned_area, 24, seed=child_seed, mutations=2)):
        si = j % S
        tab = fam.table_from(fam.curves_for(config, child, meta, T), T)
        if len(tab["final_validation"]) != len(meta):
            continue
        valid = tab["final_validation"].mean() < 0 and (tab["final_validation"] < CAP).all()
        distinct = abs(tab["training_area"].mean() - tuning["training_area"][si, best_a[si]].mean()) > 1e-9 or abs(tab["final_validation"].mean() - tuning["final_validation"][si, best_a[si]].mean()) > 1e-9
        if valid and distinct and kept < 12:
            kept += 1
            rules.append(dict(label="child%d of %s" % (j, names[si]), meta=tab, held=held_table(child)))
    st = stats(rules)
    collected.append(st)
    show("with children, seed %d" % child_seed, st)
arr = lambda f: np.array([f(s) for s in collected])  # noqa: E731
print(
    "over %d child draws: C %.2f..%.2f (mean %.2f) ; C top half %.2f..%.2f (mean %.2f) ; D area %.2f..%.2f (mean %.2f) ; D final %.2f..%.2f (mean %.2f) ; D best-val %.2f..%.2f (mean %.2f) ; rank of the best-training-area rule %d..%d ; its regret %.3f..%.3f"
    % (
        K,
        arr(lambda s: s["C"]).min(), arr(lambda s: s["C"]).max(), arr(lambda s: s["C"]).mean(),
        arr(lambda s: s["C_top"]).min(), arr(lambda s: s["C_top"]).max(), arr(lambda s: s["C_top"]).mean(),
        arr(lambda s: s["training_area"][0]).min(), arr(lambda s: s["training_area"][0]).max(), arr(lambda s: s["training_area"][0]).mean(),
        arr(lambda s: s["final_validation"][0]).min(), arr(lambda s: s["final_validation"][0]).max(), arr(lambda s: s["final_validation"][0]).mean(),
        arr(lambda s: s["best_validation"][0]).min(), arr(lambda s: s["best_validation"][0]).max(), arr(lambda s: s["best_validation"][0]).mean(),
        arr(lambda s: s["training_area"][2]).min(), arr(lambda s: s["training_area"][2]).max(),
        arr(lambda s: s["training_area"][3]).min(), arr(lambda s: s["training_area"][3]).max(),
    )
)
print("[%4.0fs] done" % (time.perf_counter() - t0))
