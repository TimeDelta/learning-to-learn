"""Reviewer's own prototypes of the task families of findings tasks-2/3/4/5 and the same measurements.
Written from the descriptions in the findings, not copied from the auditor's q3_prototypes.py.

cwd=/home/user/learning-to-learn, PYTHONPATH=/home/user/learning-to-learn:<this directory>
  python v6_families.py --family quadratic [--meta-seed 1000 --held-seed 2000000 --child-seed 5]
"""
import argparse
import json
import math
import sys
import time
import warnings

warnings.simplefilter("ignore")
import numpy as np
import torch

import evolve_update_rules as eur
import vlib
from update_rule_graph import SEED_RULES, UpdateRuleOptimizer, scale_learning_rate

torch.set_num_threads(1)
CAP = vlib.CAP
BATCH = 64
VAL_N = 1000
F32 = torch.float32


def t32(a):
    return torch.tensor(np.asarray(a), dtype=F32)


def stream(X, Y, batch):
    return lambda step: (X[step * batch : (step + 1) * batch], Y[step * batch : (step + 1) * batch])


def fixed(X, Y):
    return lambda step: (X, Y)


# ------------------------------------------------------------------------------------------------
def regression_fixed(count, seed, pool_steps, args):
    out = []
    for p in eur.make_problems(count, seed):
        names = list(p.initial_parameters.keys())
        shapes = [p.initial_parameters[n].shape for n in names]
        theta0 = torch.cat([p.initial_parameters[n].reshape(-1) for n in names])
        out.append(
            vlib.VProblem(
                vlib.module_forward(p.model, names, shapes),
                theta0,
                torch.nn.functional.mse_loss,
                fixed(p.train_inputs, p.train_targets),
                p.validation_inputs,
                p.validation_targets,
                info=dict(n_train=int(p.train_inputs.shape[0]), d=int(p.train_inputs.shape[1])),
            )
        )
    return out


def regression_stream(count, seed, pool_steps, args):
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed + 17)
    out = []
    for _ in range(count):
        par = dict(latent=int(rng.integers(1, 11)), observed=int(rng.integers(1, 11)))
        par["p_in"] = rng.standard_normal((par["latent"], par["observed"]))
        par["p_out"] = rng.standard_normal((par["latent"], 1))
        x, y = vlib.draw_from_generator(par, pool_steps * args.batch, rng)
        xv, yv = vlib.draw_from_generator(par, VAL_N, rng)
        sizes = [par["observed"], 20, 20, 1]
        out.append(
            vlib.VProblem(
                vlib.mlp_forward(sizes, [torch.sin, torch.tanh, None]),
                vlib.mlp_init(sizes, gen),
                torch.nn.functional.mse_loss,
                stream(t32(x), t32(y), args.batch),
                t32(xv),
                t32(yv),
                info=dict(latent=par["latent"], d=par["observed"]),
            )
        )
    return out


def _teacher(count, seed, pool_steps, args, streaming):
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed + 17)
    out = []
    for _ in range(count):
        d = int(rng.integers(1, 11))
        sizes = [d, 20, 20, 1]
        forward = vlib.mlp_forward(sizes, [torch.sin, torch.tanh, None])
        teacher = vlib.mlp_init(sizes, gen, gain=args.teacher_gain)
        with torch.no_grad():
            reference = forward(teacher, torch.randn(20000, d, generator=gen))
            mean, std = reference.mean(), reference.std()
            n_train = pool_steps * args.batch if streaming else int(rng.integers(50, 701))
            X = torch.randn(n_train, d, generator=gen)
            Y = (forward(teacher, X) - mean) / std
            XV = torch.randn(VAL_N, d, generator=gen)
            YV = (forward(teacher, XV) - mean) / std
        out.append(
            vlib.VProblem(
                forward,
                vlib.mlp_init(sizes, gen),
                torch.nn.functional.mse_loss,
                stream(X, Y, args.batch) if streaming else fixed(X, Y),
                XV,
                YV,
                info=dict(d=d, n_train=n_train),
            )
        )
    return out


def teacher_student(count, seed, pool_steps, args):
    return _teacher(count, seed, pool_steps, args, False)


def teacher_stream(count, seed, pool_steps, args):
    return _teacher(count, seed, pool_steps, args, True)


def quadratic(count, seed, pool_steps, args):
    """Least squares, Hessian H = scale * Q diag(lambda) Q^T, lambda log-spaced in [1/kappa, 1]; kappa = 10^U(1,3);
    scale = 10^U(-0.5, 0.5); Q identity or random rotation; 4d noise-free training rows x ~ N(0, H); w0 = 0;
    validation loss = (w - w*)^T H (w - w*) exactly."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        d = int(rng.integers(10, 51))
        kappa = 10 ** rng.uniform(1, 3)
        scale = 10 ** rng.uniform(-0.5, 0.5)
        lam = scale * np.logspace(-math.log10(kappa), 0, d)
        rotated = bool(rng.random() < 0.5)
        Q = np.linalg.qr(rng.standard_normal((d, d)))[0] if rotated else np.eye(d)
        half = Q @ np.diag(np.sqrt(lam))  # H = half half^T
        w_star = rng.standard_normal(d)
        X = rng.standard_normal((4 * d, d)) @ half.T
        Y = X @ w_star
        XV = math.sqrt(d) * half.T  # mean over the d rows of (xv.(w-w*))^2 = (w-w*)^T H (w-w*)
        YV = XV @ w_star
        emp = np.linalg.eigvalsh(X.T @ X / (4 * d))
        out.append(
            vlib.VProblem(
                lambda theta, x: (x @ theta).unsqueeze(-1),
                torch.zeros(d),
                torch.nn.functional.mse_loss,
                fixed(t32(X), t32(Y).unsqueeze(-1)),
                t32(XV),
                t32(YV).unsqueeze(-1),
                info=dict(d=d, kappa=float(kappa), scale=float(scale), rotated=rotated, empirical_kappa=float(emp[-1] / emp[0])),
            )
        )
    return out


def _mixture(count, seed, pool_steps, args, streaming):
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed + 17)
    out = []
    for _ in range(count):
        d, K = int(rng.integers(2, 11)), int(rng.integers(2, 6))
        delta = rng.uniform(2.0, 4.0)
        means = rng.standard_normal((K, d)) * delta / math.sqrt(2 * d)
        scales = rng.uniform(0.5, 1.5, size=(K, d))

        def draw(n):
            labels = rng.integers(0, K, n)
            return means[labels] + scales[labels] * rng.standard_normal((n, d)), labels

        n_train = pool_steps * args.batch if streaming else int(rng.integers(100, 601))
        x, y = draw(n_train)
        xv, yv = draw(VAL_N)
        logp = -0.5 * (((xv[:, None, :] - means[None]) / scales[None]) ** 2).sum(-1) - np.log(scales).sum(-1)[None]
        logpost = logp - np.logaddexp.reduce(logp, axis=1, keepdims=True)
        sizes = [d, 16, 16, K]
        X, Y = t32(x), torch.tensor(y, dtype=torch.long)
        out.append(
            vlib.VProblem(
                vlib.mlp_forward(sizes, [torch.tanh, torch.tanh, None]),
                vlib.mlp_init(sizes, gen),
                torch.nn.functional.cross_entropy,
                stream(X, Y, args.batch) if streaming else fixed(X, Y),
                t32(xv),
                torch.tensor(yv, dtype=torch.long),
                info=dict(d=d, K=K, n_train=n_train, bayes_ce=float(-logpost[np.arange(VAL_N), yv].mean()), bayes_error=float((logpost.argmax(1) != yv).mean())),
                err=lambda prediction, target: (prediction.argmax(-1) != target).float().mean(),
            )
        )
    return out


def mixture(count, seed, pool_steps, args):
    return _mixture(count, seed, pool_steps, args, False)


def mixture_stream(count, seed, pool_steps, args):
    return _mixture(count, seed, pool_steps, args, True)


FAMILIES = dict(
    regression_fixed=regression_fixed,
    regression_stream=regression_stream,
    teacher_student=teacher_student,
    teacher_stream=teacher_stream,
    quadratic=quadratic,
    mixture=mixture,
    mixture_stream=mixture_stream,
)


# ------------------------------------------------------------------------------------------------
def curves_for(config, genome, problems, steps):
    optimizer = vlib.make_optimizer(genome, config)
    if optimizer is None:
        return None
    return [vlib.run(optimizer, p, steps) for p in problems]


def table_from(curves, horizon, floor=-CAP):
    """dict objective -> array over problems."""
    if curves is None:
        return {k: np.full(1, CAP) for k in vlib.OBJECTIVES}
    rows = [vlib.objectives(tr, va, dv, horizon, floor) for tr, va, dv, _ in curves]
    return {k: np.array([r[k] for r in rows]) for k in vlib.OBJECTIVES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=sorted(FAMILIES))
    ap.add_argument("--meta", type=int, default=8)
    ap.add_argument("--held", type=int, default=12)
    ap.add_argument("--meta-seed", type=int, default=1000)
    ap.add_argument("--held-seed", type=int, default=2_000_000)
    ap.add_argument("--child-seed", type=int, default=5)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--long", type=int, default=90)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--teacher-gain", type=float, default=2.0)
    ap.add_argument("--extra-factors", type=int, default=0, help="append this many half-decade factors above 300")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    T, TL = args.steps, args.long
    t_start = time.perf_counter()
    factors = list(eur.LEARNING_RATE_FACTORS)
    for k in range(args.extra_factors):
        factors.append(float("%.6g" % (factors[-1] * (10 / 3 if (len(factors) % 2 == 0) else 3))))
    F = len(factors)
    config = vlib.load_config()
    seeds = vlib.build_seed_genomes(config.genome_config)
    names = list(seeds)
    S = len(names)
    meta = FAMILIES[args.family](args.meta, args.meta_seed, TL, args)
    held = FAMILIES[args.family](args.held, args.held_seed, TL, args)
    print("family %s meta-seed %d held-seed %d child-seed %d factors %s" % (args.family, args.meta_seed, args.held_seed, args.child_seed, factors[-3:]), flush=True)

    # ---- tuning on the meta-training problems ----
    tuning = {k: np.full((S, F, len(meta)), CAP) for k in vlib.OBJECTIVES}
    genomes = {}
    for si, s in enumerate(names):
        for fi, f in enumerate(factors):
            genomes[(si, fi)] = scale_learning_rate(seeds[s], f)
            tab = table_from(curves_for(config, genomes[(si, fi)], meta, T), T)
            for k in vlib.OBJECTIVES:
                tuning[k][si, fi] = tab[k]
    best = {k: tuning[k].mean(axis=2).argmin(axis=1) for k in vlib.OBJECTIVES}
    print("[%5.1fs] tuned" % (time.perf_counter() - t_start), flush=True)
    edge_area = [names[si] for si in range(S) if best["training_area"][si] == F - 1]
    edge_val = [names[si] for si in range(S) if best["final_validation"][si] == F - 1]
    print("tuned factor by training area / by final validation:")
    for si, s in enumerate(names):
        a, v = best["training_area"][si], best["final_validation"][si]
        print("   %-10s x%-7g (lr %-8.3g) | x%-7g (lr %-8.3g)" % (s, factors[a], SEED_RULES[s][1] * factors[a], factors[v], SEED_RULES[s][1] * factors[v]))
    print("seeds at the last grid factor: by training area %s ; by final validation %s" % (edge_area, edge_val))

    # ---- timing: validation at the end only ----
    tuned_area = []
    for si, s in enumerate(names):
        g = scale_learning_rate(seeds[s], factors[best["training_area"][si]])
        g.seed_name = s
        tuned_area.append(g)
    cpu, wall = time.process_time(), time.perf_counter()
    for g in tuned_area:
        optimizer = UpdateRuleOptimizer(g, config.genome_config)
        for p in meta:
            vlib.run(optimizer, p, T, validate_every_step=False)
    seconds_cpu = (time.process_time() - cpu) / S
    seconds_wall = (time.perf_counter() - wall) / S

    # ---- rule set ----
    rules = []
    for si, s in enumerate(names):
        a, v = int(best["training_area"][si]), int(best["final_validation"][si])
        for fi in sorted({max(0, a - 1), a, min(F - 1, a + 1), v}):
            rules.append(dict(label="%s x%g" % (s, factors[fi]), kind="seed", seed=s, genome=genomes[(si, fi)], meta={k: tuning[k][si, fi] for k in vlib.OBJECTIVES}, area_tuned=fi == a, val_tuned=fi == v))
    candidates = vlib.two_mutation_children(config, tuned_area, 24, seed=args.child_seed, mutations=2)
    kept = 0
    for j, child in enumerate(candidates):
        si = j % S
        tab = table_from(curves_for(config, child, meta, T), T)
        if len(tab["final_validation"]) != len(meta):
            continue
        parent = {k: tuning[k][si, best["training_area"][si]] for k in vlib.OBJECTIVES}
        valid = tab["final_validation"].mean() < 0 and (tab["final_validation"] < CAP).all()
        distinct = abs(tab["training_area"].mean() - parent["training_area"].mean()) > 1e-9 or abs(tab["final_validation"].mean() - parent["final_validation"].mean()) > 1e-9
        if valid and distinct and kept < 12:
            kept += 1
            rules.append(dict(label="child%d of %s" % (j, names[si]), kind="child", seed=names[si], genome=child, meta=tab, area_tuned=False, val_tuned=False))
    n = len(rules)
    print("[%5.1fs] rule set: %d seed variants + %d children" % (time.perf_counter() - t_start, n - kept, kept), flush=True)

    # ---- held-out ----
    for r in rules:
        steps = TL if r["area_tuned"] else T
        curves = curves_for(config, r["genome"], held, steps)
        r["held"] = table_from(curves, T)
        r["held_raw"] = table_from(curves, T, floor=-math.inf)
        if held[0].err is not None:
            r["held_error"] = np.array([c[3][T] if not np.isnan(c[3][T]) else 1.0 for c in curves])
        if steps == TL:
            r["held_long"] = table_from(curves, TL)
            r["held_long_raw"] = table_from(curves, TL, floor=-math.inf)
            r["v0"] = np.array([c[1][0] for c in curves])
            r["vT"] = np.array([c[1][T] for c in curves])
            r["vTL"] = np.array([c[1][TL] for c in curves])
    print("[%5.1fs] held-out done" % (time.perf_counter() - t_start), flush=True)

    report = dict(family=args.family, args=vars(args), seconds_cpu=seconds_cpu, seconds_wall=seconds_wall, edge_area=edge_area, edge_val=edge_val)
    print("\n(A) seconds per rule evaluation (%d problems x %d steps, one vector, validation at the end): CPU %.3f wall %.3f" % (len(meta), T, seconds_cpu, seconds_wall))

    print("(B) ten tuned seeds on %d held-out problems (log ratios)" % len(held))
    report["spread"] = {}
    for tuning_name, flag in (("training_area", "area_tuned"), ("final_validation", "val_tuned")):
        chosen = [next(r for r in rules if r["kind"] == "seed" and r["seed"] == s and r[flag]) for s in names]
        for objective in ("final_validation", "training_area"):
            M = np.array([r["held"][objective] for r in chosen])
            st = vlib.layout_statistics(M)
            hit, total = vlib.pairs_separated(M)
            order = np.argsort(M.mean(1))
            report["spread"]["%s|%s" % (tuning_name, objective)] = dict(st, separated=hit, capped=int((M >= CAP).sum()), floor=int((M <= -CAP).sum()), means={names[i]: float(M[i].mean()) for i in range(S)})
            print(
                "    tuned by %-16s measured %-16s @%d: rule_sd %.3f range %.3f | problem_sd %.3f | residual %.3f | separated %d/%d | capped %d floor-capped %d | best %s %.3f worst %s %.3f"
                % (tuning_name, objective, T, st["rule_sd"], st["rule_range"], st["problem_sd"], st["residual_sd"], hit, total, int((M >= CAP).sum()), int((M <= -CAP).sum()), names[order[0]], M[order[0]].mean(), names[order[-1]], M[order[-1]].mean())
            )
    area_rules = [next(r for r in rules if r["kind"] == "seed" and r["seed"] == s and r["area_tuned"]) for s in names]
    ML = np.array([r["held_long"]["final_validation"] for r in area_rules])
    st = vlib.layout_statistics(ML)
    hit, total = vlib.pairs_separated(ML)
    print("    tuned by training_area    measured final_validation @%d: rule_sd %.3f range %.3f | problem_sd %.3f | residual %.3f | separated %d/%d | capped %d floor-capped %d" % (TL, st["rule_sd"], st["rule_range"], st["problem_sd"], st["residual_sd"], hit, total, int((ML >= CAP).sum()), int((ML <= -CAP).sum())))
    report["spread"]["training_area|final_validation_long"] = dict(st, separated=hit, capped=int((ML >= CAP).sum()), floor=int((ML <= -CAP).sum()))
    # unclipped values
    raw30 = np.array([r["held_raw"]["final_validation"] for r in area_rules])
    raw90 = np.array([r["held_long_raw"]["final_validation"] for r in area_rules])
    fin30, fin90 = raw30[np.isfinite(raw30)], raw90[np.isfinite(raw90)]
    print(
        "    unclipped final-validation log ratio of area-tuned seeds: @%d min %.2f, 5%% quantile %.2f, cells below -log(1000): %d, cells with loss exactly 0: %d ; @%d min %.2f, 5%% quantile %.2f, below -log(1000): %d, exactly 0: %d"
        % (T, fin30.min(), np.quantile(fin30, 0.05), int((raw30 < -CAP).sum()), int(np.isneginf(raw30).sum()), TL, fin90.min(), np.quantile(fin90, 0.05), int((raw90 < -CAP).sum()), int(np.isneginf(raw90).sum()))
    )
    floor12 = math.log(1e-12)
    m_clip = np.array([r["held"]["final_validation"].mean() for r in area_rules])
    m_low = np.array([np.maximum(r["held_raw"]["final_validation"], floor12).mean() for r in area_rules])
    print("    ranking of seed means @%d with clip at -log(1000): %s" % (T, [names[i] for i in np.argsort(m_clip)]))
    print("    ranking of seed means @%d with floor log(1e-12)  : %s ; Spearman between the two %.2f" % (T, [names[i] for i in np.argsort(m_low)], vlib.rho(m_clip, m_low)))
    report["raw"] = dict(min30=float(fin30.min()), min90=float(fin90.min()), below30=int((raw30 < -CAP).sum()), below90=int((raw90 < -CAP).sum()))
    v0, vT, vTL = (np.array([r[k] for r in area_rules]) for k in ("v0", "vT", "vTL"))
    ok = np.isfinite(vT) & np.isfinite(vTL) & (vT > 0) & (vTL > 0)
    rise = float((vTL[ok] > 1.01 * vT[ok]).mean())
    geo = float(np.exp(np.mean(np.log(vTL[ok] / vT[ok]))))
    print("    area-tuned seeds, validation @%d / @%d: geometric mean %.3f ; cells rising by more than 1%%: %.2f ; cells above the initial value @%d: %.2f ; cells used %d of %d" % (TL, T, geo, rise, TL, float((vTL[ok] > v0[ok]).mean()), int(ok.sum()), ok.size))
    report["overfit"] = dict(geo=geo, rising=rise)

    meta_mean = {k: np.array([r["meta"][k].mean() for r in rules]) for k in vlib.OBJECTIVES}
    held_mean = {k: np.array([r["held"][k].mean() for r in rules]) for k in vlib.OBJECTIVES}
    top = np.argsort(meta_mean["training_area"])[: n // 2]
    c_all = vlib.rho(meta_mean["training_area"], meta_mean["final_validation"])
    c_top = vlib.rho(meta_mean["training_area"][top], meta_mean["final_validation"][top])
    print("(C) Spearman(training area, final validation) on meta-training problems over %d rules: %.2f ; best half by training area (%d rules): %.2f" % (n, c_all, len(top), c_top))
    report["C"] = dict(all=c_all, top=c_top, n=n)
    print("(D) objective on meta-training problems vs held-out final validation, %d rules" % n)
    truth = held_mean["final_validation"]
    half = len(meta) // 2
    report["D"] = {}
    for k in vlib.OBJECTIVES:
        pick = int(np.argmin(meta_mean[k]))
        split = vlib.rho([r["meta"][k][:half].mean() for r in rules], [r["meta"][k][half:].mean() for r in rules])
        row = dict(
            rho=vlib.rho(meta_mean[k], truth),
            rho_top=vlib.rho(meta_mean[k][top], truth[top]),
            rho_best=vlib.rho(meta_mean[k], held_mean["best_validation"]),
            rho_same=vlib.rho(meta_mean[k], held_mean[k]),
            split=split,
            pick=rules[pick]["label"],
            rank=int((truth < truth[pick]).sum()) + 1,
            regret=float(truth[pick] - truth.min()),
        )
        extra = ""
        if "held_error" in rules[0]:
            errors = np.array([r["held_error"].mean() for r in rules])
            row.update(rho_error=vlib.rho(meta_mean[k], errors), pick_error=float(errors[pick]), best_error=float(errors.min()))
            extra = " ; rho with held-out error %.2f (picked %.3f, best %.3f)" % (row["rho_error"], row["pick_error"], row["best_error"])
        report["D"][k] = row
        print("    %-16s rho %.2f (top half %.2f) ; rho with held-out best validation %.2f ; rho with the same objective held-out %.2f ; split-half %.2f ; picks %-22s rank %d/%d regret %.3f%s" % (k, row["rho"], row["rho_top"], row["rho_best"], row["rho_same"], split, row["pick"], row["rank"], n, row["regret"], extra))
    report["rules"] = [dict(label=r["label"], kind=r["kind"], meta={k: float(r["meta"][k].mean()) for k in vlib.OBJECTIVES}, held={k: float(r["held"][k].mean()) for k in vlib.OBJECTIVES}) for r in rules]
    report["info"] = [p.info for p in held]
    report["wall"] = time.perf_counter() - t_start
    out = "/tmp/claude-0/s/053510900313/scratchpad/audit/tasks_verify/v6_%s%s.json" % (args.family, args.tag)
    with open(out, "w") as handle:
        json.dump(report, handle, indent=1, default=float)
    print("[%5.1fs] wrote %s" % (time.perf_counter() - t_start, out))


if __name__ == "__main__":
    main()
