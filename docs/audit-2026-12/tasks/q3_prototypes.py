"""Q3: prototype task families for update-rule search, measured with the repository's seed rules.

Run with cwd=/home/user/learning-to-learn and PYTHONPATH=/home/user/learning-to-learn:
    /home/user/.venvs/ltl/bin/python /tmp/claude-0/s/053510900313/scratchpad/audit/tasks/q3_prototypes.py --family regression_fixed

Families
  regression_fixed   the repository's benchmark: evolve_update_rules.make_problems (tasks.RegressionTask, full batch)
  regression_stream  (a) same generator, every step draws a fresh minibatch of 64 from a pool; 1000 validation samples
  teacher_student    (b) noise-free targets from a random teacher of the student's architecture; fixed set, full batch
  teacher_stream     (a)+(b) the same teacher-student tasks with fresh minibatches
  quadratic          (c) least squares, condition number 10..1000, known optimum w*, validation = exact excess risk
  mixture            (d) Gaussian-mixture classification, cross-entropy, MLP with tanh, known Bayes cross-entropy

For each family: tune the ten seed rules over evolve_update_rules.LEARNING_RATE_FACTORS on 8 meta-training
problems at 30 steps, build about 40 rules (seeds at neighbouring learning rates and valid two-mutation
children), and evaluate them on held-out problems of the same family.
"""
import argparse
import json
import math
import os
import sys
import time
import warnings

SCRATCH = "/tmp/claude-0/s/053510900313/scratchpad/audit/tasks"
sys.path.insert(0, SCRATCH)
warnings.simplefilter("ignore")
import numpy as np
import torch

import evolve_update_rules as eur
import protolib as pl
from update_rule_graph import UpdateRuleOptimizer, describe_update_rule, rule_complexity, scale_learning_rate

torch.set_num_threads(1)
FACTORS = list(eur.LEARNING_RATE_FACTORS)
CAP = eur.LOG_RATIO_CAP
NOISE_STD = math.pi / 10
VAL_N = 1000
BATCH = 64


# ---------------------------------------------------------------------------------------------
# Families
# ---------------------------------------------------------------------------------------------
def regression_fixed(count, seed, pool_steps):
    return [pl.flat_from_repo_problem(p) for p in eur.make_problems(count, seed)]


def _regression_sampler(rng):
    latent, observed = int(rng.integers(1, 11)), int(rng.integers(1, 11))
    p_in, p_out = rng.standard_normal((latent, observed)), rng.standard_normal((latent, 1))

    def sample(n):
        z = rng.uniform(-np.pi / 2, np.pi / 2, size=(n, latent))
        x = np.sin(z @ p_in) + rng.normal(scale=NOISE_STD, size=(n, observed))
        y = np.tanh(z @ p_out) + rng.normal(scale=NOISE_STD, size=(n, 1))
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

    return observed, sample


def _stream(X, Y):
    return lambda step: (X[step * BATCH : (step + 1) * BATCH], Y[step * BATCH : (step + 1) * BATCH])


def regression_stream(count, seed, pool_steps):
    rng, gen = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
    problems = []
    for _ in range(count):
        observed, sample = _regression_sampler(rng)
        X, Y = sample(pool_steps * BATCH)
        XV, YV = sample(VAL_N)
        sizes = [observed, 20, 20, 1]
        theta0 = pl.default_linear_init(sizes, gen)
        model = pl.FlatMLP(sizes, [torch.sin, torch.tanh, None], theta0)
        problems.append(pl.Problem(model, {"theta": theta0}, pl.mse, _stream(X, Y), XV, YV, family="regression_stream"))
    return problems


def _teacher_student(count, seed, pool_steps, stream):
    rng, gen = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
    problems = []
    for _ in range(count):
        d = int(rng.integers(1, 11))
        sizes = [d, 20, 20, 1]
        teacher = pl.FlatMLP(sizes, [torch.sin, torch.tanh, None], 2.0 * pl.default_linear_init(sizes, gen))
        with torch.no_grad():
            big = teacher(torch.randn(20000, d, generator=gen))
            mu, sd = big.mean(), big.std()

            def target(x):
                return (teacher(x) - mu) / sd

            n_train = pool_steps * BATCH if stream else int(rng.integers(50, 701))
            X = torch.randn(n_train, d, generator=gen)
            Y = target(X)
            XV = torch.randn(VAL_N, d, generator=gen)
            YV = target(XV)
        theta0 = pl.default_linear_init(sizes, gen)
        model = pl.FlatMLP(sizes, [torch.sin, torch.tanh, None], theta0)
        batch = (X, Y)
        problems.append(
            pl.Problem(
                model,
                {"theta": theta0},
                pl.mse,
                _stream(X, Y) if stream else (lambda step, batch=batch: batch),
                XV,
                YV,
                family="teacher_stream" if stream else "teacher_student",
                info={"n_train": n_train, "d": d},
            )
        )
    return problems


def teacher_student(count, seed, pool_steps):
    return _teacher_student(count, seed, pool_steps, stream=False)


def teacher_stream(count, seed, pool_steps):
    return _teacher_student(count, seed, pool_steps, stream=True)


class FlatLinear(torch.nn.Module):
    def __init__(self, theta0):
        super().__init__()
        self.theta = torch.nn.Parameter(theta0.clone())

    def forward(self, x):
        return (x @ self.theta).unsqueeze(-1)


def quadratic(count, seed, pool_steps):
    """Least squares with Hessian H = scale * Q diag(lambda) Q^T, lambda log-spaced in [1/kappa, 1],
    kappa = 10^U(1,3), scale = 10^U(-0.5,0.5), Q = identity or a random rotation (probability 1/2 each).
    Training: 4d rows x ~ N(0, H), targets x.w* (no noise) -> the minimizer is w*, minimum 0.
    Validation: d rows chosen so that the mean squared error is exactly (w-w*)^T H (w-w*)."""
    rng = np.random.default_rng(seed)
    problems = []
    for _ in range(count):
        d = int(rng.integers(10, 51))
        kappa = 10 ** rng.uniform(1, 3)
        scale = 10 ** rng.uniform(-0.5, 0.5)
        lam = scale * np.logspace(-np.log10(kappa), 0, d)
        rotated = bool(rng.random() < 0.5)
        Q = np.linalg.qr(rng.standard_normal((d, d)))[0] if rotated else np.eye(d)
        root = Q * np.sqrt(lam)[None, :]
        w_star = rng.standard_normal(d)
        X = rng.standard_normal((4 * d, d)) @ root.T
        XV = np.sqrt(d) * root.T
        to = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
        X, Y, XV, YV = to(X), to(X @ w_star).unsqueeze(-1), to(XV), to(XV @ w_star).unsqueeze(-1)
        theta0 = torch.zeros(d)
        batch = (X, Y)
        problems.append(
            pl.Problem(
                FlatLinear(theta0),
                {"theta": theta0},
                pl.mse,
                lambda step, batch=batch: batch,
                XV,
                YV,
                family="quadratic",
                info={"d": d, "kappa": float(kappa), "scale": float(scale), "rotated": rotated},
            )
        )
    return problems


def _mixture(count, seed, pool_steps, stream):
    rng, gen = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
    problems = []
    for _ in range(count):
        d, K = int(rng.integers(2, 11)), int(rng.integers(2, 6))
        delta = rng.uniform(2.0, 4.0)
        means = rng.standard_normal((K, d)) * delta / np.sqrt(2 * d)
        scales = rng.uniform(0.5, 1.5, size=(K, d))

        def sample(n):
            labels = rng.integers(0, K, n)
            return means[labels] + scales[labels] * rng.standard_normal((n, d)), labels

        n_train = pool_steps * BATCH if stream else int(rng.integers(100, 601))
        x, y = sample(n_train)
        xv, yv = sample(VAL_N)
        log_density = -0.5 * (((xv[:, None, :] - means[None]) / scales[None]) ** 2).sum(-1) - np.log(scales).sum(-1)[None]
        log_posterior = log_density - np.logaddexp.reduce(log_density, axis=1, keepdims=True)
        bayes_ce = float(-log_posterior[np.arange(VAL_N), yv].mean())
        bayes_error = float((log_posterior.argmax(1) != yv).mean())
        sizes = [d, 16, 16, K]
        theta0 = pl.default_linear_init(sizes, gen)
        model = pl.FlatMLP(sizes, [torch.tanh, torch.tanh, None], theta0)
        batch = (torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long))
        problems.append(
            pl.Problem(
                model,
                {"theta": theta0},
                pl.cross_entropy,
                _stream(*batch) if stream else (lambda step, batch=batch: batch),
                torch.tensor(xv, dtype=torch.float32),
                torch.tensor(yv, dtype=torch.long),
                floor=bayes_ce,
                family="mixture_stream" if stream else "mixture",
                info={"d": d, "K": K, "n_train": n_train, "bayes_ce": bayes_ce, "bayes_error": bayes_error},
                error_fn=pl.zero_one_error,
            )
        )
    return problems


def mixture(count, seed, pool_steps):
    return _mixture(count, seed, pool_steps, stream=False)


def mixture_stream(count, seed, pool_steps):
    return _mixture(count, seed, pool_steps, stream=True)


FAMILIES = {
    "mixture_stream": mixture_stream,
    "regression_fixed": regression_fixed,
    "regression_stream": regression_stream,
    "teacher_student": teacher_student,
    "teacher_stream": teacher_stream,
    "quadratic": quadratic,
    "mixture": mixture,
}
OBJECTIVES = ("training_area", "final_validation", "validation_area", "best_validation")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", required=True, choices=sorted(FAMILIES))
    parser.add_argument("--meta", type=int, default=8)
    parser.add_argument("--held", type=int, default=12)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--long", type=int, default=90)
    parser.add_argument("--candidates", type=int, default=24)
    parser.add_argument("--children", type=int, default=12)
    parser.add_argument("--factors", type=int, default=len(FACTORS), help="use only the first N factors (tests)")
    parser.add_argument("--readme-check", type=int, default=0, help="regression_fixed: also score tuned seeds on this many held-out problems at --steps")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    T, TL = args.steps, args.long
    factors = FACTORS[: args.factors]
    F = len(factors)
    start = time.perf_counter()

    def log(*a):
        print("[%6.1fs]" % (time.perf_counter() - start), *a, flush=True)

    config = pl.neat_config()
    seeds = pl.seed_genomes(config)
    names = list(seeds)
    make = FAMILIES[args.family]
    meta = make(args.meta, 1_000, TL)
    held = make(args.held, 2_000_000, TL)
    log("family %s: %d meta-training and %d held-out problems" % (args.family, len(meta), len(held)))

    # ---- tuning pass: every seed at every factor on the meta-training problems ----
    genomes = [scale_learning_rate(seeds[s], f) for s in names for f in factors]
    curves = pl.score_matrix(config, genomes, meta, T)
    tab = pl.objective_table(curves, meta, T)
    best = {k: tab[k].mean(axis=1).reshape(len(names), F).argmin(axis=1) for k in OBJECTIVES}
    log("tuned %d seeds x %d factors" % (len(names), F))
    print("  tuned factor (learning rate) per seed, by training area | by final validation:")
    for si, s in enumerate(names):
        a, v = best["training_area"][si], best["final_validation"][si]
        lr0 = eur.SEED_RULES[s][1]
        print(
            "    %-10s %-6g (lr %-8.3g)%s | %-6g (lr %-8.3g)%s"
            % (s, factors[a], lr0 * factors[a], " EDGE" if a in (0, F - 1) else "", factors[v], lr0 * factors[v], " EDGE" if v in (0, F - 1) else "")
        )

    # ---- timing: one rule evaluation as evolution would do it (validation only at the end) ----
    tuned = []
    for si, s in enumerate(names):
        g = scale_learning_rate(seeds[s], factors[best["training_area"][si]])
        g.seed_name = s
        tuned.append(g)
    t = time.perf_counter()
    for g in tuned:
        opt = UpdateRuleOptimizer(g, config.genome_config)
        for p in meta:
            pl.run_curve(opt, p, T, val_every=T)
    seconds_per_rule = (time.perf_counter() - t) / len(tuned)

    # ---- rule set ----
    rules = []
    for si, s in enumerate(names):
        a = int(best["training_area"][si])
        chosen = sorted({max(0, a - 1), a, min(F - 1, a + 1), int(best["final_validation"][si])})
        for fi in chosen:
            row = si * F + fi
            rules.append(
                {
                    "label": "%s x%g" % (s, factors[fi]),
                    "kind": "seed",
                    "seed": s,
                    "fi": fi,
                    "genome": genomes[row],
                    "meta": {k: tab[k][row] for k in OBJECTIVES},
                    "area_tuned": fi == a,
                    "val_tuned": fi == int(best["final_validation"][si]),
                }
            )
    candidates = pl.mutated_children(config, tuned, args.candidates, 2, random_seed=11)
    ccurves = pl.score_matrix(config, candidates, meta, T)
    ctab = pl.objective_table(ccurves, meta, T)
    kept = 0
    for j, child in enumerate(candidates):
        si = j % len(names)
        parent_row = si * F + int(best["training_area"][si])
        valid = ccurves[j] is not None and ctab["final_validation"][j].mean() < 0 and (ctab["final_validation"][j] < CAP).all()
        distinct = (
            abs(ctab["training_area"][j].mean() - tab["training_area"][parent_row].mean()) > 1e-9
            or abs(ctab["final_validation"][j].mean() - tab["final_validation"][parent_row].mean()) > 1e-9
        )
        if valid and distinct and kept < args.children:
            kept += 1
            rules.append(
                {
                    "label": "child%d of %s" % (j, names[si]),
                    "kind": "child",
                    "seed": names[si],
                    "fi": -1,
                    "genome": child,
                    "meta": {k: ctab[k][j] for k in OBJECTIVES},
                    "area_tuned": False,
                    "val_tuned": False,
                }
            )
    log("rule set: %d seed variants + %d valid, distinct children of %d candidates" % (len(rules) - kept, kept, len(candidates)))

    # ---- held-out ----
    for rule in rules:
        steps = TL if rule["area_tuned"] else T
        held_curves = pl.score_matrix(config, [rule["genome"]], held, steps)[0]
        rule["held"] = {k: pl.objective_table([held_curves], held, T)[k][0] for k in OBJECTIVES}
        if held[0].error_fn is not None:
            rule["held_error"] = np.array([c.val_error[T] if not np.isnan(c.val_error[T]) else 1.0 for c in held_curves])
        if steps == TL:
            rule["held_long"] = {k: pl.objective_table([held_curves], held, TL)[k][0] for k in OBJECTIVES}
            rule["val_T"] = np.array([c.val[T] for c in held_curves])
            rule["val_TL"] = np.array([c.val[TL] for c in held_curves])
            rule["val_0"] = np.array([c.val[0] for c in held_curves])
    log("held-out evaluation done")

    report = {"family": args.family, "arguments": vars(args), "seconds_per_rule_evaluation": seconds_per_rule}
    print("\n=== %s ===" % args.family)
    print("(A) seconds per rule evaluation (%d problems x %d steps, flat parameters, validation at the end only): %.3f" % (len(meta), T, seconds_per_rule))

    # (B) spread of the ten tuned seeds on held-out problems
    print("(B) ten tuned seeds on %d held-out problems; log ratios; rule_sd = SD of seed means, problem_sd = SD of problem means, residual = seed x problem interaction SD" % len(held))
    report["spread"] = {}
    for tuning, flag in (("training_area", "area_tuned"), ("final_validation", "val_tuned")):
        chosen = [next(r for r in rules if r["kind"] == "seed" and r["seed"] == s and r[flag]) for s in names]
        for objective in ("final_validation", "training_area"):
            M = np.array([r["held"][objective] for r in chosen])
            vc = pl.variance_components(M)
            sep = pl.separated_pairs(M)
            order = np.argsort(M.mean(axis=1))
            report["spread"]["%s|%s" % (tuning, objective)] = dict(
                vc, separated=sep[0], pairs=sep[1], capped_cells=int((M >= CAP).sum()), floor_cells=int((M <= -CAP).sum()), means={names[i]: float(M[i].mean()) for i in range(len(names))}
            )
            print(
                "    tuned by %-16s measured %-16s @%d: rule_sd %.3f range %.3f | problem_sd %.3f | residual %.3f | paired SE %.3f | pairs separated (Wilcoxon p<0.05) %d/%d | capped cells %d, floor-capped %d | best %s %.3f, worst %s %.3f"
                % (
                    tuning,
                    objective,
                    T,
                    vc["rule_sd"],
                    vc["rule_range"],
                    vc["problem_sd"],
                    vc["residual_sd"],
                    vc["paired_se"],
                    sep[0],
                    sep[1],
                    int((M >= CAP).sum()),
                    int((M <= -CAP).sum()),
                    names[order[0]],
                    M[order[0]].mean(),
                    names[order[-1]],
                    M[order[-1]].mean(),
                )
            )
    area_tuned = [next(r for r in rules if r["kind"] == "seed" and r["seed"] == s and r["area_tuned"]) for s in names]
    ML = np.array([r["held_long"]["final_validation"] for r in area_tuned])
    vc = pl.variance_components(ML)
    sep = pl.separated_pairs(ML)
    print(
        "    tuned by training_area    measured final_validation @%d: rule_sd %.3f range %.3f | problem_sd %.3f | residual %.3f | pairs separated %d/%d | capped cells %d, floor-capped %d"
        % (TL, vc["rule_sd"], vc["rule_range"], vc["problem_sd"], vc["residual_sd"], sep[0], sep[1], int((ML >= CAP).sum()), int((ML <= -CAP).sum()))
    )
    report["spread"]["training_area|final_validation_long"] = dict(vc, separated=sep[0], pairs=sep[1])
    vT = np.array([r["val_T"] for r in area_tuned])
    vTL = np.array([r["val_TL"] for r in area_tuned])
    ok = np.isfinite(vT) & np.isfinite(vTL)
    rise = float((vTL[ok] > 1.01 * vT[ok]).mean())
    print(
        "    area-tuned seeds, validation loss at %d steps relative to %d steps: geometric mean %.3f ; cells where it rose by more than 1%%: %.2f ; cells above the initial value at %d steps: %.2f"
        % (TL, T, float(np.exp(np.mean(np.log(vTL[ok] / vT[ok])))), rise, TL, float((vTL[ok] > np.array([r["val_0"] for r in area_tuned])[ok]).mean()))
    )
    report["overfit"] = {"geo_val_long_over_val_T": float(np.exp(np.mean(np.log(vTL[ok] / vT[ok])))), "fraction_rising": rise}

    # (C), (D): agreement over the rule set
    meta_mean = {k: np.array([r["meta"][k].mean() for r in rules]) for k in OBJECTIVES}
    held_mean = {k: np.array([r["held"][k].mean() for r in rules]) for k in OBJECTIVES}
    n = len(rules)
    top = np.argsort(meta_mean["training_area"])[: n // 2]
    rho = pl.spearman(meta_mean["training_area"], meta_mean["final_validation"])
    rho_top = pl.spearman(meta_mean["training_area"][top], meta_mean["final_validation"][top])
    print(
        "(C) Spearman over %d rules, meta-training problems, training area @%d vs final validation @%d: %.2f ; among the %d rules with the best training area: %.2f"
        % (n, T, T, rho, len(top), rho_top)
    )
    report["spearman_area_vs_final_validation_meta"] = {"all": rho, "top_half": rho_top, "n": n}
    print("(D) selection objective on the %d meta-training problems @%d vs held-out final validation @%d (and held-out best validation), over %d rules:" % (len(meta), T, T, n))
    report["agreement"] = {}
    half = len(meta) // 2
    truth = held_mean["final_validation"]
    for k in OBJECTIVES:
        picked = int(np.argmin(meta_mean[k]))
        split = pl.spearman(
            np.array([r["meta"][k][:half].mean() for r in rules]), np.array([r["meta"][k][half:].mean() for r in rules])
        )
        row = {
            "spearman_held_final_validation": pl.spearman(meta_mean[k], truth),
            "spearman_held_final_validation_top_half": pl.spearman(meta_mean[k][top], truth[top]),
            "spearman_held_best_validation": pl.spearman(meta_mean[k], held_mean["best_validation"]),
            "picked": rules[picked]["label"],
            "regret_final_validation": float(truth[picked] - truth.min()),
            "picked_rank": int((truth < truth[picked]).sum()) + 1,
            "split_half": split,
        }
        if "held_error" in rules[0]:
            err = np.array([r["held_error"].mean() for r in rules])
            row["spearman_held_error"] = pl.spearman(meta_mean[k], err)
            row["picked_error"] = float(err[picked])
            row["best_error"] = float(err.min())
        report["agreement"][k] = row
        extra = "" if "spearman_held_error" not in row else " ; rho with held-out error rate %.2f (picked %.3f, best %.3f)" % (row["spearman_held_error"], row["picked_error"], row["best_error"])
        print(
            "    %-16s rho %.2f (top half %.2f) ; rho with held-out best validation %.2f ; split-half reliability %.2f ; picks %-22s -> held-out rank %d/%d, regret %.3f%s"
            % (k, row["spearman_held_final_validation"], row["spearman_held_final_validation_top_half"], row["spearman_held_best_validation"], split, row["picked"], row["picked_rank"], n, row["regret_final_validation"], extra)
        )

    if args.readme_check:
        extra = FAMILIES[args.family](args.readme_check, 2_000_000, TL)
        table = {}
        for r in area_tuned:
            c = pl.score_matrix(config, [r["genome"]], extra, T)[0]
            o = pl.objective_table([c], extra, T)
            table[r["seed"]] = (math.exp(o["training_area"][0].mean()), math.exp(o["final_validation"][0].mean()))
        print("(README check) area-tuned seeds on %d held-out problems (seed 2000000) at %d steps: geometric mean training-area ratio, final-validation ratio" % (args.readme_check, T))
        for s, (a, v) in sorted(table.items(), key=lambda item: item[1][0]):
            print("    %-10s %.3f %.3f" % (s, a, v))
        report["readme_check"] = table

    report["rules"] = [
        {
            "label": r["label"],
            "kind": r["kind"],
            "complexity": rule_complexity(r["genome"]),
            "formula": describe_update_rule(r["genome"]) if r["kind"] == "child" else None,
            "meta": {k: float(r["meta"][k].mean()) for k in OBJECTIVES},
            "held": {k: float(r["held"][k].mean()) for k in OBJECTIVES},
        }
        for r in rules
    ]
    report["problem_info"] = [p.info for p in held]
    report["wall_seconds"] = time.perf_counter() - start
    out = args.out or os.path.join(SCRATCH, "q3_%s.json" % args.family)
    with open(out, "w") as handle:
        json.dump(report, handle, indent=1, default=float)
    log("wrote", out)


if __name__ == "__main__":
    main()
