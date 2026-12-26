"""Q1: tasks.RegressionTask as an optimizer benchmark, by measurement.

Run with cwd=/home/user/learning-to-learn and PYTHONPATH=/home/user/learning-to-learn:
    /home/user/.venvs/ltl/bin/python /tmp/claude-0/s/053510900313/scratchpad/audit/tasks/q1_characterize.py

Problems: evolve_update_rules.make_problems(20, 2_000_000), the first 20 held-out problems of the README's run 0
(make_problems has the prefix property, checked in q2_bugs.py).
"""
import json
import math
import os
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
SCRATCH = "/tmp/claude-0/s/053510900313/scratchpad/audit/tasks"
sys.path.insert(0, SCRATCH)
warnings.simplefilter("ignore")
import numpy as np
import torch

import evolve_update_rules as eur
import protolib as pl
import tasks
from update_rule_graph import SEED_RULES, UpdateRuleOptimizer, scale_learning_rate

torch.set_num_threads(1)
NOISE_STD = math.pi / 10
N_PROBLEMS = 20
HELD_OUT_SEED = 2_000_000
META_TRAIN_SEED = 1_000
FACTORS = list(eur.LEARNING_RATE_FACTORS)
CAP = eur.LOG_RATIO_CAP
T0 = time.perf_counter()


def log(*args):
    print("[%6.1fs]" % (time.perf_counter() - T0), *args, flush=True)


# ---------------------------------------------------------------------------------------------
# 1. Recover the generator parameters of every problem without disturbing the random stream
# ---------------------------------------------------------------------------------------------
def capture(count, seed):
    records = []
    original = tasks.generate_complex_regression_data

    def wrapper(n_samples=1000, latent_dim=5, observed_dim=3):
        state = np.random.get_state()
        out = original(n_samples, latent_dim, observed_dim)
        records.append((state, n_samples, latent_dim, observed_dim, out))
        return out

    tasks.generate_complex_regression_data = wrapper
    try:
        problems = eur.make_problems(count, seed)
    finally:
        tasks.generate_complex_regression_data = original
    saved = np.random.get_state()
    params = []
    for state, n, latent, observed, (x, y) in records:
        np.random.set_state(state)
        z = np.random.uniform(low=-np.pi / 2, high=np.pi / 2, size=(n, latent))
        p_in = np.random.randn(latent, observed)
        p_out = np.random.randn(latent, 1)
        x_check = np.sin(np.dot(z, p_in)) + np.random.normal(scale=NOISE_STD, size=(n, observed))
        y_check = np.tanh(np.dot(z, p_out)) + np.random.normal(scale=NOISE_STD, size=(n, 1))
        assert np.array_equal(x_check, x) and np.array_equal(y_check, y), "replay of the generator failed"
        params.append({"latent": latent, "observed": observed, "n": n, "p_in": p_in, "p_out": p_out})
    np.random.set_state(saved)
    return problems, params


def sample(par, n, rng):
    z = rng.uniform(-np.pi / 2, np.pi / 2, size=(n, par["latent"]))
    x = np.sin(z @ par["p_in"]) + rng.normal(scale=NOISE_STD, size=(n, par["observed"]))
    y = np.tanh(z @ par["p_out"]) + rng.normal(scale=NOISE_STD, size=(n, 1))
    return x, y


def bayes_predict(par, queries, rng, prior_n=40000, chunk=400):
    """Self-normalized importance sampling estimate of E[y | x] with the prior as proposal.
    The result is a function of x only, so its mean squared error is an upper bound on the Bayes risk."""
    z = rng.uniform(-np.pi / 2, np.pi / 2, size=(prior_n, par["latent"]))
    s = np.sin(z @ par["p_in"]).astype(np.float32)
    t = np.tanh(z @ par["p_out"])[:, 0].astype(np.float32)
    s2 = (s**2).sum(1)
    out = np.empty(len(queries))
    ess = np.empty(len(queries))
    for i in range(0, len(queries), chunk):
        q = queries[i : i + chunk].astype(np.float32)
        d2 = (q**2).sum(1)[:, None] - 2.0 * q @ s.T + s2[None, :]
        logw = -d2 / (2.0 * NOISE_STD**2)
        logw -= logw.max(1, keepdims=True)
        w = np.exp(logw.astype(np.float64))
        out[i : i + chunk] = (w @ t) / w.sum(1)
        ess[i : i + chunk] = w.sum(1) ** 2 / (w**2).sum(1)
    return out, ess


problems, params = capture(N_PROBLEMS, HELD_OUT_SEED)
reference = eur.make_problems(N_PROBLEMS, HELD_OUT_SEED)
assert all(torch.equal(a.train_inputs, b.train_inputs) for a, b in zip(problems, reference))
log("captured generator parameters of %d problems; replay reproduces the data exactly" % N_PROBLEMS)

# ---------------------------------------------------------------------------------------------
# 2. Floors
# ---------------------------------------------------------------------------------------------
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV

rng = np.random.default_rng(12345)
rows = []
for index, (problem, par) in enumerate(zip(problems, params)):
    x_test, y_test = sample(par, 4000, rng)
    prediction, ess = bayes_predict(par, x_test, rng)
    bayes_population = float(np.mean((y_test[:, 0] - prediction) ** 2))
    x_val = problem.validation_inputs.numpy().astype(np.float64)
    y_val = problem.validation_targets.numpy().astype(np.float64)[:, 0]
    prediction_val, _ = bayes_predict(par, x_val, rng)
    bayes_val_split = float(np.mean((y_val - prediction_val) ** 2))
    x_train = problem.train_inputs.numpy().astype(np.float64)
    y_train = problem.train_targets.numpy().astype(np.float64)[:, 0]
    search = GridSearchCV(
        KernelRidge(kernel="rbf"),
        {"alpha": [0.03, 0.1, 0.3, 1.0, 3.0], "gamma": [0.01, 0.03, 0.1, 0.3, 1.0]},
        cv=3,
        scoring="neg_mean_squared_error",
    )
    search.fit(x_train, y_train)
    krr_population = float(np.mean((y_test[:, 0] - search.predict(x_test)) ** 2))
    krr_val_split = float(np.mean((y_val - search.predict(x_val)) ** 2))
    with torch.no_grad():
        initial_val = float(torch.nn.functional.mse_loss(problem.model(problem.validation_inputs), problem.validation_targets))
        initial_train = float(torch.nn.functional.mse_loss(problem.model(problem.train_inputs), problem.train_targets))
    n_param = sum(v.numel() for v in problem.initial_parameters.values())
    rows.append(
        {
            "problem": index,
            "latent": par["latent"],
            "observed": par["observed"],
            "n_train": int(len(x_train)),
            "n_val": int(len(x_val)),
            "n_param": n_param,
            "var_y": float(np.var(y_test)),
            "initial_val": initial_val,
            "initial_train": initial_train,
            "bayes_population": bayes_population,
            "bayes_val_split": bayes_val_split,
            "krr_population": krr_population,
            "krr_val_split": krr_val_split,
            "median_ess": float(np.median(ess)),
            "val_mean_predictor": float(np.mean((y_val - y_train.mean()) ** 2)),
        }
    )
log("floors estimated")
print("\n=== Floors per problem (MSE). noise variance of the targets alone = %.4f ===" % NOISE_STD**2)
print("  p lat obs n_tr n_va n_par | var(y) init_val | Bayes(pop) Bayes(val split) KRR(pop) KRR(val split) | Bayes/init KRR/init | medESS")
for r in rows:
    print(
        "  %2d %3d %3d %4d %4d %5d | %6.3f %8.3f | %10.3f %16.3f %8.3f %14.3f | %10.3f %8.3f | %6.0f"
        % (
            r["problem"],
            r["latent"],
            r["observed"],
            r["n_train"],
            r["n_val"],
            r["n_param"],
            r["var_y"],
            r["initial_val"],
            r["bayes_population"],
            r["bayes_val_split"],
            r["krr_population"],
            r["krr_val_split"],
            r["bayes_val_split"] / r["initial_val"],
            r["krr_val_split"] / r["initial_val"],
            r["median_ess"],
        )
    )
A = lambda key: np.array([r[key] for r in rows])  # noqa: E731
geo = lambda v: float(np.exp(np.mean(np.log(v))))  # noqa: E731
print(
    "  geometric mean over problems: Bayes(val split)/initial = %.3f (min %.3f, max %.3f) ; KRR(val split)/initial = %.3f ; Bayes(pop)/var(y) = %.3f"
    % (
        geo(A("bayes_val_split") / A("initial_val")),
        (A("bayes_val_split") / A("initial_val")).min(),
        (A("bayes_val_split") / A("initial_val")).max(),
        geo(A("krr_val_split") / A("initial_val")),
        geo(A("bayes_population") / A("var_y")),
    )
)
print(
    "  problems where the Bayes predictor removes less than 20%% of the initial validation loss: %d of %d ; less than 10%%: %d"
    % (int((A("bayes_val_split") / A("initial_val") > 0.8).sum()), N_PROBLEMS, int((A("bayes_val_split") / A("initial_val") > 0.9).sum()))
)
print(
    "  sampling noise of the validation split: |log(Bayes on val split / Bayes on 4000 fresh samples)| median %.3f, max %.3f"
    % (
        float(np.median(np.abs(np.log(A("bayes_val_split") / A("bayes_population"))))),
        float(np.max(np.abs(np.log(A("bayes_val_split") / A("bayes_population"))))),
    )
)


# ---------------------------------------------------------------------------------------------
# 3. Tuned SGD and Adam to 1000 steps: all learning-rate factors in one batched run per problem
# ---------------------------------------------------------------------------------------------
def batched_run(problem, optimizer_name, learning_rates, steps):
    """Native SGD / Adam (torch.optim defaults) over a batch of learning rates. Returns
    train [F, steps], val [F, steps+1], dead_step [F] (first 0-based step at which the repository's loop would
    have declared divergence; steps+1 when never)."""
    F = len(learning_rates)
    keys = pl.MANY_MINIMA_KEYS
    ps = [problem.initial_parameters[k].unsqueeze(0).repeat(F, *([1] * problem.initial_parameters[k].dim())).clone() for k in keys]
    lr = torch.tensor(learning_rates, dtype=torch.float32)
    x, y, xv, yv = problem.train_inputs, problem.train_targets, problem.validation_inputs, problem.validation_targets

    def losses(ps, inputs, targets):
        W1, b1, W2, b2, W3, b3 = ps
        h = torch.sin(torch.einsum("nd,fhd->fnh", inputs, W1) + b1[:, None, :])
        h = torch.tanh(torch.einsum("fnh,fkh->fnk", h, W2) + b2[:, None, :])
        out = torch.einsum("fnk,fok->fno", h, W3) + b3[:, None, :]
        return ((out - targets[None]) ** 2).mean(dim=(1, 2))

    train = np.full((F, steps), np.nan)
    val = np.full((F, steps + 1), np.nan)
    dead_step = np.full(F, steps + 1)
    alive = torch.ones(F, dtype=torch.bool)
    m = [torch.zeros_like(p) for p in ps]
    v = [torch.zeros_like(p) for p in ps]
    with torch.no_grad():
        val[:, 0] = losses(ps, xv, yv).numpy()
    for step in range(steps):
        ps = [p.requires_grad_(True) for p in ps]
        loss = losses(ps, x, y)
        finite = torch.isfinite(loss)
        newly_dead = alive & ~finite
        grads = torch.autograd.grad(torch.where(alive & finite, loss, torch.zeros_like(loss)).sum(), ps)
        with torch.no_grad():
            if newly_dead.any():
                dead_step[newly_dead.numpy()] = step
                alive = alive & finite
            train[alive.numpy(), step] = loss.detach()[alive].numpy()
            new_ps = []
            for i, (p, g) in enumerate(zip(ps, grads)):
                g = torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
                shape = (F,) + (1,) * (p.dim() - 1)
                if optimizer_name == "sgd":
                    update = -lr.view(shape) * g
                else:
                    m[i] = 0.9 * m[i] + 0.1 * g
                    v[i] = 0.999 * v[i] + 0.001 * g * g
                    m_hat = m[i] / (1 - 0.9 ** (step + 1))
                    v_hat = v[i] / (1 - 0.999 ** (step + 1))
                    update = -lr.view(shape) * m_hat / (v_hat.sqrt() + 1e-8)
                new_ps.append(p.detach() + update)
            bad = torch.zeros(F, dtype=torch.bool)
            for p in new_ps:
                bad |= ~torch.isfinite(p.reshape(F, -1)).all(dim=1)
            newly_dead = alive & bad
            if newly_dead.any():
                dead_step[newly_dead.numpy()] = step
                alive = alive & ~bad
            ps = [torch.where(alive.view((F,) + (1,) * (p.dim() - 1)), p, torch.zeros_like(p)) for p in new_ps]
            lr = torch.where(alive, lr, torch.zeros_like(lr))
            vloss = losses(ps, xv, yv)
            val[alive.numpy(), step + 1] = vloss[alive].numpy()
    return train, val, dead_step


config = pl.neat_config()
seeds = pl.seed_genomes(config)
STEPS = 1000
# equivalence of the native batched runs with the repository's graph rules (30 steps, 2 problems, 3 factors)
worst = 0.0
for name in ("sgd", "adam"):
    for pi in (0, 1):
        factors = [0.3, 1.0, 10.0]
        tr, va, dead = batched_run(problems[pi], name, [SEED_RULES[name][1] * f for f in factors], 30)
        for fi, f in enumerate(factors):
            curve = pl.run_curve(
                UpdateRuleOptimizer(scale_learning_rate(seeds[name], f), config.genome_config), pl.flat_from_repo_problem(problems[pi]), 30
            )
            ok = ~np.isnan(curve.val) & ~np.isnan(va[fi])
            worst = max(worst, float(np.max(np.abs(curve.val[ok] - va[fi][ok]) / curve.val[ok])))
            ok = ~np.isnan(curve.train) & ~np.isnan(tr[fi])
            worst = max(worst, float(np.max(np.abs(curve.train[ok] - tr[fi][ok]) / curve.train[ok])))
log("native batched SGD/Adam vs the repository's graph seeds over 30 steps: max relative difference of any loss value %.2e" % worst)

curves = {}
for name in ("sgd", "adam"):
    TR = np.zeros((N_PROBLEMS, len(FACTORS), STEPS))
    VA = np.zeros((N_PROBLEMS, len(FACTORS), STEPS + 1))
    DEAD = np.zeros((N_PROBLEMS, len(FACTORS)), dtype=int)
    for i, problem in enumerate(problems):
        TR[i], VA[i], DEAD[i] = batched_run(problem, name, [SEED_RULES[name][1] * f for f in FACTORS], STEPS)
    curves[name] = (TR, VA, DEAD)
    log("%s: %d problems x %d learning rates x %d steps done" % (name, N_PROBLEMS, len(FACTORS), STEPS))
np.savez_compressed(
    os.path.join(SCRATCH, "q1_curves.npz"),
    sgd_train=curves["sgd"][0],
    sgd_val=curves["sgd"][1],
    sgd_dead=curves["sgd"][2],
    adam_train=curves["adam"][0],
    adam_val=curves["adam"][1],
    adam_dead=curves["adam"][2],
)
with open(os.path.join(SCRATCH, "q1_floors.json"), "w") as handle:
    json.dump(rows, handle, indent=1)


def objective(TR, VA, DEAD, H, kind):
    """[problems, factors] log ratios at horizon H with the repository's divergence rule and cap."""
    if kind == "training_area":
        value = np.log(np.nanmean(TR[:, :, :H], axis=2) / TR[:, :, 0])
    elif kind == "final_validation":
        value = np.log(VA[:, :, H] / VA[:, :, 0])
    elif kind == "final_training":
        value = np.log(TR[:, :, min(H, TR.shape[2] - 1)] / TR[:, :, 0])
    value = np.clip(value, -CAP, CAP)
    value[DEAD < H] = CAP
    value[np.isnan(value)] = CAP
    return value


bayes_val = A("bayes_val_split")
krr_val = A("krr_val_split")
print("\n=== Tuned SGD and Adam (one learning rate for all 20 problems, chosen on these 20 problems) ===")
print("  rule  horizon tuned_by          lr      | geo-mean of: train_area  final_train  final_val | final_val/Bayes(val)  final_val/KRR(val)")
summary = {}
for name in ("sgd", "adam"):
    TR, VA, DEAD = curves[name]
    for H in (30, 150, 1000):
        for kind in ("training_area", "final_validation"):
            table = objective(TR, VA, DEAD, H, kind)
            best = int(np.argmin(table.mean(axis=0)))
            area = objective(TR, VA, DEAD, H, "training_area")[:, best]
            final_train = objective(TR, VA, DEAD, H, "final_training")[:, best]
            final_val = objective(TR, VA, DEAD, H, "final_validation")[:, best]
            summary[(name, H, kind)] = best
            print(
                "  %-5s %7d %-17s %-8.3g | %22.3f %12.3f %10.3f | %20.3f %19.3f"
                % (
                    name,
                    H,
                    kind,
                    SEED_RULES[name][1] * FACTORS[best],
                    math.exp(area.mean()),
                    math.exp(final_train.mean()),
                    math.exp(final_val.mean()),
                    geo(VA[:, best, H] / bayes_val) if (DEAD[:, best] >= H).all() else float("nan"),
                    geo(VA[:, best, H] / krr_val) if (DEAD[:, best] >= H).all() else float("nan"),
                )
            )

print("\n=== When does validation loss stop improving (1000-step runs)? ===")
print("  rule  lr tuned at/by            lr      | step of min val: median [q25,q75]  P(min<=30) P(min<=150) | rises after min by >1%: frac  by >5%: frac | geo-mean val(150)/min  val(1000)/min | val(1000) > val(0): frac")
for name in ("sgd", "adam"):
    TR, VA, DEAD = curves[name]
    for H, kind in ((30, "training_area"), (30, "final_validation"), (150, "final_validation"), (1000, "final_validation")):
        best = summary[(name, H, kind)]
        v = VA[:, best, :]
        if np.isnan(v).any():
            print("  %-5s (%d, %s) diverges before 1000 steps on %d problems" % (name, H, kind, int(np.isnan(v).any(axis=1).sum())))
            v = np.where(np.isnan(v), np.inf, v)
        t_star = v.argmin(axis=1)
        v_min = v.min(axis=1)
        rise1 = v[:, -1] > 1.01 * v_min
        rise5 = v[:, -1] > 1.05 * v_min
        finite = np.isfinite(v[:, -1])
        print(
            "  %-5s (%4d, %-16s) %-8.3g | %6.0f [%4.0f,%4.0f] %18.2f %11.2f | %27.2f %13.2f | %20.3f %14.3f | %10.2f"
            % (
                name,
                H,
                kind,
                SEED_RULES[name][1] * FACTORS[best],
                np.median(t_star),
                np.percentile(t_star, 25),
                np.percentile(t_star, 75),
                (t_star <= 30).mean(),
                (t_star <= 150).mean(),
                rise1.mean(),
                rise5.mean(),
                geo(v[:, 150] / v_min),
                geo(v[finite, -1] / v_min[finite]),
                (v[:, -1] > v[:, 0]).mean(),
            )
        )

print("\n=== How much of the reducible validation loss do the tuned rules remove? (reducible = initial - Bayes on the val split) ===")
initial = A("initial_val")
reducible = initial - bayes_val
print("  reducible/initial: median %.3f, min %.3f, max %.3f" % (np.median(reducible / initial), (reducible / initial).min(), (reducible / initial).max()))
for name in ("sgd", "adam"):
    TR, VA, DEAD = curves[name]
    for H in (30, 150, 1000):
        best = summary[(name, H, "final_validation")]
        closed = (initial - VA[:, best, H]) / reducible
        oracle = np.nanmin(np.where(np.isnan(VA[:, :, : H + 1]), np.inf, VA[:, :, : H + 1]), axis=(1, 2))
        closed_oracle = (initial - oracle) / reducible
        print(
            "  %-5s H=%4d lr tuned for final validation: fraction of reducible loss removed, median %.2f [q25 %.2f, q75 %.2f]; per-problem oracle over learning rate and stopping step <= H: median %.2f"
            % (name, H, np.median(closed), np.percentile(closed, 25), np.percentile(closed, 75), np.median(closed_oracle))
        )

log("done")
