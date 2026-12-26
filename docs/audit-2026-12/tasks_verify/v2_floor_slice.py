"""Reviewer's own estimate of the irreducible validation loss of the first 20 held-out problems of README run 0.
Three reference predictors, none of which sees the validation split:
  IS  : E[y|x] by self-normalised importance sampling from the prior of z with the replayed generator parameters
        (200k prior draws; 2M for problems whose median effective sample size is below 300)
  HGB : sklearn HistGradientBoostingRegressor fitted on 30k fresh draws of the same task
  KRR : RBF kernel ridge tuned by 3-fold CV on the problem's own training split
cwd=/home/user/learning-to-learn, PYTHONPATH=/home/user/learning-to-learn:<this directory>"""
import json
import os
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.simplefilter("ignore")
import numpy as np
import torch

import evolve_update_rules as eur
import vlib

torch.set_num_threads(1)
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV

import sys
N = 20
SEED = 2_000_000
START = int(sys.argv[1]) if len(sys.argv) > 1 else 0
STOP = int(sys.argv[2]) if len(sys.argv) > 2 else N
t0 = time.perf_counter()
problems = eur.make_problems(N, SEED)
pars = vlib.replay_generator(N, SEED)
exact = True
for p, par in zip(problems, pars):
    cut = par["cut"]
    exact &= bool(np.array_equal(par["x"][:cut].astype(np.float32), p.train_inputs.numpy()))
    exact &= bool(np.array_equal(par["y"][cut:].astype(np.float32), p.validation_targets.numpy()))
    exact &= bool(np.array_equal(par["x"][cut:].astype(np.float32), p.validation_inputs.numpy()))
print("replayed generator reproduces every train/validation tensor exactly:", exact, flush=True)


def posterior_mean(par, queries, rng, draws, block=200_000, chunk=200):
    """Self-normalised IS estimate of E[tanh(z.p_out) | x] and the effective sample size per query."""
    num = np.zeros(len(queries))
    den = np.zeros(len(queries))
    den2 = np.zeros(len(queries))
    shift = np.full(len(queries), -np.inf)  # running max of the log weight, for stability across blocks
    q_all = queries.astype(np.float32)
    done = 0
    while done < draws:
        z = rng.uniform(-np.pi / 2, np.pi / 2, size=(block, par["latent"]))
        s = np.sin(z @ par["p_in"]).astype(np.float32)
        t = np.tanh(z @ par["p_out"])[:, 0]
        s2 = (s**2).sum(1)
        for i in range(0, len(q_all), chunk):
            q = q_all[i : i + chunk]
            logw = -((q**2).sum(1)[:, None] - 2.0 * q @ s.T + s2[None, :]).astype(np.float64) / (2.0 * vlib.SIGMA**2)
            new_shift = np.maximum(shift[i : i + chunk], logw.max(1))
            rescale = np.exp(shift[i : i + chunk] - new_shift)  # 0 on the first block
            w = np.exp(logw - new_shift[:, None])
            num[i : i + chunk] = num[i : i + chunk] * rescale + w @ t
            den[i : i + chunk] = den[i : i + chunk] * rescale + w.sum(1)
            den2[i : i + chunk] = den2[i : i + chunk] * rescale**2 + (w**2).sum(1)
            shift[i : i + chunk] = new_shift
        done += block
    return num / den, den**2 / den2


rng = np.random.default_rng(777 + START)
rows = []
for index, (p, par) in enumerate(zip(problems, pars)):
    if index < START or index >= STOP:
        continue
    xv = p.validation_inputs.numpy().astype(np.float64)
    yv = p.validation_targets.numpy().astype(np.float64)[:, 0]
    xt = p.train_inputs.numpy().astype(np.float64)
    yt = p.train_targets.numpy().astype(np.float64)[:, 0]
    x_new, y_new = vlib.draw_from_generator(par, 4000, rng)
    y_new = y_new[:, 0]
    pred_v, ess_v = posterior_mean(par, xv, rng, 200_000)
    pred_n, ess_n = posterior_mean(par, x_new, rng, 200_000)
    draws_used = 200_000
    if np.median(ess_v) < 300:
        pred_v, ess_v = posterior_mean(par, xv, rng, 2_000_000)
        pred_n2, _ = posterior_mean(par, x_new[:1500], rng, 2_000_000)
        pred_n = np.concatenate([pred_n2, pred_n[1500:]])  # only the first 1500 fresh points get the larger sample
        draws_used = 2_000_000
    is_val = float(np.mean((yv - pred_v) ** 2))
    is_new = float(np.mean((y_new[:1500] - pred_n[:1500]) ** 2)) if draws_used > 200_000 else float(np.mean((y_new - pred_n) ** 2))

    x_big, y_big = vlib.draw_from_generator(par, 30_000, rng)
    hgb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, early_stopping=True, validation_fraction=0.15, random_state=0)
    hgb.fit(x_big, y_big[:, 0])
    hgb_val = float(np.mean((yv - hgb.predict(xv)) ** 2))
    hgb_new = float(np.mean((y_new - hgb.predict(x_new)) ** 2))

    search = GridSearchCV(
        KernelRidge(kernel="rbf"),
        {"alpha": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0], "gamma": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]},
        cv=3,
        scoring="neg_mean_squared_error",
    )
    search.fit(xt, yt)
    krr_val = float(np.mean((yv - search.predict(xv)) ** 2))
    krr_new = float(np.mean((y_new - search.predict(x_new)) ** 2))
    with torch.no_grad():
        init_val = float(torch.nn.functional.mse_loss(p.model(p.validation_inputs), p.validation_targets))
    rows.append(
        dict(
            problem=index, latent=par["latent"], observed=par["observed"], n_train=len(xt), n_val=len(xv),
            n_param=int(sum(v.numel() for v in p.initial_parameters.values())),
            var_y=float(np.var(y_new)), init_val=init_val, mean_predictor_val=float(np.mean((yv - yt.mean()) ** 2)),
            is_val=is_val, is_new=is_new, ess=float(np.median(ess_v)), draws=draws_used,
            hgb_val=hgb_val, hgb_new=hgb_new, krr_val=krr_val, krr_new=krr_new,
        )
    )
    r = rows[-1]
    print(
        "p%2d lat %2d obs %2d ntr %3d nva %3d | var(y) %.3f init %.3f meanpred %.3f | IS val %.3f new %.3f (ESS %6.0f, %dk) | HGB val %.3f new %.3f | KRR val %.3f new %.3f | floor/init %.3f  [%.0fs]"
        % (index, r["latent"], r["observed"], r["n_train"], r["n_val"], r["var_y"], r["init_val"], r["mean_predictor_val"], is_val, is_new, r["ess"], draws_used // 1000, hgb_val, hgb_new, krr_val, krr_new, min(is_val, hgb_val, krr_val) / init_val, time.perf_counter() - t0),
        flush=True,
    )
if START != 0 or STOP != N:
    print("[%.0fs] slice done" % (time.perf_counter() - t0))
    sys.exit(0)
with open("/tmp/claude-0/s/053510900313/scratchpad/audit/tasks_verify/v2_floors.json", "w") as handle:
    json.dump(rows, handle, indent=1)

A = lambda key: np.array([r[key] for r in rows])  # noqa: E731
geo = lambda v: float(np.exp(np.mean(np.log(v))))  # noqa: E731
init = A("init_val")
for label, floor in (
    ("min(IS, KRR)  [the auditor's definition]", np.minimum(A("is_val"), A("krr_val"))),
    ("min(IS, HGB, KRR)", np.minimum.reduce([A("is_val"), A("hgb_val"), A("krr_val")])),
    ("IS only", A("is_val")),
    ("KRR only", A("krr_val")),
    ("HGB only", A("hgb_val")),
):
    ratio = floor / init
    print(
        "%-42s floor/initial: geometric mean %.3f median %.3f min %.3f max %.3f | above 0.8: %d, above 0.9: %d, above 0.95: %d of %d"
        % (label, geo(ratio), np.median(ratio), ratio.min(), ratio.max(), int((ratio > 0.8).sum()), int((ratio > 0.9).sum()), int((ratio > 0.95).sum()), N)
    )
ratio = np.minimum(A("is_val"), A("krr_val")) / init
lat = A("latent")
print("latent <= 3:", np.round(ratio[lat <= 3], 2).tolist(), "| latent >= 5:", np.round(ratio[lat >= 5], 2).tolist(), "| latent == 4: none" if not (lat == 4).any() else "")
print("of the latent >= 5 problems, floor/initial >= 0.71 on %d of %d" % (int((ratio[lat >= 5] >= 0.705).sum()), int((lat >= 5).sum())))
population_floor = np.minimum.reduce([A("is_new"), A("hgb_new")])
print("population floor (best of IS, HGB on fresh draws) / var(y): geometric mean %.3f, median %.3f" % (geo(population_floor / A("var_y")), np.median(population_floor / A("var_y"))))
noise = np.abs(np.log(A("is_val") / A("is_new")))
print("|log(IS loss on the validation split / IS loss on fresh draws)|: median %.3f, max %.3f" % (np.median(noise), noise.max()))
noise_h = np.abs(np.log(A("hgb_val") / A("hgb_new")))
print("|log(HGB loss on the validation split / HGB loss on 4000 fresh draws)|: median %.3f, max %.3f" % (np.median(noise_h), noise_h.max()))
print("KRR below IS on %d of %d validation splits ; problems with median ESS < 50 at 200k/2M draws: %s" % (int((A("krr_val") < A("is_val")).sum()), N, [r["problem"] for r in rows if r["ess"] < 50]))
print("[%.0fs] done" % (time.perf_counter() - t0))
