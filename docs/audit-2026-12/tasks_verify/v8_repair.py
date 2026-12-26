"""tasks-1, proposed change 4 (marked 'not run' by the auditor): would the repaired generator reach
'floor below 0.5 of the initial loss on every problem'?
  variant 1: latent_dim <= min(3, observed_dim), noise pi/50
  variant 2: projections scaled by 1/sqrt(latent_dim), noise pi/50
Reference floor = min(IS posterior mean, HistGradientBoosting on 20k draws), on 400 fresh validation points; the initial
loss is that of a default-initialised ManyLossMinimaModel on the same points."""
import math
import os
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.simplefilter("ignore")
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

from models import ManyLossMinimaModel

torch.set_num_threads(1)
variant = int(sys.argv[1])
TASKS = int(sys.argv[2]) if len(sys.argv) > 2 else 36
SIGMA = math.pi / 50 if variant in (1, 2) else math.pi / 10
rng = np.random.default_rng(900 + variant)
torch.manual_seed(900 + variant)
t0 = time.perf_counter()


def draw(par, n):
    z = rng.uniform(-np.pi / 2, np.pi / 2, size=(n, par["latent"]))
    x = np.sin(z @ par["p_in"]) + rng.normal(scale=SIGMA, size=(n, par["observed"]))
    y = np.tanh(z @ par["p_out"])[:, 0] + rng.normal(scale=SIGMA, size=n)
    return x, y


def posterior_mean(par, queries, draws=200_000, chunk=200):
    z = rng.uniform(-np.pi / 2, np.pi / 2, size=(draws, par["latent"]))
    s = np.sin(z @ par["p_in"]).astype(np.float32)
    t = np.tanh(z @ par["p_out"])[:, 0]
    s2 = (s**2).sum(1)
    out, ess = np.empty(len(queries)), np.empty(len(queries))
    for i in range(0, len(queries), chunk):
        q = queries[i : i + chunk].astype(np.float32)
        logw = -((q**2).sum(1)[:, None] - 2.0 * q @ s.T + s2[None, :]).astype(np.float64) / (2 * SIGMA**2)
        w = np.exp(logw - logw.max(1, keepdims=True))
        out[i : i + chunk] = (w @ t) / w.sum(1)
        ess[i : i + chunk] = w.sum(1) ** 2 / (w**2).sum(1)
    return out, ess


rows = []
for index in range(TASKS):
    if variant == 1:
        observed = int(rng.integers(1, 11))
        latent = int(rng.integers(1, min(3, observed) + 1))
        scale = 1.0
    elif variant == 2:
        latent, observed = int(rng.integers(1, 11)), int(rng.integers(1, 11))
        scale = 1.0 / math.sqrt(latent)
    else:  # 0: the current generator, as a control
        latent, observed = int(rng.integers(1, 11)), int(rng.integers(1, 11))
        scale = 1.0
    par = dict(latent=latent, observed=observed, p_in=rng.standard_normal((latent, observed)) * scale, p_out=rng.standard_normal((latent, 1)) * scale)
    xv, yv = draw(par, 400)
    pred, ess = posterior_mean(par, xv)
    is_loss = float(np.mean((yv - pred) ** 2))
    xb, yb = draw(par, 20_000)
    hgb = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, early_stopping=True, random_state=0).fit(xb, yb)
    hgb_loss = float(np.mean((yv - hgb.predict(xv)) ** 2))
    model = ManyLossMinimaModel(observed)
    with torch.no_grad():
        init = float(torch.nn.functional.mse_loss(model(torch.tensor(xv, dtype=torch.float32)), torch.tensor(yv, dtype=torch.float32).unsqueeze(-1)))
    rows.append(dict(latent=latent, observed=observed, init=init, var=float(np.var(yv)), is_loss=is_loss, ess=float(np.median(ess)), hgb=hgb_loss, noise=SIGMA**2))
r = rows
A = lambda k: np.array([x[k] for x in r])  # noqa: E731
floor = np.minimum(A("is_loss"), A("hgb"))
ratio = floor / A("init")
reliable = A("ess") >= 100
print("variant %d, %d tasks, noise variance %.4f [%.0fs]" % (variant, TASKS, SIGMA**2, time.perf_counter() - t0))
print("  reference floor / initial loss: median %.3f, geometric mean %.3f, min %.3f, max %.3f" % (np.median(ratio), np.exp(np.mean(np.log(ratio))), ratio.min(), ratio.max()))
print("  tasks with floor/initial above 0.5: %d of %d (%.0f%%) ; of these with IS effective sample size >= 100 (floor estimate reliable): %d" % (int((ratio > 0.5).sum()), TASKS, 100 * (ratio > 0.5).mean(), int(((ratio > 0.5) & reliable).sum())))
frac = float(((ratio > 0.5) & reliable).mean())
print("  lower bound on P(a task has floor/initial > 0.5) = %.2f -> P(all 12 held-out tasks below 0.5) <= %.3f" % (frac, (1 - frac) ** 12))
print("  tasks above 0.5 (latent, observed, floor/initial, ESS):", [(x["latent"], x["observed"], round(float(q), 2), int(x["ess"])) for x, q in zip(r, ratio) if q > 0.5][:20])
print("  floor/var(y): median %.3f ; noise variance / var(y): median %.3f" % (np.median(floor / A("var")), np.median(A("noise") / A("var"))))
