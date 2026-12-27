"""Outside estimate of how low validation loss can go on the 40 held-out problems of run 0: constant predictor and
kernel ridge regression chosen by 5-fold CV on the training split only (own closed-form implementation, single thread)."""
import math
import pickle

from vc import *

seed_like_main(0)
config = new_config()
gc = config.genome_config
meta, held = problems_like_main(0)
NOISE = (math.pi / 10) ** 2
base = pickle.load(open(os.path.join(OUT, "base_run0.pkl"), "rb"))


def krr_fit_predict(xtr, ytr, xte, gamma, alpha):
    mu = ytr.mean()
    d = ((xtr[:, None, :] - xtr[None, :, :]) ** 2).sum(-1)
    K = np.exp(-gamma * d)
    coef = np.linalg.solve(K + alpha * np.eye(len(xtr)), ytr - mu)
    dt = ((xte[:, None, :] - xtr[None, :, :]) ** 2).sum(-1)
    return np.exp(-gamma * dt) @ coef + mu


v0, const, krr = [], [], []
rng = np.random.default_rng(0)
for p in held:
    xtr, ytr = p.train_inputs.numpy().astype(np.float64), p.train_targets.numpy().ravel().astype(np.float64)
    xva, yva = p.validation_inputs.numpy().astype(np.float64), p.validation_targets.numpy().ravel().astype(np.float64)
    with torch.no_grad():
        v0.append(float(eur._mean_squared_error(p, p.initial_parameters, p.validation_inputs, p.validation_targets)))
    const.append(float(np.mean((yva - ytr.mean()) ** 2)))
    idx = rng.permutation(len(xtr)); folds = np.array_split(idx, 5)
    best = None
    for gamma in (0.03, 0.1, 0.3, 1.0):
        for alpha in (0.1, 0.3, 1.0, 3.0):
            err = 0.0
            for f in folds:
                tr = np.setdiff1d(idx, f)
                err += float(((krr_fit_predict(xtr[tr], ytr[tr], xtr[f], gamma, alpha) - ytr[f]) ** 2).sum())
            if best is None or err < best[0]:
                best = (err, gamma, alpha)
    krr.append(float(np.mean((krr_fit_predict(xtr, ytr, xva, best[1], best[2]) - yva) ** 2)))
v0, const, krr = np.array(v0), np.array(const), np.array(krr)
# validation-tuned SGD at 30 steps (factor 3 = the same genome as the area-tuned SGD in run 0)
sgd = np.exp(base["res"][30]["sgd"]["final"])
nes = np.exp(base["res"][30]["nesterov"]["final"])
print("initial validation MSE: median %.3f | label-noise variance %.4f | noise variance / initial (geometric mean) %.4f" % (np.median(v0), NOISE, gm(np.log(NOISE / v0))))
print("geometric mean of validation MSE / initial: tuned SGD@30 %.4f | constant predictor (training mean) %.4f | kernel ridge (CV on training split) %.4f" % (
    gm(np.log(sgd)), gm(np.log(const / v0)), gm(np.log(krr / v0))))
print("kernel ridge below tuned SGD@30 on %d/40 problems; mean log gap SGD - KRR = %.4f (ratio %.3f); below the constant predictor on %d/40" % (
    (krr / v0 < sgd).sum(), np.log(sgd).mean() - np.log(krr / v0).mean(), math.exp(np.log(krr / v0).mean() - np.log(sgd).mean()), (krr < const).sum()))
print("tuned SGD@30 below the constant predictor on %d/40; mean log gap constant - SGD = %.4f" % ((sgd * v0 < const).sum(), np.log(const / v0).mean() - np.log(sgd).mean()))
print("absolute validation MSE medians: SGD@30 %.4f | KRR %.4f | constant %.4f" % (np.median(sgd * v0), np.median(krr), np.median(const)))
