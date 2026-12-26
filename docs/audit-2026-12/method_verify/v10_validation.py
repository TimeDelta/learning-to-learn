"""method-2 checks on run 0: validation-tuned seeds, per-step curves, hindsight oracle, and an outside estimate of
how low validation loss can go on these tasks (kernel ridge / constant predictor)."""
import itertools
import math
import pickle
import time
import warnings

from vc import *
from scipy.stats import friedmanchisquare, wilcoxon

run = 0
seed_like_main(run)
config = new_config()
gc = config.genome_config
meta, held = problems_like_main(run)
NOISE = (math.pi / 10) ** 2
t0 = time.perf_counter()
vtuned, vtable = eur.tune_seed_learning_rates(gc, meta, 30, "final_validation")
print("validation-tuned factors:", {n: vtable[n]["best_factor"] for n in vtuned}, "(%.0fs)" % (time.perf_counter() - t0))
base = pickle.load(open(os.path.join(OUT, "base_run0.pkl"), "rb"))
final = {}
for name, g in vtuned.items():
    s = eur.score_rule(g, gc, held, 30)
    final[name] = np.array(s.per_problem_final_validation_log_ratio)
names = list(vtuned)
print("held-out validation ratio (30 steps), validation-tuned:", {n: round(gm(final[n]), 4) for n in names})
print("Friedman over the 10 validation-tuned seeds: p = %.3g" % friedmanchisquare(*[final[n] for n in names]).pvalue)
ps = []
for a, b in itertools.combinations(names, 2):
    d = final[a] - final[b]
    ps.append(wilcoxon(final[a], final[b]).pvalue if np.any(d != 0) else 1.0)
print("pairwise Wilcoxon: %d pairs, p<0.05: %d, Bonferroni (%.2g): %d, Holm: %d" % (
    len(ps), sum(p < 0.05 for p in ps), 0.05 / len(ps), sum(p < 0.05 / len(ps) for p in ps),
    (lambda sp: next((i for i, p in enumerate(sp) if p > 0.05 / (len(sp) - i)), len(sp)))(sorted(ps))))
best = min(names, key=lambda n: final[n].mean()); worst = max(names, key=lambda n: final[n].mean())
print("best %s %.4f worst %s %.4f spread %.1f%% (log %.4f)" % (best, gm(final[best]), worst, gm(final[worst]), 100 * (gm(final[worst]) / gm(final[best]) - 1), final[worst].mean() - final[best].mean()))


def curves(genome, problem, steps):
    opt = urg.UpdateRuleOptimizer(genome, gc)
    opt.reset()
    params = {n: v.clone().requires_grad_(True) for n, v in problem.initial_parameters.items()}
    prev = torch.zeros(())
    tr, va = [], []
    for k in range(steps + 1):
        with torch.no_grad():
            va.append(float(eur._mean_squared_error(problem, params, problem.validation_inputs, problem.validation_targets)))
        loss = eur._mean_squared_error(problem, params, problem.train_inputs, problem.train_targets)
        tr.append(float(loss.detach()))
        if k == steps:
            break
        names_ = list(params)
        gs = torch.autograd.grad(loss, [params[n] for n in names_], allow_unused=True)
        new = opt.step(loss.detach(), prev, [(n, params[n].detach()) for n in names_], gs)
        params = {n: new[n].detach().requires_grad_(True) for n in names_}
        prev = loss.detach()
    return np.array(tr), np.array(va)


rules = {"adabelief (area-tuned)": base["tuned"]["adabelief"], "sgd (validation-tuned)": vtuned["sgd"], "adam (validation-tuned)": vtuned["adam"]}
t0 = time.perf_counter()
C = {name: [curves(g, p, 150) for p in held] for name, g in rules.items()}
print("curves: %.0fs" % (time.perf_counter() - t0))
for name, cs in C.items():
    v30 = np.array([c[1][30] / c[1][0] for c in cs]); v150 = np.array([c[1][150] / c[1][0] for c in cs])
    bstep = np.array([int(np.argmin(c[1])) for c in cs])
    tr30 = np.array([c[0][30] for c in cs]); tr150 = np.array([c[0][150] for c in cs]); tr9 = np.array([c[0][9] for c in cs])
    area30 = np.array([math.log(np.mean(c[0][:30]) / c[0][0]) for c in cs])
    print("%-24s val ratio @30 %.4f @150 %.4f | median best step %d (IQR %d-%d) | train<noise var @30: %d/40, @150: %d/40 | val@150 > val@30 on %d/40 | val@30 > min-over-steps on %d/40 | area30 %.4f" % (
        name, gm(np.log(v30)), gm(np.log(v150)), int(np.median(bstep)), int(np.quantile(bstep, 0.25)), int(np.quantile(bstep, 0.75)), (tr30 < NOISE).sum(), (tr150 < NOISE).sum(),
        (v150 > v30).sum(), sum(c[1][30] > c[1].min() for c in cs), math.exp(area30.mean())))
oracle = np.min(np.stack([[c[1].min() / c[1][0] for c in cs] for cs in C.values()]), axis=0)
sgd30 = np.array([c[1][30] / c[1][0] for c in C["sgd (validation-tuned)"]])
print("hindsight oracle over 3 rules x 151 steps: %.4f | validation-tuned SGD @30: %.4f | gap %.4f log units | oracle < 0.95*SGD on %d/40" % (
    gm(np.log(oracle)), gm(np.log(sgd30)), np.log(sgd30).mean() - np.log(oracle).mean(), (oracle < 0.95 * sgd30).sum()))
for name, cs in C.items():
    own = np.array([c[1].min() / c[1][0] for c in cs])
    print("   early stopping with hindsight, %s alone: %.4f" % (name, gm(np.log(own))))
# outside estimates of the floor
v0 = np.array([c[1][0] for c in C["sgd (validation-tuned)"]])
const = []
krr = []
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for p in held:
        xtr, ytr, xva, yva = p.train_inputs.numpy(), p.train_targets.numpy().ravel(), p.validation_inputs.numpy(), p.validation_targets.numpy().ravel()
        const.append(float(np.mean((yva - ytr.mean()) ** 2)))
        gs = GridSearchCV(KernelRidge(kernel="rbf"), {"alpha": [0.03, 0.1, 0.3, 1.0, 3.0], "gamma": [0.03, 0.1, 0.3, 1.0]}, cv=5, scoring="neg_mean_squared_error")
        gs.fit(xtr, ytr)
        krr.append(float(np.mean((yva - gs.predict(xva)) ** 2)))
const, krr = np.array(const), np.array(krr)
print("initial validation loss: median %.3f | noise variance / initial: geometric mean %.4f" % (np.median(v0), gm(np.log(NOISE / v0))))
print("constant predictor (training mean) / initial: %.4f | kernel ridge (5-fold CV on training data only) / initial: %.4f | KRR below validation-tuned SGD@30 on %d/40, mean log gap %.4f" % (
    gm(np.log(const / v0)), gm(np.log(krr / v0)), (krr / v0 < sgd30).sum(), np.log(sgd30).mean() - np.log(krr / v0).mean()))
print("absolute validation MSE: SGD@30 median %.4f, KRR median %.4f, constant median %.4f, noise variance %.4f" % (np.median(sgd30 * v0), np.median(krr), np.median(const), NOISE))
pickle.dump(dict(final=final, vtable=vtable, curves=C, krr=krr, const=const), open(os.path.join(OUT, "validation_run0.pkl"), "wb"))
