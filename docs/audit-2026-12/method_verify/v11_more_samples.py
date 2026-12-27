"""5000 samples per task: (A) the auditor's protocol re-implemented (16 problems, seed 4242, tasks re-drawn for each
size), (B) a paired design: the same 16 tasks (same projections, same model initialization), the small data set being
the first n rows of the 5000-row draw. Six seeds at their run-0 area-tuned learning rates, not retuned."""
import math
import pickle
import random
import sys
import time
import warnings

from vc import *
from metrics import MSELoss
from models import ManyLossMinimaModel
from scipy.stats import spearmanr
from tasks import RegressionTask

mode = sys.argv[1]
task_seed = int(sys.argv[2]) if len(sys.argv) > 2 else 4242
config = new_config()
gc = config.genome_config
base = pickle.load(open(os.path.join(OUT, "base_run0.pkl"), "rb"))
names = ["sgd", "nesterov", "rmsprop", "adam", "adabelief", "lion"]
rules = {n: base["tuned"][n] for n in names}
NOISE = (math.pi / 10) ** 2


def as_problem(xtr, ytr, xva, yva, model):
    f = lambda a: torch.tensor(a, dtype=torch.float32)
    return eur.EvaluationProblem(f(xtr), f(ytr), f(xva), f(yva), {n: p.detach().clone() for n, p in model.named_parameters()}, model)


def draw_auditor_style(count, seed, num_samples):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(count):
            t = RegressionTask.random_init(num_samples=num_samples, silent=True)
            m = ManyLossMinimaModel(t.train_data.inputs.shape[-1])
            out.append(as_problem(t.train_data.inputs, t.train_data.outputs, t.valid_data.inputs, t.valid_data.outputs, m))
    return out


def draw_paired(count, seed):
    """Returns (small, large): same task function and initialization; small = first n rows of the 5000-row draw."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    small, large = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(count):
            true_dims, observed_dims = random.randint(1, 10), random.randint(1, 10)
            n_small = random.randint(100, 1000)
            ratio = max(0.5, min(random.random(), 0.7))
            t = RegressionTask(true_dims, observed_dims, [MSELoss()], 5000, ratio, silent=True)
            x = np.concatenate([t.train_data.inputs, t.valid_data.inputs]); y = np.concatenate([t.train_data.outputs, t.valid_data.outputs])
            m = ManyLossMinimaModel(observed_dims)
            cut = int(n_small * ratio)
            small.append(as_problem(x[:cut], y[:cut], x[cut:n_small], y[cut:n_small], m))
            large.append(as_problem(t.train_data.inputs, t.train_data.outputs, t.valid_data.inputs, t.valid_data.outputs, m))
    return small, large


def run(genome, p, steps=150):
    opt = urg.UpdateRuleOptimizer(genome, gc)
    params = {n: v.clone().requires_grad_(True) for n, v in p.initial_parameters.items()}
    prev = torch.zeros(())
    tr, va = [], {}
    for k in range(steps + 1):
        if k in (0, 30, 150):
            with torch.no_grad():
                va[k] = float(eur._mean_squared_error(p, params, p.validation_inputs, p.validation_targets))
        loss = eur._mean_squared_error(p, params, p.train_inputs, p.train_targets)
        lv = float(loss.detach())
        if not math.isfinite(lv):
            return None
        tr.append(lv)
        if k == steps:
            break
        ns = list(params)
        gs = torch.autograd.grad(loss, [params[n] for n in ns], allow_unused=True)
        new = opt.step(loss.detach(), prev, [(n, params[n].detach()) for n in ns], gs)
        params = {n: new[n].detach().requires_grad_(True) for n in ns}
        prev = loss.detach()
    return np.array(tr), va


def report(label, problems):
    t0 = time.perf_counter()
    ntr = [p.train_inputs.shape[0] for p in problems]
    npar = [sum(v.numel() for v in p.initial_parameters.values()) for p in problems]
    rows = {}
    for name, g in rules.items():
        res = [run(g, p) for p in problems]
        ok = [r for r in res if r is not None and all(math.isfinite(v) for v in r[1].values())]
        rows[name] = dict(a30=np.mean([math.log(np.mean(r[0][:30]) / r[0][0]) for r in ok]), v30=np.mean([math.log(r[1][30] / r[1][0]) for r in ok]),
                          a150=np.mean([math.log(np.mean(r[0][:150]) / r[0][0]) for r in ok]), v150=np.mean([math.log(r[1][150] / r[1][0]) for r in ok]),
                          up=sum(r[1][150] > r[1][30] for r in ok), below=sum(r[0][150] < NOISE for r in ok), n=len(ok))
    sec = time.perf_counter() - t0
    print(f"{label}: median n_train {int(np.median(ntr))}, median parameters {int(np.median(npar))}, params > n_train on {sum(a > b for a, b in zip(npar, ntr))}/{len(problems)}  [{sec:.0f}s]")
    for name, r in rows.items():
        print("   %-9s area30 %.3f val30 %.3f | area150 %.3f val150 %.3f | val150>val30 on %d/%d | train<noise@150 on %d/%d" % (
            name, math.exp(r["a30"]), math.exp(r["v30"]), math.exp(r["a150"]), math.exp(r["v150"]), r["up"], r["n"], r["below"], r["n"]))
    s30 = spearmanr([rows[n]["a30"] for n in names], [rows[n]["v30"] for n in names])
    s150 = spearmanr([rows[n]["a150"] for n in names], [rows[n]["v150"] for n in names])
    print("   Spearman(area, validation) over the 6 seeds: 30 steps %+.2f (p=%.2f), 150 steps %+.2f (p=%.2f)" % (s30.statistic, s30.pvalue, s150.statistic, s150.pvalue))
    return sec


if mode == "auditor":
    a = report("A current sizes (auditor-style draw, seed %d)" % task_seed, draw_auditor_style(16, task_seed, None))
    b = report("A 5000 samples   (auditor-style draw, seed %d)" % task_seed, draw_auditor_style(16, task_seed, 5000))
    print("   wall-clock ratio 5000 / current: %.2fx" % (b / a))
else:
    small, large = draw_paired(16, task_seed)
    a = report("B paired, first-n rows (seed %d)" % task_seed, small)
    b = report("B paired, all 5000 rows (seed %d)" % task_seed, large)
    print("   wall-clock ratio 5000 / current: %.2fx" % (b / a))
