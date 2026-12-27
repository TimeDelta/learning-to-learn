"""method-2, proposed change 1, second option: a fresh training batch at every step. My own generator mirrors
data.generate_complex_regression_data but keeps the two projections so a task can be resampled.
Arms on the same 16 tasks and initializations: (i) one fixed training set of n rows (the current design),
(ii) a fresh batch of n rows at every step. Validation: one fixed set of 2000 rows per task for both arms.
Six seeds at their run-0 area-tuned learning rates, not retuned."""
import math
import pickle
import random
import sys
import time

from vc import *
from models import ManyLossMinimaModel
from scipy.stats import spearmanr

task_seed = int(sys.argv[1]) if len(sys.argv) > 1 else 4242
config = new_config()
gc = config.genome_config
base = pickle.load(open(os.path.join(OUT, "base_run0.pkl"), "rb"))
names = ["sgd", "nesterov", "rmsprop", "adam", "adabelief", "lion"]
rules = {n: base["tuned"][n] for n in names}
NOISE_STD = math.pi / 10


class Task:
    def __init__(self, latent_dim, observed_dim, rng):
        self.latent_dim, self.rng = latent_dim, rng
        self.p_in = rng.standard_normal((latent_dim, observed_dim))
        self.p_out = rng.standard_normal((latent_dim, 1))

    def sample(self, n):
        latent = self.rng.uniform(-math.pi / 2, math.pi / 2, size=(n, self.latent_dim))
        x = np.sin(latent @ self.p_in) + self.rng.normal(scale=NOISE_STD, size=(n, self.p_in.shape[1]))
        y = np.tanh(latent @ self.p_out) + self.rng.normal(scale=NOISE_STD, size=(n, 1))
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


random.seed(task_seed); np.random.seed(task_seed); torch.manual_seed(task_seed)
rng = np.random.default_rng(task_seed)
tasks = []
for _ in range(16):
    true_dims, observed_dims = random.randint(1, 10), random.randint(1, 10)
    n = int(random.randint(100, 1000) * max(0.5, min(random.random(), 0.7)))
    t = Task(true_dims, observed_dims, rng)
    model = ManyLossMinimaModel(observed_dims)
    init = {k: v.detach().clone() for k, v in model.named_parameters()}
    fixed = t.sample(n)
    big = t.sample(3000)
    val = t.sample(2000)
    stream = [t.sample(n) for _ in range(151)]  # the same stream of fresh batches for every rule
    tasks.append(dict(model=model, init=init, fixed=fixed, big=big, val=val, stream=stream, n=n))


def mse(model, params, x, y):
    return torch.nn.functional.mse_loss(torch.func.functional_call(model, params, (x,)), y)


def run(genome, task, fresh, steps=150):
    opt = urg.UpdateRuleOptimizer(genome, gc)
    params = {n: v.clone().requires_grad_(True) for n, v in task["init"].items()}
    prev = torch.zeros(())
    tr, va = [], {}
    for k in range(steps + 1):
        if k in (0, 30, 150):
            with torch.no_grad():
                va[k] = float(mse(task["model"], params, *task["val"]))
        x, y = task["stream"][k] if fresh is True else task["big" if fresh == "big" else "fixed"]
        loss = mse(task["model"], params, x, y)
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


for label, fresh in (("fixed training set of n rows (current design)", False), ("fixed training set of 3000 rows", "big"), ("fresh batch of n rows at every step", True)):
    t0 = time.perf_counter()
    rows = {}
    for name, g in rules.items():
        res = [run(g, t, fresh) for t in tasks]
        ok = [r for r in res if r is not None and all(math.isfinite(v) for v in r[1].values())]
        rows[name] = dict(a30=np.mean([math.log(np.mean(r[0][:30]) / r[0][0]) for r in ok]), v30=np.mean([math.log(r[1][30] / r[1][0]) for r in ok]),
                          a150=np.mean([math.log(np.mean(r[0][:150]) / r[0][0]) for r in ok]), v150=np.mean([math.log(r[1][150] / r[1][0]) for r in ok]),
                          up=sum(r[1][150] > r[1][30] for r in ok), n=len(ok))
    print("%s (task seed %d, median n %d)  [%.0fs]" % (label, task_seed, int(np.median([t["n"] for t in tasks])), time.perf_counter() - t0))
    for name, r in rows.items():
        print("   %-9s area30 %.3f val30 %.3f | area150 %.3f val150 %.3f | val150>val30 on %d/%d" % (name, math.exp(r["a30"]), math.exp(r["v30"]), math.exp(r["a150"]), math.exp(r["v150"]), r["up"], r["n"]))
    s30 = spearmanr([rows[n]["a30"] for n in names], [rows[n]["v30"] for n in names])
    s150 = spearmanr([rows[n]["a150"] for n in names], [rows[n]["v150"] for n in names])
    print("   Spearman(area, validation) over the 6 seeds: 30 steps %+.2f (p=%.2f), 150 steps %+.2f (p=%.2f)" % (s30.statistic, s30.pvalue, s150.statistic, s150.pvalue), flush=True)
