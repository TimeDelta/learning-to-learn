"""(a) paired SGD-vs-Adam analysis from the saved Q1 curves; (b) metrics.canonical_log_distance edge case;
(c) can the second task family of tasks.py (HurstTargetTimeSeriesTransformTask) be instantiated?"""
import sys, time, math, json, random, warnings, signal
sys.path.insert(0, "/tmp/claude-0/s/053510900313/scratchpad/audit/tasks")
warnings.simplefilter("ignore")
import numpy as np, torch
from scipy.stats import wilcoxon
S = "/tmp/claude-0/s/053510900313/scratchpad/audit/tasks"
CAP = math.log(1e3)
z = np.load(S + "/q1_curves.npz")

def objective(name, H, kind):
    TR, VA, DEAD = z[name + "_train"], z[name + "_val"], z[name + "_dead"]
    v = np.log(np.nanmean(TR[:, :, :H], axis=2) / TR[:, :, 0]) if kind == "training_area" else np.log(VA[:, :, H] / VA[:, :, 0])
    v = np.clip(v, -CAP, CAP); v[DEAD < H] = CAP; v[np.isnan(v)] = CAP
    return v

print("(a) tuned SGD vs tuned Adam on the 20 problems (each with its own best single learning rate for that horizon and criterion)")
for H in (30, 150, 1000):
    for kind in ("final_validation", "training_area"):
        s, a = objective("sgd", H, kind), objective("adam", H, kind)
        sb, ab = s[:, s.mean(0).argmin()], a[:, a.mean(0).argmin()]
        d = ab - sb
        print("    H=%4d tuned for and measured by %-16s: mean log ratio SGD %.3f, Adam %.3f, Adam - SGD = %+.3f (SD of paired difference %.3f, Adam better on %d/20, Wilcoxon p = %.3g) ; SD between problems %.3f"
              % (H, kind, sb.mean(), ab.mean(), d.mean(), d.std(ddof=1), int((d < 0).sum()), wilcoxon(ab, sb).pvalue, ((sb + ab) / 2).std(ddof=1)))

import metrics
v = torch.tensor([1.0, 2.0, 3.0])
out = metrics.canonical_log_distance(v, torch.tensor([0.0]))
print("(b) canonical_log_distance(values of shape (3,), best_values of shape (1,)) returns shape", tuple(out.shape), "(a per-element result would have shape (3,))")
out2 = metrics.canonical_log_distance(torch.ones(4, 2), torch.zeros(2))
print("    values (4,2), best (2,) ->", tuple(out2.shape))

import tasks
class Timeout(Exception): pass
def handler(signum, frame): raise Timeout()
signal.signal(signal.SIGALRM, handler)
random.seed(0); np.random.seed(0)
signal.alarm(40)
t = time.perf_counter()
try:
    task = tasks.HurstTargetTimeSeriesTransformTask.random_init(num_samples=6, silent=True)
    dt = time.perf_counter() - t
    x, y = task.train_data.inputs, task.train_data.outputs
    print("(c) HurstTargetTimeSeriesTransformTask.random_init(num_samples=6) built in %.1f s; inputs %s outputs %s; features finite: %s; num_output_features %s"
          % (dt, x.shape, y.shape, bool(np.isfinite(np.array(task.features, dtype=float)).all()), task.train_data.num_output_features))
except Timeout:
    print("(c) HurstTargetTimeSeriesTransformTask.random_init(num_samples=6) did not finish in 40 s")
except Exception as error:
    print("(c) HurstTargetTimeSeriesTransformTask.random_init(num_samples=6) raised %s: %s (after %.1f s)" % (type(error).__name__, str(error)[:200], time.perf_counter() - t))
finally:
    signal.alarm(0)
