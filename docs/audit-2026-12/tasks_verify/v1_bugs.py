"""Reviewer's own checks for finding tasks-7 (bugs in tasks.py / metrics.py / make_problems).
Run with cwd=/home/user/learning-to-learn, PYTHONPATH=/home/user/learning-to-learn."""
import random
import subprocess
import sys
import time
import warnings

import numpy as np
import torch

torch.set_num_threads(1)
PY = sys.executable

# ---- (5) import-time draws: fresh interpreters ----
snippet_without = "import random, numpy as np; random.seed(0); np.random.seed(0); print(repr(random.random()), repr(float(np.random.rand())))"
snippet_with = (
    "import random, numpy as np, warnings; warnings.simplefilter('ignore'); random.seed(0); np.random.seed(0); import tasks; "
    "print(repr(random.random()), repr(float(np.random.rand())), tasks.TASK_FEATURE_DIMS)"
)
print("[5] no import :", subprocess.run([PY, "-c", snippet_without], capture_output=True, text=True).stdout.strip())
r = subprocess.run([PY, "-c", snippet_with], capture_output=True, text=True)
print("[5] with import:", r.stdout.strip(), r.stderr.strip()[-300:])
# how many draws does the import consume from each generator, and from torch?
snippet_count = r"""
import random, numpy as np, torch, warnings
warnings.simplefilter('ignore')
random.seed(0); np.random.seed(0); torch.manual_seed(0)
s_py, s_np, s_t = random.getstate(), np.random.get_state()[1].copy(), torch.random.get_rng_state().clone()
pos_np = np.random.get_state()[2]
import tasks
print('python state changed', random.getstate() != s_py, '| numpy changed', not (np.random.get_state()[1] == s_np).all() or np.random.get_state()[2] != pos_np, '| torch changed', not bool((torch.random.get_rng_state() == s_t).all()))
"""
print("[5] ", subprocess.run([PY, "-c", snippet_count], capture_output=True, text=True).stdout.strip())

import tasks  # noqa: E402
from metrics import MSELoss, canonical_log_distance  # noqa: E402
from tasks import RegressionTask  # noqa: E402

warnings.simplefilter("ignore")

# ---- (1) output width ----
random.seed(77)
np.random.seed(77)
task = RegressionTask(true_dims=3, observed_dims=7, metrics=[MSELoss()], num_samples=200, train_ratio=0.6, silent=True)
print(
    "[1] inputs %s outputs %s -> num_input_features %d, num_output_features %d"
    % (task.train_data.inputs.shape, task.train_data.outputs.shape, task.train_data.num_input_features, task.train_data.num_output_features)
)
print("    number of feature functions:", len(task.feature_functions), "-> 4x =", 4 * len(task.feature_functions))

# ---- (3) what the feature functions compute ----
x_tr, x_va = task.train_data.inputs, task.valid_data.inputs
print("[3] rows: train %d, validation %d" % (len(x_tr), len(x_va)))
print("    np.percentile(x,25) =", round(float(np.percentile(x_tr, 25)), 4), "| per column:", np.round(np.percentile(x_tr, 25, axis=0), 3))
col_abs = np.abs(x_tr).sum(axis=0)
print(
    "    norm(x,1) = %.3f ; max column abs sum = %.3f ; entrywise L1 = %.3f"
    % (np.linalg.norm(x_tr, 1), col_abs.max(), np.abs(x_tr).sum())
)
print(
    "    norm(x,2) = %.3f ; largest singular value = %.3f ; Frobenius = %.3f"
    % (np.linalg.norm(x_tr, 2), np.linalg.svd(x_tr, compute_uv=False)[0], np.sqrt((x_tr**2).sum()))
)
print(
    "    size dependence: norm1 train %.2f vs validation %.2f ; sum|x| train %.2f vs validation %.2f ; norm2 train %.2f vs validation %.2f"
    % (np.linalg.norm(x_tr, 1), np.linalg.norm(x_va, 1), np.abs(x_tr).sum(), np.abs(x_va).sum(), np.linalg.norm(x_tr, 2), np.linalg.norm(x_va, 2))
)


# ---- (2) partition check ----
def cosine(a, b):
    fa = np.array([np.mean(f(a)) for f in task.feature_functions], dtype=float)
    fb = np.array([np.mean(f(b)) for f in task.feature_functions], dtype=float)
    return float(fa @ fb / (np.linalg.norm(fa) * np.linalg.norm(fb)))


print("[2] cosine as generated: inputs %.4f outputs %.4f" % (cosine(x_tr, x_va), cosine(task.train_data.outputs, task.valid_data.outputs)))
for shift in (1.0, 5.0, 50.0):
    print("    validation inputs*3 + %g: %.4f" % (shift, cosine(x_tr, 3 * x_va + shift)))
rng = np.random.default_rng(3)
print("    validation inputs replaced by N(0,1): %.4f" % cosine(x_tr, rng.standard_normal(x_va.shape)))
print("    validation inputs + 5 standard deviations: %.4f" % cosine(x_tr, x_va + 5 * x_tr.std()))
fa = np.array([np.mean(f(x_tr)) for f in task.feature_functions], dtype=float)
print("    training feature vector:", np.round(fa, 3))
lows = exacts = 0
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    random.seed(4242)
    np.random.seed(4242)
    for _ in range(300):
        RegressionTask.random_init(silent=True)
    lows = sum("low" in str(w.message) for w in caught)
    exacts = sum("Exact" in str(w.message) for w in caught)
print("    300 random tasks: low-cosine warnings %d, exact-match warnings %d" % (lows, exacts))
warnings.simplefilter("ignore")

# ---- (4) train ratio ----
rs = random.Random(9)
vals = np.array([max(0.5, min(rs.random(), 0.7)) for _ in range(200000)])
print("[4] P(=0.5) %.4f  P(=0.7) %.4f  P(between) %.4f" % ((vals == 0.5).mean(), (vals == 0.7).mean(), ((vals > 0.5) & (vals < 0.7)).mean()))

# ---- (7) canonical_log_distance ----
print("[7] (3,) vs (1,) ->", tuple(canonical_log_distance(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([0.0])).shape))
print("    (4,2) vs (2,) ->", tuple(canonical_log_distance(torch.ones(4, 2), torch.zeros(2)).shape))
print("    (2,) vs (2,) ->", tuple(canonical_log_distance(torch.ones(2), torch.zeros(2)).shape))
print("    (1,) vs (1,) ->", tuple(canonical_log_distance(torch.ones(1), torch.zeros(1)).shape))
print("    (3,) vs scalar float ->", tuple(canonical_log_distance(torch.ones(3), 0.0).shape))

# ---- (9) make_problems ----
import evolve_update_rules as eur  # noqa: E402

random.seed(5)
np.random.seed(5)
torch.manual_seed(5)
b = (random.getstate(), np.random.get_state(), torch.random.get_rng_state().clone())
first = eur.make_problems(6, 1000)
a = (random.getstate(), np.random.get_state(), torch.random.get_rng_state().clone())
print(
    "[9] state restored: python %s numpy %s torch %s"
    % (b[0] == a[0], bool((b[1][1] == a[1][1]).all() and b[1][2:] == a[1][2:]), bool((b[2] == a[2]).all()))
)
random.seed(6)
np.random.seed(6)
torch.manual_seed(6)
_ = [random.random() for _ in range(17)], np.random.rand(5), torch.rand(3)
second = eur.make_problems(6, 1000)
third = eur.make_problems(3, 1000)


def same(p, q):
    return (
        torch.equal(p.train_inputs, q.train_inputs)
        and torch.equal(p.train_targets, q.train_targets)
        and torch.equal(p.validation_inputs, q.validation_inputs)
        and torch.equal(p.validation_targets, q.validation_targets)
        and all(torch.equal(p.initial_parameters[k], q.initial_parameters[k]) for k in p.initial_parameters)
    )


print("    same seed, other ambient state:", all(same(p, q) for p, q in zip(first, second)), "| prefix (3 of 6):", all(same(p, q) for p, q in zip(first, third)))
code = (
    "import warnings; warnings.simplefilter('ignore'); import hashlib, evolve_update_rules as e, torch; "
    "p=e.make_problems(4,1000); h=hashlib.sha256(); "
    "[h.update(t.numpy().tobytes()) for q in p for t in (q.train_inputs,q.train_targets,q.validation_inputs,q.validation_targets,*q.initial_parameters.values())]; print(h.hexdigest()[:16])"
)
print("    digests from 3 fresh processes:", {subprocess.run([PY, "-c", code], capture_output=True, text=True).stdout.strip() for _ in range(3)})
other = eur.make_problems(6, 1001)
print("    different seed gives different problems:", not any(p.train_inputs.shape == q.train_inputs.shape and same(p, q) for p, q in zip(first, other)))

# ---- (10) sizes ----
for label, seed, count in (("meta-training (seed 1000, 8)", 1000, 8), ("held-out (seed 2000000, 40)", 2_000_000, 40), ("held-out first 20", 2_000_000, 20)):
    ps = eur.make_problems(count, seed)
    n_tr = np.array([p.train_inputs.shape[0] for p in ps])
    n_va = np.array([p.validation_inputs.shape[0] for p in ps])
    n_par = np.array([sum(v.numel() for v in p.initial_parameters.values()) for p in ps])
    print(
        "[10] %s: validation n %d..%d (median %d) ; train n %d..%d ; parameters %d..%d ; parameters > train points on %d of %d"
        % (label, n_va.min(), n_va.max(), np.median(n_va), n_tr.min(), n_tr.max(), n_par.min(), n_par.max(), int((n_par > n_tr).sum()), count)
    )

# ---- (8) Hurst task ----
import signal  # noqa: E402


def handler(signum, frame):
    raise TimeoutError()


signal.signal(signal.SIGALRM, handler)
for seed in (0, 1):
    random.seed(seed)
    np.random.seed(seed)
    signal.alarm(60)
    t0 = time.perf_counter()
    try:
        h = tasks.HurstTargetTimeSeriesTransformTask.random_init(num_samples=6, silent=True)
        dt = time.perf_counter() - t0
        xin, yout = h.train_data.inputs, h.train_data.outputs
        # are inputs and outputs related? correlation of matching entries across samples
        allx = np.concatenate([h.train_data.inputs, h.valid_data.inputs]).reshape(6, -1)
        ally = np.concatenate([h.train_data.outputs, h.valid_data.outputs]).reshape(6, -1)
        print("[8] seed %d: built in %.1f s ; inputs %s outputs %s ; identical arrays: %s" % (seed, dt, xin.shape, yout.shape, np.array_equal(allx, ally)))
    except TimeoutError:
        print("[8] seed %d: not finished in 60 s" % seed)
    except Exception as error:  # noqa: BLE001
        print("[8] seed %d: raised %s %s" % (seed, type(error).__name__, str(error)[:200]))
    finally:
        signal.alarm(0)
