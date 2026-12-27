"""Q2: checks of suspected bugs in tasks.py / data.py / evolve_update_rules.make_problems.

Run with cwd=/home/user/learning-to-learn:
    /home/user/.venvs/ltl/bin/python /tmp/claude-0/s/053510900313/scratchpad/audit/tasks/q2_bugs.py
"""
import collections
import random
import subprocess
import sys
import time
import warnings

import numpy as np
import torch

torch.set_num_threads(1)

PY = sys.executable

# ---------------------------------------------------------------------------------------------
# 1. Import-time side effects of tasks.py on the global random state
# ---------------------------------------------------------------------------------------------
code = r"""
import random, numpy as np, warnings
warnings.simplefilter("ignore")
random.seed(0); np.random.seed(0)
a = (random.random(), float(np.random.rand()))
random.seed(0); np.random.seed(0)
import tasks
b = (random.random(), float(np.random.rand()))
print(a); print(b); print("same_python", a[0] == b[0], "same_numpy", a[1] == b[1])
"""
out = subprocess.run([PY, "-c", code], capture_output=True, text=True)
print("[1] seed, then import tasks: first draws without / with the import")
print(out.stdout.strip())
print(out.stderr.strip()[-400:])

code = r"""
import time, warnings
t = time.perf_counter()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    import tasks
print("import seconds", round(time.perf_counter() - t, 2), "warnings at import", len(caught))
for w in caught[:6]:
    print("   ", w.category.__name__, str(w.message)[:110])
print("TASK_FEATURE_DIMS", tasks.TASK_FEATURE_DIMS)
"""
out = subprocess.run([PY, "-W", "always", "-c", code], capture_output=True, text=True)
print("[1b] warnings raised by the import-time RegressionTask.random_init(num_samples=4)")
print(out.stdout.strip())

# how often does the import itself warn, over different interpreter hash seeds / entropy? (state is unseeded)
counts = collections.Counter()
for _ in range(8):
    out = subprocess.run(
        [PY, "-W", "always", "-c", "import warnings\nwith warnings.catch_warnings(record=True) as c:\n    warnings.simplefilter('always')\n    import tasks\nprint(len(c))"],
        capture_output=True,
        text=True,
    )
    counts[out.stdout.strip()] += 1
print("[1c] number of warnings per fresh import over 8 interpreter starts:", dict(counts))

# ---------------------------------------------------------------------------------------------
import tasks  # noqa: E402
from tasks import RegressionTask, TaskDataset  # noqa: E402
from metrics import MSELoss  # noqa: E402

warnings.simplefilter("ignore")

# 2. num_output_features
random.seed(1)
np.random.seed(1)
t = RegressionTask(true_dims=3, observed_dims=7, metrics=[MSELoss()], num_samples=200, train_ratio=0.6, silent=True)
print(
    "[2] observed_dims=7: inputs",
    t.train_data.inputs.shape,
    "outputs",
    t.train_data.outputs.shape,
    "num_input_features",
    t.train_data.num_input_features,
    "num_output_features",
    t.train_data.num_output_features,
    "(true output width is %d)" % t.train_data.outputs.shape[-1],
)

# 3. feature vector: which entries are what, percentile without axis, norms
names = [
    "true_dims",
    "observed_dims",
    "mean",
    "std",
    "min",
    "max",
    "median",
    "p25(no axis)",
    "p75(no axis)",
    "norm1",
    "norm2",
    "sum_abs",
    "skew",
    "kurtosis",
    "num_samples",
    "train_ratio",
    "n_in_feat",
    "n_out_feat",
]
print("[3] feature vectors of the task above (train n=%d, valid n=%d)" % (len(t.train_data), len(t.valid_data)))
print("     %-14s %12s %12s %12s %12s" % ("feature", "train_in", "valid_in", "train_out", "valid_out"))
for i, n in enumerate(names):
    print("     %-14s %12.4f %12.4f %12.4f %12.4f" % (n, t.features[0][i], t.features[2][i], t.features[1][i], t.features[3][i]))
x = t.train_data.inputs
print(
    "     np.percentile(x,25) pooled = %.4f ; mean of per-column percentiles = %.4f ; per-column = %s"
    % (np.percentile(x, 25), np.percentile(x, 25, axis=0).mean(), np.round(np.percentile(x, 25, axis=0), 3))
)
print(
    "     np.linalg.norm(x,1) = %.2f is the max column abs-sum (matrix norm), entrywise L1 = %.2f ; np.linalg.norm(x,2) = %.2f is the largest singular value, Frobenius = %.2f"
    % (np.linalg.norm(x, 1), np.abs(x).sum(), np.linalg.norm(x, 2), np.linalg.norm(x))
)

# 4. check_partition_similarity: can it ever detect a shifted partition?
import torch.nn.functional as F  # noqa: E402


def cos_for(train_arr, valid_arr, task):
    f_tr = [np.mean(func(train_arr)) for func in task.feature_functions]
    f_va = [np.mean(func(valid_arr)) for func in task.feature_functions]
    return float(F.cosine_similarity(torch.tensor(f_tr), torch.tensor(f_va), dim=0))


print("[4] cosine similarity used by check_partition_similarity (warns below 0.85)")
print("     identical distribution (as generated): inputs %.5f" % cos_for(t.train_data.inputs, t.valid_data.inputs, t))
for shift in (1.0, 5.0, 50.0):
    print(
        "     validation inputs shifted by +%-5g and scaled x3: cos = %.5f"
        % (shift, cos_for(t.train_data.inputs, 3.0 * t.valid_data.inputs + shift, t))
    )
print("     validation inputs replaced by pure N(0,1) noise: cos = %.5f" % cos_for(t.train_data.inputs, np.random.randn(*t.valid_data.inputs.shape), t))
print("     validation inputs = -train distribution (sign flipped): cos = %.5f" % cos_for(t.train_data.inputs, -t.valid_data.inputs, t))

# warnings over many random tasks
n_warn_low = n_warn_exact = 0
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    random.seed(5)
    np.random.seed(5)
    for _ in range(300):
        RegressionTask.random_init(silent=True)
low = sum("low" in str(w.message) for w in caught)
exact = sum("Exact" in str(w.message) for w in caught)
print("     300 RegressionTask.random_init(): 'low cosine' warnings %d, 'exact match' warnings %d" % (low, exact))

# 5. distribution of train_ratio and of the sizes
random.seed(0)
ratios = [max(0.5, min(random.random(), 0.7)) for _ in range(100000)]
ratios = np.array(ratios)
print(
    "[5] train_ratio = max(0.5, min(U(0,1), 0.7)): P(==0.5) = %.3f, P(==0.7) = %.3f, P(strictly between) = %.3f"
    % ((ratios == 0.5).mean(), (ratios == 0.7).mean(), ((ratios > 0.5) & (ratios < 0.7)).mean())
)

# 6. make_problems: determinism, restoration of state, sizes
import evolve_update_rules as eur  # noqa: E402

random.seed(123)
np.random.seed(123)
torch.manual_seed(123)
before = (random.getstate(), np.random.get_state()[1].copy(), torch.random.get_rng_state().clone())
p1 = eur.make_problems(6, 1000)
after = (random.getstate(), np.random.get_state()[1].copy(), torch.random.get_rng_state().clone())
print(
    "[6] make_problems restores state: python %s numpy %s torch %s"
    % (before[0] == after[0], bool((before[1] == after[1]).all()), bool((before[2] == after[2]).all()))
)
random.seed(999)
np.random.seed(999)
torch.manual_seed(999)
p2 = eur.make_problems(6, 1000)
same = all(
    torch.equal(a.train_inputs, b.train_inputs)
    and torch.equal(a.validation_targets, b.validation_targets)
    and all(torch.equal(a.initial_parameters[k], b.initial_parameters[k]) for k in a.initial_parameters)
    for a, b in zip(p1, p2)
)
p3 = eur.make_problems(3, 1000)
prefix = all(torch.equal(a.train_inputs, b.train_inputs) for a, b in zip(p1, p3))
print("     same seed, different ambient state -> identical problems: %s ; prefix property (3 vs 6 problems): %s" % (same, prefix))
# across processes
code = "import warnings; warnings.simplefilter('ignore'); import evolve_update_rules as e, torch; p=e.make_problems(4,1000); print(float(sum(q.train_inputs.double().sum()+q.validation_targets.double().sum() for q in p)), float(sum(v.double().sum() for q in p for v in q.initial_parameters.values())))"
outs = {subprocess.run([PY, "-c", code], capture_output=True, text=True).stdout.strip() for _ in range(3)}
print("     checksum over 3 fresh processes:", outs)

# overlap of meta-train and held-out seeds and the size distribution
for label, seed, count in (("meta-train seed 1000", 1000, 8), ("held-out seed 2000000", 2_000_000, 40)):
    probs = eur.make_problems(count, seed)
    n_tr = np.array([p.train_inputs.shape[0] for p in probs])
    n_va = np.array([p.validation_inputs.shape[0] for p in probs])
    d = np.array([p.train_inputs.shape[1] for p in probs])
    n_par = np.array([sum(v.numel() for v in p.initial_parameters.values()) for p in probs])
    print(
        "     %s: train n min/median/max %d/%d/%d ; valid n %d/%d/%d ; input dim %d..%d ; parameters %d..%d ; problems with more parameters than training points: %d of %d"
        % (label, n_tr.min(), np.median(n_tr), n_tr.max(), n_va.min(), np.median(n_va), n_va.max(), d.min(), d.max(), n_par.min(), n_par.max(), int((n_par > n_tr).sum()), count)
    )

# 7. evaluate_metrics return annotation / target shape
t0 = time.perf_counter()
model = __import__("models").ManyLossMinimaModel(t.train_data.num_input_features)
m = t.evaluate_metrics(model, t.train_data)
print("[7] evaluate_metrics returns", type(m).__name__, tuple(m.shape), "annotated Dict[str, float]")
