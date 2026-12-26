"""Problem statistics and disjointness of meta-training / held-out draws, runs 0-2 (no training)."""
import itertools

from vc import *

sets = {}
for run in (0, 1, 2):
    m, h = problems_like_main(run)
    sets[("meta", run)] = m
    sets[("held", run)] = h


def nparam(p):
    return sum(v.numel() for v in p.initial_parameters.values())


for key, probs in sets.items():
    ntr = np.array([p.train_inputs.shape[0] for p in probs])
    nva = np.array([p.validation_inputs.shape[0] for p in probs])
    npar = np.array([nparam(p) for p in probs])
    frac = ntr / (ntr + nva)
    print(key, "n_total min/max %d/%d" % ((ntr + nva).min(), (ntr + nva).max()), "train frac min/max %.3f/%.3f" % (frac.min(), frac.max()),
          "params min/max %d/%d" % (npar.min(), npar.max()), "| params>n_train: %d/%d (%.1f%%)" % ((npar > ntr).sum(), len(probs), 100 * (npar > ntr).mean()),
          "| median params/n_train %.2f" % np.median(npar / ntr), "| target var median %.3f" % np.median([float(p.train_targets.var()) for p in probs]))
# disjointness: compare raw bytes of every tensor, and row-level overlap of input rows
def fingerprint(p):
    return (p.train_inputs.numpy().tobytes(), p.train_targets.numpy().tobytes(), p.validation_inputs.numpy().tobytes(),
            b"".join(v.numpy().tobytes() for v in p.initial_parameters.values()))
fps = {k: [fingerprint(p) for p in v] for k, v in sets.items()}
dups = 0
for (ka, a), (kb, b) in itertools.combinations(fps.items(), 2):
    for field in range(4):
        common = {x[field] for x in a} & {x[field] for x in b}
        if common:
            dups += 1
            print("DUPLICATE tensors between", ka, kb, "field", field, len(common))
rowsets = {}
for k, probs in sets.items():
    s = set()
    for p in probs:
        for arr in (p.train_inputs.numpy(), p.validation_inputs.numpy()):
            # only rows with >= 2 features to avoid chance collisions being impossible to interpret; float32 rows as bytes
            for r in np.concatenate([arr, np.zeros((arr.shape[0], 0), dtype=arr.dtype)], axis=1):
                s.add((arr.shape[1], r.tobytes()))
    rowsets[k] = s
rowdups = 0
for ka, kb in itertools.combinations(rowsets, 2):
    inter = len(rowsets[ka] & rowsets[kb])
    if inter:
        rowdups += 1
        print("ROW OVERLAP", ka, kb, inter)
print("set pairs compared:", len(list(itertools.combinations(fps, 2))), "| tensor duplicates:", dups, "| row overlaps:", rowdups)
# first drawn values: do nearby seeds give correlated first draws?
for run in (0, 1, 2):
    print("run", run, "meta dims", [p.train_inputs.shape[1] for p in sets[("meta", run)]], "n", [p.train_inputs.shape[0] + p.validation_inputs.shape[0] for p in sets[("meta", run)]])
# label-noise variance
import math
print("noise variance (pi/10)^2 = %.4f" % ((math.pi / 10) ** 2))
