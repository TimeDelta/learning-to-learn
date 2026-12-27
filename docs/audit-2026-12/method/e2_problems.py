"""E2: are meta-training and held-out problems disjoint draws? Do per-run seeds overlap across runs?
Also: does make_problems restore the global RNG state, and what do the held-out task sizes look like?"""
import hashlib
import itertools
import random

from common import *


def digest(t):
    return hashlib.sha1(t.numpy().tobytes()).hexdigest()[:12]


def describe(problems):
    out = []
    for p in problems:
        out.append(
            dict(
                train=digest(p.train_inputs) + digest(p.train_targets),
                valid=digest(p.validation_inputs) + digest(p.validation_targets),
                init=hashlib.sha1(b"".join(v.numpy().tobytes() for v in p.initial_parameters.values())).hexdigest()[:12],
                n_train=p.train_inputs.shape[0],
                n_valid=p.validation_inputs.shape[0],
                d=p.train_inputs.shape[1],
                params=sum(v.numel() for v in p.initial_parameters.values()),
            )
        )
    return out


sets = {}
for run in (0, 1, 2):
    sets[("meta", run)] = eur.make_problems(8, random_seed=1000 + run)
    sets[("held", run)] = eur.make_problems(40, random_seed=2_000_000 + run)
desc = {k: describe(v) for k, v in sets.items()}

# 1. exact duplicates of data arrays or of initializations between any two problem sets
print("== exact-duplicate check (train data, validation data, initial parameters) ==")
for (ka, da), (kb, db) in itertools.combinations(desc.items(), 2):
    for field in ("train", "valid", "init"):
        common = {x[field] for x in da} & {x[field] for x in db}
        if common:
            print("DUPLICATE", ka, kb, field, len(common))
within = 0
for k, d in desc.items():
    for field in ("train", "valid", "init"):
        if len({x[field] for x in d}) != len(d):
            within += 1
            print("DUPLICATE within", k, field)
print("pairs of sets compared:", len(list(itertools.combinations(desc, 2))), "duplicates within sets:", within)

# 2. row-level overlap: any identical input row shared between a meta-training set and any held-out set?
print("== row-level overlap of training inputs between meta and held-out sets ==")
def rows(problems):
    s = set()
    for p in problems:
        for arr in (p.train_inputs, p.validation_inputs):
            for r in arr.numpy():
                s.add(r.tobytes())
    return s
row_sets = {k: rows(v) for k, v in sets.items()}
for ka, kb in itertools.combinations(row_sets, 2):
    inter = len(row_sets[ka] & row_sets[kb])
    if inter:
        print("ROW OVERLAP", ka, kb, inter)
print("row sets sizes:", {k: len(v) for k, v in row_sets.items()})

# 3. within one problem: do training and validation rows overlap (they are a split of one draw)?
ov = 0
for k, probs in sets.items():
    for p in probs:
        a = {r.tobytes() for r in p.train_inputs.numpy()}
        b = {r.tobytes() for r in p.validation_inputs.numpy()}
        ov += len(a & b)
print("train/validation row overlap within problems (total):", ov)

# 4. RNG state restoration and order independence
random.seed(5); np.random.seed(5); torch.manual_seed(5)
before = (random.random(), float(np.random.rand()), float(torch.rand(())))
random.seed(5); np.random.seed(5); torch.manual_seed(5)
eur.make_problems(3, random_seed=77)
after = (random.random(), float(np.random.rand()), float(torch.rand(())))
print("global RNG state restored by make_problems:", before == after)
a = describe(eur.make_problems(8, random_seed=1000))
print("make_problems is a pure function of (count, seed):", a == desc[("meta", 0)])
# prefix property: are the first 8 of a 40-draw the same as an 8-draw with the same seed?
b = describe(eur.make_problems(40, random_seed=1000))[:8]
print("first 8 of make_problems(40, s) equal make_problems(8, s):", a == b)

# 5. what the task distribution looks like (drives variance of the paired comparison)
for k in (("meta", 0), ("held", 0)):
    d = desc[k]
    print(k, "n_train min/median/max", min(x["n_train"] for x in d), sorted(x["n_train"] for x in d)[len(d) // 2],
          max(x["n_train"] for x in d), "| params/n_train median",
          round(float(np.median([x["params"] / x["n_train"] for x in d])), 2),
          "| share of problems with more parameters than training samples",
          round(float(np.mean([x["params"] > x["n_train"] for x in d])), 2))
# 6. same (true_dims, observed_dims) draw with nearby seeds? python's random with seeds s and s+1
for run in (0, 1, 2):
    print("run", run, "meta dims", [x["d"] for x in desc[("meta", run)]], "held dims (first 12)", [x["d"] for x in desc[("held", run)]][:12])
