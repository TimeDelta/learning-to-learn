"""Reviewer: set arithmetic on coverage data files. usage: cov_sets.py FILE.py name=data[,data] ..."""
import sys, coverage
REPO = "/home/user/learning-to-learn/"
path = REPO + sys.argv[1]
sets = {}
stmts = None
for spec in sys.argv[2:]:
    name, files = spec.split("=", 1)
    ex = set()
    for f in files.split(","):
        cov = coverage.Coverage(data_file=f); cov.load()
        _, s, _, missing, _ = cov.analysis2(path)
        stmts = set(s); ex |= stmts - set(missing)
    sets[name] = ex
n = len(stmts)
print("%s: %d statements" % (sys.argv[1], n))
for name, ex in sets.items():
    print("  %-10s executed %5d (%.1f%%)" % (name, len(ex), 100 * len(ex) / n))
names = list(sets)
union = set().union(*sets.values())
print("  union      executed %5d (%.1f%%); executed by none %d (%.1f%%)" % (len(union), 100 * len(union) / n, n - len(union), 100 * (n - len(union)) / n))
for i, a in enumerate(names):
    rest = set().union(*[sets[b] for b in names if b != a]) if len(names) > 1 else set()
    print("  only by %-10s %5d (%.1f%%)" % (a, len(sets[a] - rest), 100 * len(sets[a] - rest) / n))
if len(names) >= 2:
    a, b = names[0], names[1]
    print("  %s but not %s: %d (%.1f%%)" % (a, b, len(sets[a] - sets[b]), 100 * len(sets[a] - sets[b]) / n))
    print("  %s but not %s: %d (%.1f%%)" % (b, a, len(sets[b] - sets[a]), 100 * len(sets[b] - sets[a]) / n))
if len(names) >= 3:
    a, b, c = names[:3]
    print("  %s only beyond %s and %s: %d" % (c, a, b, len(sets[c] - sets[a] - sets[b])))
