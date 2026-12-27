"""Tabulate generation-0 validation MSE of every seed across the main.py logs collected so far."""
import re
import sys

runs = {}
for path in sys.argv[1:]:
    text = open(path, errors="replace").read()
    block = text.split("Running generation 0", 1)[1].split("Calculating Pareto Fronts", 1)[0]
    rows = re.findall(
        r"Evaluating (\d+) \(computation_graphs/optimizers/(\w+)_backprop\.pt\)\n.*?Area Under Task Metrics: ([-0-9.e+naif]+) \| "
        r"Validation Metrics: \{MSE: ([-0-9.e+naif]+)\} \| Time Cost: ([0-9.e-]+)",
        block,
    )
    runs[path.split("/")[-2]] = {name: (float(auc), float(mse), float(t)) for _, name, auc, mse, t in rows}
names = sorted(next(iter(runs.values())))
print("%-18s" % "seed" + "".join("%22s" % r for r in runs))
for name in names:
    print("%-18s" % name + "".join("%14.4f (%5.3fs)" % (runs[r][name][1], runs[r][name][2]) if name in runs[r] else "%22s" % "-" for r in runs))
for r in runs:
    vals = sorted(v[1] for v in runs[r].values())
    print(r, "min MSE %.4f median %.4f max %.4f" % (vals[0], vals[len(vals) // 2], vals[-1]))
