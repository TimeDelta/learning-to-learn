"""Min-max normalisation of MSE / AUC in the legacy composite score (population.py:3574-3593) for generation 0."""
import re
import sys

rows = []
for line in open(sys.argv[1]):
    m = re.search(r"Area Under Task Metrics: ([0-9.e+-]+) \| Validation Metrics: \{MSE: ([0-9.e+-]+)\} \| Time Cost: ([0-9.e+-]+)", line)
    if m:
        rows.append(tuple(float(x) for x in m.groups()))
    if "Calculating Pareto Fronts" in line:
        break
print("generation-0 genomes parsed:", len(rows))
for index, label in ((1, "validation MSE"), (0, "area under task metrics"), (2, "wall-clock time cost")):
    values = [r[index] for r in rows]
    lo, hi = min(values), max(values)
    norms = sorted((hi - v) / (hi - lo) for v in values)
    second_worst = sorted(values)[-2]
    print(f"{label:26s} min {lo:.4g}  second-largest {second_worst:.4g}  max {hi:.4g}  | normalised score: "
          f"worst {norms[0]:.4f}, next {norms[1]:.4f}, median {norms[len(norms)//2]:.4f}, best {norms[-1]:.4f}; "
          f"spread among all but the worst genome = {norms[-1] - norms[1]:.4f}")
