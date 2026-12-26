"""From a main.py log: which generation-0 seeds (and which of the best ones) are still present in generation 1."""
import re
import sys

text = open(sys.argv[1], errors="replace").read()
gens = re.split(r"\*{6} Running generation (\d+) \*{6}", text)
blocks = {int(gens[i]): gens[i + 1] for i in range(1, len(gens) - 1, 2)}


def parse(block):
    names = {int(k): v for k, v in re.findall(r"Evaluating (\d+) \(([^)]*)\)", block)}
    section = block.split("Calculating Pareto Fronts", 1)[1] if "Calculating Pareto Fronts" in block else ""
    fitness = {int(k): float(v) for k, v in re.findall(r"population:\s+(\d+): ([-0-9.e]+)", section)}
    return names, fitness


n0, f0 = parse(blocks[0])
n1, f1 = parse(blocks[1])
short = lambda p: p.replace("computation_graphs/optimizers/", "").replace("_backprop.pt", "")
ranked = sorted(f0, key=f0.get, reverse=True)
top = max(f0.values())
front1 = [k for k in ranked if f0[k] > top - 1.0]
survivors = {k for k, p in n1.items() if p != "None"}
print("generation 0: %d seeds evaluated, %d in the first Pareto front" % (len(n0), len(front1)))
print("generation 1: %d genomes evaluated; %d are seeds, %d have no optimizer path (children)" % (
    len(n1), len(survivors), sum(1 for p in n1.values() if p == "None")))
print("first-front seeds of generation 0 and whether they are still in the population in generation 1:")
for k in front1:
    print("   key %2d %-18s fitness %.3f  %s" % (k, short(n0[k]), f0[k], "kept" if k in survivors else
          ("REPLACED by a child with the same key" if k in n1 or True else "")))
print("first-front seeds lost: %d of %d" % (sum(1 for k in front1 if k not in survivors), len(front1)))
child_f = {k: f1[k] for k in f1 if n1.get(k) == "None"}
top1 = max(f1.values())
print("generation 1: children (no path) with a Pareto fitness: %d; of them in the first front: %d; all share AUC/MSE: %s" % (
    len(child_f), sum(1 for v in child_f.values() if v > top1 - 1.0),
    len(set(re.findall(r"Evaluating \d+ \(None\)\n.*?Area Under Task Metrics: ([0-9.]+) \| Validation Metrics: \{MSE: ([0-9.]+)\}", blocks[1]))) ))
