import json, glob, os
V = os.path.dirname(os.path.abspath(__file__))
print("definition as in the finding: normalised score (hi - v)/(hi - lo); spread = best minus second-worst")
for p in sorted(glob.glob(V + "/gen0/seed*.json")):
    d = json.load(open(p)); rows = d["rows"]
    out = []
    for metric in ("MSE", "Area Under Task Metrics", "Time Cost"):
        vals = [r["metrics"][metric] for r in rows]
        lo, hi = min(vals), max(vals)
        norms = sorted((hi - v) / (hi - lo) for v in vals)
        out.append("%s %.4f" % (metric.split()[0], norms[-1] - norms[1]))
    rn = next(r for r in rows if r["name"] == "rmsprop_norm")
    worst_time = max(rows, key=lambda r: r["metrics"]["Time Cost"])["name"]
    print("%-12s %s | rmsprop_norm: MSE %.2f front %d fitness %.3f (of %d fronts) | slowest genome: %s" % (
        os.path.basename(p)[:-5], "  ".join(out), rn["metrics"]["MSE"], rn["front"], rn["fitness"], len(d["fronts"]), worst_time))
