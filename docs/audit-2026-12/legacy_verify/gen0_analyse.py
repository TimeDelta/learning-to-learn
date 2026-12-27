import json, sys, glob, os
V = os.path.dirname(os.path.abspath(__file__))
def load(p): return json.load(open(p))
def span(rows, metric, exclude="rmsprop_norm"):
    allv = [r["metrics"][metric] for r in rows]
    oth = [r["metrics"][metric] for r in rows if r["name"] != exclude]
    lo, hi = min(allv), max(allv)
    return (max(oth) - min(oth)) / (hi - lo) if hi > lo else float("nan")
print("== normalised-score span among the 25 seeds other than rmsprop_norm (1.0 = full scale)")
for p in sorted(glob.glob(V + "/gen0/seed*_a.json")):
    d = load(p); rows = d["rows"]
    rn = next(r for r in rows if r["name"] == "rmsprop_norm")
    oth = [r for r in rows if r["name"] != "rmsprop_norm"]
    print("seed %d fronts=%s | rmsprop_norm MSE=%.3f AUC=%.1f | others MSE %.3f..%.3f | span MSE=%.4f AUC=%.4f Time=%.2f Novelty=%.2f | Memory values=%s" % (
        d["seed"], d["fronts"], rn["metrics"]["MSE"], rn["metrics"]["Area Under Task Metrics"],
        min(r["metrics"]["MSE"] for r in oth), max(r["metrics"]["MSE"] for r in oth),
        span(rows, "MSE"), span(rows, "Area Under Task Metrics"), span(rows, "Time Cost"), span(rows, "Novelty Score"),
        sorted(set(r["metrics"]["Memory Cost"] for r in rows))))
print("\n== same RNG seed, two processes")
for s in (0, 1):
    a, b = load(V + "/gen0/seed%d_a.json" % s), load(V + "/gen0/seed%d_b.json" % s)
    ra = {r["name"]: r for r in a["rows"]}; rb = {r["name"]: r for r in b["rows"]}
    same_mse = all(ra[n]["metrics"]["MSE"] == rb[n]["metrics"]["MSE"] for n in ra)
    same_auc = all(ra[n]["metrics"]["Area Under Task Metrics"] == rb[n]["metrics"]["Area Under Task Metrics"] for n in ra)
    same_nov = all(ra[n]["metrics"]["Novelty Score"] == rb[n]["metrics"]["Novelty Score"] for n in ra)
    ratios = sorted(max(ra[n]["metrics"]["Time Cost"], rb[n]["metrics"]["Time Cost"]) / min(ra[n]["metrics"]["Time Cost"], rb[n]["metrics"]["Time Cost"]) for n in ra)
    moved = [(n, ra[n]["front"], rb[n]["front"], round(ra[n]["fitness"], 3), round(rb[n]["fitness"], 3)) for n in ra if ra[n]["front"] != rb[n]["front"]]
    order_a = [r["name"] for r in sorted(a["rows"], key=lambda r: -r["fitness"])]
    order_b = [r["name"] for r in sorted(b["rows"], key=lambda r: -r["fitness"])]
    print("seed %d: MSE identical=%s AUC identical=%s Novelty identical=%s | front sizes %s vs %s | Time Cost ratio between runs: median %.2f max %.2f" % (
        s, same_mse, same_auc, same_nov, a["fronts"], b["fronts"], ratios[len(ratios)//2], ratios[-1]))
    print("   genomes whose front changed (name, front run a, front run b, fitness a, fitness b): %d" % len(moved))
    for m in moved: print("     ", m)
    print("   best genome run a: %s (%.3f); run b: %s (%.3f); top-5 a=%s b=%s" % (order_a[0], ra[order_a[0]]["fitness"], order_b[0], rb[order_b[0]]["fitness"], order_a[:5], order_b[:5]))
    gd = "gradient_descent"
    print("   %s Time Cost a=%.4f b=%.4f" % (gd, ra[gd]["metrics"]["Time Cost"], rb[gd]["metrics"]["Time Cost"]))
