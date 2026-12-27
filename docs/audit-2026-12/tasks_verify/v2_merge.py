"""Merge the per-problem lines of the two floor runs (problems 0-12 and 13-19) and summarise."""
import json
import re

import numpy as np

V = "/tmp/claude-0/s/053510900313/scratchpad/audit/tasks_verify"
pattern = re.compile(
    r"p\s*(\d+) lat\s+(\d+) obs\s+(\d+) ntr\s+(\d+) nva\s+(\d+) \| var\(y\) ([\d.]+) init ([\d.]+) meanpred ([\d.]+) \| IS val ([\d.]+) new ([\d.]+) \(ESS\s+(\d+), (\d+)k\) \| HGB val ([\d.]+) new ([\d.]+) \| KRR val ([\d.]+) new ([\d.]+)"
)
rows = {}
for name in ("v2_floor.out", "v2_floor_b.out"):
    for line in open(V + "/" + name):
        m = pattern.match(line)
        if m:
            g = m.groups()
            rows[int(g[0])] = dict(
                problem=int(g[0]), latent=int(g[1]), observed=int(g[2]), n_train=int(g[3]), n_val=int(g[4]), var_y=float(g[5]), init_val=float(g[6]),
                mean_predictor_val=float(g[7]), is_val=float(g[8]), is_new=float(g[9]), ess=float(g[10]), draws=int(g[11]) * 1000,
                hgb_val=float(g[12]), hgb_new=float(g[13]), krr_val=float(g[14]), krr_new=float(g[15]),
            )
rows = [rows[i] for i in sorted(rows)]
assert [r["problem"] for r in rows] == list(range(20)), [r["problem"] for r in rows]
json.dump(rows, open(V + "/v2_floors.json", "w"), indent=1)
N = len(rows)
A = lambda key: np.array([r[key] for r in rows])  # noqa: E731
geo = lambda v: float(np.exp(np.mean(np.log(v))))  # noqa: E731
init = A("init_val")
for label, floor in (
    ("min(IS, KRR)  [the auditor's definition]", np.minimum(A("is_val"), A("krr_val"))),
    ("min(IS, HGB, KRR)", np.minimum.reduce([A("is_val"), A("hgb_val"), A("krr_val")])),
    ("IS only", A("is_val")),
    ("KRR only", A("krr_val")),
    ("HGB only", A("hgb_val")),
    ("constant predictor (training mean)", A("mean_predictor_val")),
):
    ratio = floor / init
    print(
        "%-42s floor/initial: geometric mean %.3f median %.3f min %.3f max %.3f | above 0.8: %d, above 0.9: %d, above 0.95: %d of %d"
        % (label, geo(ratio), np.median(ratio), ratio.min(), ratio.max(), int((ratio > 0.8).sum()), int((ratio > 0.9).sum()), int((ratio > 0.95).sum()), N)
    )
ratio = np.minimum(A("is_val"), A("krr_val")) / init
lat = A("latent")
print("latent <= 3:", np.round(ratio[lat <= 3], 2).tolist(), "| latent >= 5:", np.round(ratio[lat >= 5], 2).tolist(), "| latent == 4:", np.round(ratio[lat == 4], 2).tolist())
print("latent >= 5: %d problems, of which %d have floor/initial >= 0.71" % (int((lat >= 5).sum()), int((ratio[lat >= 5] >= 0.705).sum())))
print("KRR below IS on %d of %d validation splits ; HGB lowest on %d ; IS effective sample size < 50: problems %s ; < 300: %s" % (int((A("krr_val") < A("is_val")).sum()), N, int(((A("hgb_val") < A("is_val")) & (A("hgb_val") < A("krr_val"))).sum()), [r["problem"] for r in rows if r["ess"] < 50], [r["problem"] for r in rows if r["ess"] < 300]))
# sampling noise of one validation split: the same predictor on the split against fresh samples from the same generator
for key in ("is", "hgb", "krr"):
    rel = np.abs(A(key + "_val") / A(key + "_new") - 1)
    print("%-3s |loss on the validation split / loss on fresh samples - 1|: median %.3f, mean %.3f, max %.3f" % (key, np.median(rel), rel.mean(), rel.max()))
best = np.where(A("is_val") <= A("krr_val"), A("is_val") / A("is_new"), A("krr_val") / A("krr_new"))
rel = np.abs(best - 1)
print("reference predictor (the lower of IS and KRR on the split): median %.3f, max %.3f ; as log units: median %.3f max %.3f" % (np.median(rel), rel.max(), np.median(np.abs(np.log(best))), np.abs(np.log(best)).max()))
print("n_val: min %d median %d max %d ; n_train: min %d median %d max %d" % (A("n_val").min(), np.median(A("n_val")), A("n_val").max(), A("n_train").min(), np.median(A("n_train")), A("n_train").max()))
print("noise variance (pi/10)^2 = %.4f ; var(y) mean %.3f ; floor on fresh samples (IS) / var(y): geometric mean %.3f" % ((np.pi / 10) ** 2, A("var_y").mean(), geo(A("is_new") / A("var_y"))))
print("initial loss / var(y) on fresh samples: geometric mean %.3f ; constant predictor / initial: geometric mean %.3f ; floor / constant predictor: geometric mean %.3f, median %.3f" % (geo(init / A("var_y")), geo(A("mean_predictor_val") / init), geo(np.minimum(A("is_val"), A("krr_val")) / A("mean_predictor_val")), np.median(np.minimum(A("is_val"), A("krr_val")) / A("mean_predictor_val"))))
