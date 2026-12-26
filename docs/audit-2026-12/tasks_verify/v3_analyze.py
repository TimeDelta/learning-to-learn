"""Analysis of the reviewer's long SGD/Adam curves (v3_curves.npz) and floors (v2_floors.json or parsed v2_floor.out)."""
import json
import math
import os
import re

import numpy as np
from scipy.stats import wilcoxon

V = "/tmp/claude-0/s/053510900313/scratchpad/audit/tasks_verify"
CAP = math.log(1e3)
z = np.load(V + "/v3_curves.npz")
COARSE = np.array([0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0])
geo = lambda v: float(np.exp(np.mean(np.log(v))))  # noqa: E731


def load(rule):
    return z[rule + "_train"], z[rule + "_val"], z[rule + "_dead"], z[rule + "_lrs"]


def objective(TR, VA, DEAD, H, kind):
    if kind == "training_area":
        value = np.log(np.nanmean(TR[:, :, :H], axis=2) / TR[:, :, 0])
    elif kind == "final_validation":
        value = np.log(VA[:, :, H] / VA[:, :, 0])
    elif kind == "final_training":  # training loss after H updates (index H; for H = 1000 the last recorded one)
        value = np.log(TR[:, :, min(H, TR.shape[2] - 1)] / TR[:, :, 0])
    value = np.clip(value, -CAP, CAP)
    value[DEAD < H] = CAP  # the repository returns (cap, cap) for a run that diverges within the horizon
    value[np.isnan(value)] = CAP
    return value


def coarse_index(lrs, default):
    return [int(np.argmin(np.abs(lrs - default * f))) for f in COARSE]


floors = None
if os.path.exists(V + "/v2_floors.json"):
    floors = json.load(open(V + "/v2_floors.json"))
else:  # parse the per-problem lines of a run that was cut short
    floors = []
    for line in open(V + "/v2_floor.out"):
        m = re.match(r"p\s*(\d+) lat\s+(\d+) obs\s+(\d+) ntr\s+(\d+) nva\s+(\d+) \| var\(y\) ([\d.]+) init ([\d.]+) meanpred ([\d.]+) \| IS val ([\d.]+) new ([\d.]+) \(ESS\s+(\d+), (\d+)k\) \| HGB val ([\d.]+) new ([\d.]+) \| KRR val ([\d.]+) new ([\d.]+)", line)
        if m:
            g = m.groups()
            floors.append(dict(problem=int(g[0]), latent=int(g[1]), observed=int(g[2]), n_train=int(g[3]), n_val=int(g[4]), var_y=float(g[5]), init_val=float(g[6]), mean_predictor_val=float(g[7]), is_val=float(g[8]), is_new=float(g[9]), ess=float(g[10]), hgb_val=float(g[12]), hgb_new=float(g[13]), krr_val=float(g[14]), krr_new=float(g[15])))
nf = len(floors)
print("floors available for %d problems" % nf)
F = lambda key: np.array([r[key] for r in floors])  # noqa: E731

summary = {}
print("\n=== one learning rate for all 20 problems, repository grid (default lr x LEARNING_RATE_FACTORS) ===")
print("rule horizon tuned_by          lr      | geo-mean train_area final_train final_val | final_val/KRR  final_val/min(IS,KRR)  final_val/min(IS,HGB,KRR)  max over problems")
for rule, default in (("sgd", 0.1), ("adam", 0.001)):
    TR, VA, DEAD, lrs = load(rule)
    ci = coarse_index(lrs, default)
    for H in (30, 150, 1000):
        for kind in ("training_area", "final_validation"):
            table = objective(TR, VA, DEAD, H, kind)[:, ci]
            b = ci[int(np.argmin(table.mean(0)))]
            summary[(rule, H, kind)] = b
            area = objective(TR, VA, DEAD, H, "training_area")[:, b]
            ftrain = objective(TR, VA, DEAD, H, "final_training")[:, b]
            fval = objective(TR, VA, DEAD, H, "final_validation")[:, b]
            extra = ""
            if nf == VA.shape[0] and (DEAD[:, b] >= H).all():
                v = VA[:, b, H]
                f2 = np.minimum(F("is_val"), F("krr_val"))
                f3 = np.minimum.reduce([F("is_val"), F("hgb_val"), F("krr_val")])
                extra = "| %.3f  %.3f  %.3f  %.2f" % (geo(v / F("krr_val")), geo(v / f2), geo(v / f3), (v / f2).max())
            print("%-4s %5d %-17s %-8.4g | %.3f %.3f %.3f %s ; diverged problems %d" % (rule, H, kind, lrs[b], math.exp(area.mean()), math.exp(ftrain.mean()), math.exp(fval.mean()), extra, int((DEAD[:, b] < H).sum())))

print("\n=== paired Adam minus SGD, each at its own best grid learning rate for that horizon and criterion ===")
for H in (30, 150, 1000):
    for kind in ("final_validation", "training_area"):
        cols = {}
        for rule, default in (("sgd", 0.1), ("adam", 0.001)):
            TR, VA, DEAD, lrs = load(rule)
            cols[rule] = objective(TR, VA, DEAD, H, kind)[:, summary[(rule, H, kind)]]
        d = cols["adam"] - cols["sgd"]
        print("H=%4d %-16s SGD %.3f Adam %.3f | Adam - SGD %+.4f | SD of paired difference %.3f | Adam better on %d/20 | Wilcoxon p %.3g | SD between problems %.3f" % (H, kind, cols["sgd"].mean(), cols["adam"].mean(), d.mean(), d.std(ddof=1), int((d < 0).sum()), wilcoxon(cols["adam"], cols["sgd"]).pvalue, ((cols["sgd"] + cols["adam"]) / 2).std(ddof=1)))

print("\n=== when does validation stop improving, 1000-step runs ===")
for rule, default in (("sgd", 0.1), ("adam", 0.001)):
    TR, VA, DEAD, lrs = load(rule)
    for H, kind in ((30, "training_area"), (30, "final_validation"), (150, "final_validation"), (1000, "final_validation")):
        b = summary[(rule, H, kind)]
        v = VA[:, b, :]
        nan_rows = int(np.isnan(v).any(1).sum())
        v = np.where(np.isnan(v), np.inf, v)
        t_star = v.argmin(1)
        vmin = v.min(1)
        after = np.array([v[i, t_star[i] :].max() for i in range(len(v))])  # the highest value reached after the minimum
        print(
            "%-4s lr %-7.4g (tuned at %4d by %-16s): step of minimum median %.0f [q25 %.0f, q75 %.0f] ; min<=30: %.2f ; min<=150: %.2f | val(1000) > 1.01 min: %.2f ; > 1.05 min: %.2f ; max after min > 1.01 min: %.2f | val(1000) > val(0): %.2f | diverged rows %d"
            % (rule, lrs[b], H, kind, np.median(t_star), np.percentile(t_star, 25), np.percentile(t_star, 75), (t_star <= 30).mean(), (t_star <= 150).mean(), (v[:, -1] > 1.01 * vmin).mean(), (v[:, -1] > 1.05 * vmin).mean(), (after > 1.01 * vmin).mean(), (v[:, -1] > v[:, 0]).mean(), nan_rows)
        )

print("\n=== learning rate that minimises the mean final-validation log ratio, per horizon ===")
for rule, default in (("sgd", 0.1), ("adam", 0.001)):
    TR, VA, DEAD, lrs = load(rule)
    ci = coarse_index(lrs, default)
    fine = [i for i in range(len(lrs)) if abs(round(4 * math.log10(lrs[i])) - 4 * math.log10(lrs[i])) < 1e-6]
    for H in (30, 60, 100, 150, 300, 600, 1000):
        table = objective(TR, VA, DEAD, H, "final_validation")
        bc = ci[int(np.argmin(table[:, ci].mean(0)))]
        bf = fine[int(np.argmin(table[:, fine].mean(0)))]
        # how flat is the optimum: fine-grid learning rates within 0.005 log units of the best
        near = [lrs[i] for i in fine if table[:, i].mean() <= table[:, bf].mean() + 0.005]
        print("%-4s H=%4d repository grid: lr %-8.4g (lr x H = %-6.3g, ratio %.4f) | 4-per-decade grid: lr %-8.4g (lr x H = %-6.3g, ratio %.4f) ; within 0.005 of the best: lr %.4g .. %.4g" % (rule, H, lrs[bc], lrs[bc] * H, math.exp(table[:, bc].mean()), lrs[bf], lrs[bf] * H, math.exp(table[:, bf].mean()), min(near), max(near)))
    # log-log slope of the best fine learning rate against the horizon
    hs = np.array([30, 60, 100, 150, 300, 600, 1000])
    best_lr = []
    for H in hs:
        table = objective(TR, VA, DEAD, H, "final_validation")
        best_lr.append(lrs[fine[int(np.argmin(table[:, fine].mean(0)))]])
    slope = np.polyfit(np.log(hs), np.log(best_lr), 1)[0]
    print("%-4s log-log slope of the best learning rate against the horizon: %.2f (-1 would be lr proportional to 1/horizon)" % (rule, slope))

if nf == 20:
    init = F("init_val")
    print("\n=== headroom ===")
    for label, floor in (("min(IS,KRR)", np.minimum(F("is_val"), F("krr_val"))), ("min(IS,HGB,KRR)", np.minimum.reduce([F("is_val"), F("hgb_val"), F("krr_val")]))):
        TR, VA, DEAD, lrs = load("sgd")
        b = summary[("sgd", 30, "final_validation")]
        r = VA[:, b, 30] / floor
        print("%s: tuned SGD at 30 steps / floor: geometric mean %.3f, median %.3f, max %.3f ; problems above 1.2: %d ; above 1.5: %d" % (label, geo(r), np.median(r), r.max(), int((r > 1.2).sum()), int((r > 1.5).sum())))
    print("constant predictor (training mean) on the validation split / initial validation loss: geometric mean %.3f ; tuned SGD@30 / constant predictor: geometric mean %.3f" % (geo(F("mean_predictor_val") / init), geo(VA[:, b, 30] / F("mean_predictor_val"))))
    print("problems where the constant predictor is within 5%% of the floor min(IS,HGB,KRR): %d of 20" % int((F("mean_predictor_val") / np.minimum.reduce([F("is_val"), F("hgb_val"), F("krr_val")]) < 1.05).sum()))
