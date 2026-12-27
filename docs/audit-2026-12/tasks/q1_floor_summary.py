"""Re-summarize the Q1 floors with floor = min(importance-sampling Bayes estimate, tuned kernel ridge) per problem
(both are valid predictors, so both are upper bounds on the Bayes risk). Pure analysis of saved files."""
import json, math
import numpy as np
S = "/tmp/claude-0/s/053510900313/scratchpad/audit/tasks"
rows = json.load(open(S + "/q1_floors.json")); z = np.load(S + "/q1_curves.npz")
A = lambda k: np.array([r[k] for r in rows])
geo = lambda v: float(np.exp(np.mean(np.log(v))))
init = A("initial_val"); floor = np.minimum(A("bayes_val_split"), A("krr_val_split"))
ratio = floor / init
print("reference floor = min(Bayes estimate, tuned KRR) on each validation split, relative to the initial validation loss:")
print("  geometric mean %.3f, median %.3f, min %.3f, max %.3f ; problems where the floor is above 0.8 of the initial loss: %d of 20 ; above 0.9: %d ; above 0.95: %d"
      % (geo(ratio), np.median(ratio), ratio.min(), ratio.max(), (ratio > 0.8).sum(), (ratio > 0.9).sum(), (ratio > 0.95).sum()))
print("  KRR beats the importance-sampling estimate on %d of 20 validation splits (low effective sample size: problems %s)"
      % ((A("krr_val_split") < A("bayes_val_split")).sum(), [r["problem"] for r in rows if r["median_ess"] < 50]))
lat, obs = A("latent"), A("observed")
print("  by generator draw: latent <= 3: floor/initial = %s ; latent >= 5: %s" % (np.round(ratio[lat <= 3], 2).tolist(), np.round(ratio[lat >= 5], 2).tolist()))
print("  n_val: min %d median %d ; n_train: min %d median %d ; parameters > training points on %d of 20" % (A("n_val").min(), np.median(A("n_val")), A("n_train").min(), np.median(A("n_train")), (A("n_param") > A("n_train")).sum()))
CAP = math.log(1e3)
for name, lr0 in (("sgd", 0.1), ("adam", 0.001)):
    TR, VA, DEAD = z[name + "_train"], z[name + "_val"], z[name + "_dead"]
    for H in (30, 150, 1000):
        v = np.clip(np.log(VA[:, :, H] / VA[:, :, 0]), -CAP, CAP); v[DEAD < H] = CAP; v[np.isnan(v)] = CAP
        b = v.mean(0).argmin()
        print("  %-4s H=%4d lr tuned for final validation: geometric mean final validation / reference floor = %.3f ; per-problem max %.3f ; lr x H = %.3g"
              % (name, H, geo(VA[:, b, H] / floor), (VA[:, b, H] / floor).max(), lr0 * [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0][b] * H))
