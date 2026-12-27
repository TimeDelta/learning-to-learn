"""Compact table over the saved family runs (v6_*.json)."""
import glob
import json
import os
import sys

V = "/tmp/claude-0/s/053510900313/scratchpad/audit/tasks_verify"
order = ["regression_fixed", "regression_stream", "teacher_student", "teacher_stream", "quadratic", "mixture", "mixture_stream"]
rank = lambda f: order.index(f) if f in order else len(order)  # noqa: E731
files = sorted(glob.glob(V + "/v6_*.json"), key=lambda p: (json.load(open(p))["args"]["tag"], rank(json.load(open(p))["family"]), p))
for path in files:
    d = json.load(open(path))
    tag = d["args"]["tag"] or "r1"
    n = len(d["rules"])
    s = d["spread"]
    a, v, l = s["training_area|final_validation"], s["final_validation|final_validation"], s["training_area|final_validation_long"]
    print("== %-17s [%s] meta %d held %d child %d | cpu %.3f s/rule | rules %d" % (d["family"], tag, d["args"]["meta_seed"], d["args"]["held_seed"], d["args"]["child_seed"], d["seconds_cpu"], n))
    print("   B area-tuned: sd %.3f (range %.3f) / problem %.3f / resid %.3f / sep %d ; capped %s floor %s | val-tuned: sd %.3f (range %.3f) / problem %.3f / resid %.3f / sep %d | @long: sd %.3f sep %d floor %s" % (a["rule_sd"], a["rule_range"], a["problem_sd"], a["residual_sd"], a["separated"], a["capped"], a["floor"], v["rule_sd"], v["rule_range"], v["problem_sd"], v["residual_sd"], v["separated"], l["rule_sd"], l["separated"], l["floor"]))
    print("   edge (area-tuned): %s | edge (val-tuned): %s | val@long/val@T geo %.3f rising>1%% %.2f | raw min30 %.2f min90 %.2f" % (d["edge_area"], d["edge_val"], d["overfit"]["geo"], d["overfit"]["rising"], d["raw"]["min30"], d["raw"]["min90"]))
    print("   C rho %.2f [top %.2f] (n %d)" % (d["C"]["all"], d["C"]["top"], d["C"]["n"]))
    for k in ("training_area", "final_validation", "validation_area", "best_validation"):
        x = d["D"][k]
        print("   D %-17s rho %.2f [top %.2f] same-objective %.2f split-half %.2f | pick %-22s rank %2d/%d (%.0f%%) regret %.3f" % (k, x["rho"], x["rho_top"], x["rho_same"], x["split"], x["pick"], x["rank"], n, 100.0 * x["rank"] / n, x["regret"]))
