"""Verifier's own cross-problem batched scorer; equality with score_rule and speed. Also a within-problem flat variant,
a profile of one Adam call and a split of step time."""
import cProfile
import copy
import math
import pstats
import random as pyrandom
import sys
import time

from vc import *

what = sys.argv[1] if len(sys.argv) > 1 else "all"
seed_like_main(0)
config = new_config()
gc = config.genome_config
meta, held = problems_like_main(0)
seeds = urg.build_seed_genomes(gc)
CAP = eur.LOG_RATIO_CAP
IK, OK = urg.INPUT_KEY_BY_NAME, urg.OUTPUT_KEY_BY_NAME
NS = urg.STATE_SLOT_COUNT


def batched_score(genome, problems, steps, expand_scalars=True):
    try:
        opt = urg.UpdateRuleOptimizer(genome, gc)
    except ValueError:
        return eur.RuleScore(False, CAP, CAP, [], [])
    layouts = []  # per problem: list of (name, shape, start, stop)
    pieces, cursor = [], 0
    for p in problems:
        lay = []
        for name, value in p.initial_parameters.items():
            n = value.numel()
            lay.append((name, value.shape, cursor, cursor + n))
            pieces.append(value.reshape(-1))
            cursor += n
        layouts.append(lay)
    theta = torch.cat(pieces).clone()
    bounds = [(lay[0][2], lay[-1][3]) for lay in layouts]
    owner = torch.cat([torch.full((b - a,), i, dtype=torch.long) for i, (a, b) in enumerate(bounds)])
    state = [torch.zeros_like(theta) for _ in range(NS)]
    P = len(problems)
    dead = [False] * P
    curves = [[] for _ in range(P)]
    v0 = []
    with torch.no_grad():
        for p in problems:
            v0.append(float(eur._mean_squared_error(p, p.initial_parameters, p.validation_inputs, p.validation_targets)))
    prev = torch.zeros(P)
    for step in range(1, steps + 1):
        cur = torch.zeros(P)
        grad = torch.zeros_like(theta)
        for i, p in enumerate(problems):
            if dead[i]:
                continue
            params = {name: theta[a:b].reshape(shape).clone().requires_grad_(True) for name, shape, a, b in layouts[i]}
            loss = eur._mean_squared_error(p, params, p.train_inputs, p.train_targets)
            lv = float(loss.detach())
            if not math.isfinite(lv):
                dead[i] = True
                continue
            curves[i].append(lv)
            gs = torch.autograd.grad(loss, list(params.values()), allow_unused=True)
            for (name, shape, a, b), g in zip(layouts[i], gs):
                if g is not None:
                    grad[a:b] = g.reshape(-1)
            cur[i] = loss.detach()
        with torch.no_grad():
            inputs = {IK["gradient"]: grad, IK["parameter"]: theta, IK["loss"]: cur[owner], IK["previous_loss"]: prev[owner], IK["step"]: torch.tensor(float(step))}
            for k in range(NS):
                inputs[IK[f"state_{k}"]] = state[k]
            values = opt.evaluate_graph(inputs)
            upd = values.get(OK["parameter_update"])
            new_theta = theta + upd.expand_as(theta) if upd is not None else theta + torch.zeros_like(theta)
            for k in range(NS):
                sv = values.get(OK[f"next_state_{k}"])
                if sv is not None:
                    state[k] = sv.expand_as(theta).clone()
            fin = torch.isfinite(new_theta)
            for i, (a, b) in enumerate(bounds):
                if not dead[i] and not bool(fin[a:b].all()):
                    dead[i] = True
            theta = new_theta
            prev = cur
    finals, areas = [], []
    with torch.no_grad():
        for i, p in enumerate(problems):
            if dead[i]:
                finals.append(CAP); areas.append(CAP)
                continue
            params = {name: theta[a:b].reshape(shape) for name, shape, a, b in layouts[i]}
            fv = float(eur._mean_squared_error(p, params, p.validation_inputs, p.validation_targets))
            finals.append(eur._capped_log_ratio(fv, v0[i]))
            areas.append(eur._capped_log_ratio(float(np.mean(curves[i])), curves[i][0]))
    mf, ma = float(np.mean(finals)), float(np.mean(areas))
    return eur.RuleScore(mf < 0.0, mf, ma, finals, areas)


class WithinProblemFlat(urg.UpdateRuleOptimizer):
    @torch.no_grad()
    def step(self, loss, previous_loss, named_parameters, gradients):
        self.step_count += 1
        flat_p = torch.cat([p.reshape(-1) for _, p in named_parameters])
        flat_g = torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for (_, p), g in zip(named_parameters, gradients)])
        st = self.state_by_parameter_name.get("_flat") or [torch.zeros_like(flat_p) for _ in range(NS)]
        inputs = {IK["gradient"]: flat_g, IK["parameter"]: flat_p, IK["loss"]: loss, IK["previous_loss"]: previous_loss, IK["step"]: torch.tensor(float(self.step_count))}
        for k in range(NS):
            inputs[IK[f"state_{k}"]] = st[k]
        values = self.evaluate_graph(inputs)
        upd = values.get(OK["parameter_update"])
        new = flat_p + (upd.expand_as(flat_p) if upd is not None else torch.zeros_like(flat_p))
        nxt = []
        for k in range(NS):
            sv = values.get(OK[f"next_state_{k}"])
            nxt.append(st[k] if sv is None else sv.expand_as(flat_p).clone())
        self.state_by_parameter_name["_flat"] = nxt
        out, o = {}, 0
        for name, p in named_parameters:
            out[name] = new[o:o + p.numel()].reshape(p.shape); o += p.numel()
        return out


def flat_score(genome, problems, steps):
    opt = WithinProblemFlat(genome, gc)
    fr, ar = zip(*[eur.run_rule_on_problem(opt, p, steps) for p in problems])
    return eur.RuleScore(float(np.mean(fr)) < 0, float(np.mean(fr)), float(np.mean(ar)), list(fr), list(ar))


def maxdiff(a, b):
    x = a.per_problem_training_area_log_ratio + a.per_problem_final_validation_log_ratio
    y = b.per_problem_training_area_log_ratio + b.per_problem_final_validation_log_ratio
    if len(x) != len(y):
        return float("inf")
    return max((abs(u - v) for u, v in zip(x, y)), default=0.0)


if what in ("all", "equal"):
    print("== equality, all 10 seeds, 8 meta problems, 30 steps ==")
    for name, g in seeds.items():
        ref = eur.score_rule(g, gc, meta, 30)
        print("   %-9s batched max|diff| %.2e ; within-problem flat max|diff| %.2e" % (name, maxdiff(ref, batched_score(g, meta, 30)), maxdiff(ref, flat_score(g, meta, 30))))
    hot = urg.scale_learning_rate(seeds["momentum"], 30)
    ref = eur.score_rule(hot, gc, held, 30); new = batched_score(hot, held, 30)
    print("   momentum x30 on 40 held-out: capped ref %d batched %d max|diff| %.2e" % (
        sum(v >= CAP - 1e-9 for v in ref.per_problem_training_area_log_ratio), sum(v >= CAP - 1e-9 for v in new.per_problem_training_area_log_ratio), maxdiff(ref, new)))
    hot2 = urg.scale_learning_rate(seeds["sgd"], 10)
    ref = eur.score_rule(hot2, gc, meta, 30); new = batched_score(hot2, meta, 30)
    print("   sgd x10 on meta (all diverge): capped ref %d batched %d max|diff| %.2e" % (
        sum(v >= CAP - 1e-9 for v in ref.per_problem_training_area_log_ratio), sum(v >= CAP - 1e-9 for v in new.per_problem_training_area_log_ratio), maxdiff(ref, new)))
    # mutated genomes, including transcendental activations on tensors and on the scalar loss inputs
    pyrandom.seed(2024)
    tested = identical = 0
    worst = 0.0
    by_kind = {}
    pool = [urg.scale_learning_rate(seeds[n], f) for n, f in (("sgd", 3), ("nesterov", 10), ("rmsprop", 0.3), ("adam", 30), ("adabelief", 30), ("lion", 100), ("sign_sgd", 1), ("adagrad", 3))]
    for trial in range(48):
        g = copy.deepcopy(pool[trial % len(pool)])
        g.key = 9000 + trial
        for _ in range(1 + trial % 3):
            g.mutate(gc)
        kind = "mutate() only"
        if trial % 2 == 1:
            hidden = [k for k in urg.required_node_keys(g)]
            k = pyrandom.choice(hidden)
            g.nodes[k].activation = pyrandom.choice(["exp", "log", "tanh"])
            kind = "forced exp/log/tanh node"
        if trial % 6 == 5:
            # add the scalar loss as an input of a transcendental node
            tgt = pyrandom.choice([k for k in urg.required_node_keys(g)])
            try:
                g.add_connection(gc, IK["loss"], tgt, 0.37, True)
                g.nodes[tgt].activation = pyrandom.choice(["exp", "log", "tanh"])
                kind = "transcendental of scalar loss"
            except Exception:
                pass
        ref = eur.score_rule(g, gc, meta[:4], 30)
        new = batched_score(g, meta[:4], 30)
        d = maxdiff(ref, new)
        tested += 1
        identical += d == 0.0
        if math.isfinite(d):
            worst = max(worst, d)
        a, b = by_kind.get(kind, (0, 0))
        by_kind[kind] = (a + 1, b + (d == 0.0))
    print("   mutated genomes: %d tested, bit-identical %d, largest |diff| %.3e; (tested, identical) by kind: %s" % (tested, identical, worst, by_kind))

if what in ("all", "speed"):
    print("== speed (min of repeats, interleaved; machine is shared) ==")
    for label, problems, reps in (("8 meta", meta, 4), ("40 held-out", held, 2)):
        for name in ("sgd", "rmsprop", "adabelief"):
            tr = tb = tf = float("inf")
            for _ in range(reps):
                t = time.perf_counter(); eur.score_rule(seeds[name], gc, problems, 30); tr = min(tr, time.perf_counter() - t)
                t = time.perf_counter(); batched_score(seeds[name], problems, 30); tb = min(tb, time.perf_counter() - t)
                t = time.perf_counter(); flat_score(seeds[name], problems, 30); tf = min(tf, time.perf_counter() - t)
            print("   %-11s %-9s score_rule %6.0f ms | cross-problem batched %6.0f ms (%.2fx) | within-problem flat %6.0f ms (%.2fx)" % (label, name, tr * 1e3, tb * 1e3, tr / tb, tf * 1e3, tr / tf))

if what in ("all", "profile"):
    print("== cProfile of score_rule(adam seed, 8 problems, 30 steps) ==")
    eur.score_rule(seeds["adam"], gc, meta, 30)
    pr = cProfile.Profile(); pr.enable(); eur.score_rule(seeds["adam"], gc, meta, 30); pr.disable()
    st = pstats.Stats(pr)
    total = st.total_tt
    want = {"score_rule": 0, "run_rule_on_problem": 0, "step": 0, "evaluate_graph": 0, "_mean_squared_error": 0, "grad": 0}
    for (fname, line, func), (cc, nc, tt, ct, callers) in st.stats.items():
        if func in ("score_rule", "run_rule_on_problem", "_mean_squared_error") and fname.endswith("evolve_update_rules.py"):
            want[func] = (nc, ct)
        if func in ("step", "evaluate_graph") and fname.endswith("update_rule_graph.py"):
            want[func] = (nc, ct)
        if func == "grad" and fname.endswith("autograd/__init__.py"):
            want[func] = (nc, ct)
    print("   total %.3fs" % total)
    for k, v in want.items():
        if v:
            print("   %-22s calls %5d cumulative %.3fs (%.0f%% of total)" % (k, v[0], v[1], 100 * v[1] / total))
    print("== split of a step (no profiler) ==")
    for name in ("sgd", "rmsprop", "adabelief"):
        best = None
        for _ in range(3):
            opt = urg.UpdateRuleOptimizer(seeds[name], gc)
            tg = trl = 0.0
            t_all = time.perf_counter()
            for p in meta:
                opt.reset()
                params = {n: v.clone().requires_grad_(True) for n, v in p.initial_parameters.items()}
                prev = torch.zeros(())
                for _ in range(30):
                    t = time.perf_counter()
                    loss = eur._mean_squared_error(p, params, p.train_inputs, p.train_targets)
                    names = list(params)
                    gs = torch.autograd.grad(loss, [params[n] for n in names], allow_unused=True)
                    tg += time.perf_counter() - t
                    t = time.perf_counter()
                    new = opt.step(loss.detach(), prev, [(n, params[n].detach()) for n in names], gs)
                    trl += time.perf_counter() - t
                    params = {n: new[n].detach().requires_grad_(True) for n in names}
                    prev = loss.detach()
            tot = time.perf_counter() - t_all
            if best is None or tot < best[0]:
                best = (tot, tg, trl)
        print("   %-9s total %5.0f ms: loss+gradient %.0f%%, rule interpretation (optimizer.step) %.0f%%" % (name, best[0] * 1e3, 100 * best[1] / best[0], 100 * best[2] / best[0]))
