"""Reviewer's own long SGD / Adam runs on the first 20 held-out problems of README run 0 (make_problems(20, 2000000)).
Own batched implementation (bmm over a learning-rate axis), checked against the repository's graph seeds below.
cwd=/home/user/learning-to-learn, PYTHONPATH=/home/user/learning-to-learn:<this directory>"""
import math
import sys
import time
import warnings

warnings.simplefilter("ignore")
import numpy as np
import torch

import evolve_update_rules as eur
import vlib
from update_rule_graph import UpdateRuleOptimizer, scale_learning_rate

torch.set_num_threads(1)
OUT = "/tmp/claude-0/s/053510900313/scratchpad/audit/tasks_verify/v3_curves.npz"
STEPS = 1000
N = 20
COARSE = np.array(eur.LEARNING_RATE_FACTORS)
SGD_LRS = np.unique(np.round(np.concatenate([0.1 * COARSE, 10.0 ** (np.arange(-14, 3) / 4.0)]), 12))  # 0.1*grid and 8... per decade
ADAM_LRS = np.unique(np.round(np.concatenate([0.001 * COARSE, 10.0 ** (np.arange(-20, -1) / 4.0)]), 12))
t0 = time.perf_counter()


def predict(params, x):
    w1, b1, w2, b2, w3, b3 = params
    h = torch.sin(torch.matmul(x.unsqueeze(0), w1.transpose(1, 2)) + b1.unsqueeze(1))
    h = torch.tanh(torch.bmm(h, w2.transpose(1, 2)) + b2.unsqueeze(1))
    return torch.bmm(h, w3.transpose(1, 2)) + b3.unsqueeze(1)


def per_rate_loss(params, x, y):
    return ((predict(params, x) - y.unsqueeze(0)) ** 2).mean(dim=(1, 2))


def long_run(problem, rule, rates, steps):
    """train[L, steps] (loss before each update), val[L, steps+1], dead[L] = first step index at which the repository
    loop would return (cap, cap) (steps+1 if never)."""
    L = len(rates)
    keys = ["fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias", "fc3.weight", "fc3.bias"]
    params = [problem.initial_parameters[k].unsqueeze(0).expand(L, *problem.initial_parameters[k].shape).clone() for k in keys]
    lr = torch.tensor(rates, dtype=torch.float32)
    first = [torch.zeros_like(p) for p in params]
    second = [torch.zeros_like(p) for p in params]
    train = np.full((L, steps), np.nan)
    val = np.full((L, steps + 1), np.nan)
    dead = np.full(L, steps + 1)
    alive = torch.ones(L, dtype=torch.bool)
    with torch.no_grad():
        val[:, 0] = per_rate_loss(params, problem.validation_inputs, problem.validation_targets).numpy()
    for step in range(steps):
        params = [p.detach().requires_grad_(True) for p in params]
        loss = per_rate_loss(params, problem.train_inputs, problem.train_targets)
        ok = torch.isfinite(loss.detach())
        died = alive & ~ok
        dead[died.numpy()] = step
        alive = alive & ok
        grads = torch.autograd.grad(loss[alive].sum(), params) if alive.any() else [torch.zeros_like(p) for p in params]
        with torch.no_grad():
            train[alive.numpy(), step] = loss.detach()[alive].numpy()
            new = []
            gradient_bad = torch.zeros(L, dtype=torch.bool)
            for g in grads:
                gradient_bad |= ~torch.isfinite(g.reshape(L, -1)).all(dim=1)
            for i, (p, g) in enumerate(zip(params, grads)):
                g = torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
                scale = lr.view((L,) + (1,) * (p.dim() - 1))
                if rule == "sgd":
                    update = -scale * g
                else:  # the repository's Adam graph: beta 0.9 / 0.999, epsilon 1e-8 added to the root of the corrected moment
                    first[i] = 0.9 * first[i] + (1.0 - 0.9) * g
                    second[i] = 0.999 * second[i] + (1.0 - 0.999) * g * g
                    c1 = 1.0 / (1.0 - math.exp((step + 1) * math.log(0.9)))
                    c2 = 1.0 / (1.0 - math.exp((step + 1) * math.log(0.999)))
                    update = -scale * (first[i] * c1) / (1e-8 + torch.sqrt(torch.abs(second[i] * c2)))
                new.append(p.detach() + update)
            bad = gradient_bad.clone()  # a non-finite gradient makes the repository's new parameters non-finite
            for p in new:
                bad |= ~torch.isfinite(p.reshape(L, -1)).all(dim=1)
            died = alive & bad
            dead[died.numpy()] = step
            alive = alive & ~bad
            keep = [alive.view((L,) + (1,) * (p.dim() - 1)) for p in new]
            params = [torch.where(k, p, torch.zeros_like(p)) for k, p in zip(keep, new)]
            v = per_rate_loss(params, problem.validation_inputs, problem.validation_targets)
            val[alive.numpy(), step + 1] = v[alive].numpy()
    return train, val, dead


problems = eur.make_problems(N, 2_000_000)
config = vlib.load_config()
seeds = vlib.build_seed_genomes(config.genome_config)

# ---- equivalence with the repository's loop and graph seeds, 30 steps ----
worst = {"sgd": 0.0, "adam": 0.0}
disagree = 0
checked = 0
for rule, default, rates in (("sgd", 0.1, [0.01, 0.03, 0.1, 0.3, 1.0]), ("adam", 0.001, [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1])):
    for pi in (0, 3, 7, 11, 19):
        tr, va, dead = long_run(problems[pi], rule, rates, 30)
        for li, rate in enumerate(rates):
            optimizer = UpdateRuleOptimizer(scale_learning_rate(seeds[rule], rate / default), config.genome_config)
            final_ref, area_ref = eur.run_rule_on_problem(optimizer, problems[pi], 30)
            mine_diverged = dead[li] < 30
            if mine_diverged:
                final_mine = area_mine = vlib.CAP
            else:
                final_mine = vlib.clog(va[li, 30], va[li, 0])
                area_mine = vlib.clog(float(np.mean(tr[li, :30])), tr[li, 0])
            checked += 1
            ref_capped = final_ref >= vlib.CAP and area_ref >= vlib.CAP
            if ref_capped != (final_mine >= vlib.CAP and area_mine >= vlib.CAP):
                disagree += 1
                print("   divergence status differs: %s problem %d lr %g: repository (%.3f, %.3f) mine (%.3f, %.3f)" % (rule, pi, rate, final_ref, area_ref, final_mine, area_mine))
            elif not ref_capped:
                worst[rule] = max(worst[rule], abs(final_ref - final_mine), abs(area_ref - area_mine))
print("[%5.1fs] equivalence over %d (rule, problem, lr) runs of 30 steps: largest |difference| of a log ratio: sgd %.2e adam %.2e ; divergence status differs in %d" % (time.perf_counter() - t0, checked, worst["sgd"], worst["adam"], disagree), flush=True)

store = {}
for rule, rates in (("sgd", SGD_LRS), ("adam", ADAM_LRS)):
    TR = np.zeros((N, len(rates), STEPS))
    VA = np.zeros((N, len(rates), STEPS + 1))
    DEAD = np.zeros((N, len(rates)), dtype=int)
    for i, p in enumerate(problems):
        TR[i], VA[i], DEAD[i] = long_run(p, rule, list(rates), STEPS)
    store[rule + "_train"], store[rule + "_val"], store[rule + "_dead"], store[rule + "_lrs"] = TR, VA, DEAD, rates
    print("[%5.1fs] %s: %d problems x %d learning rates x %d steps" % (time.perf_counter() - t0, rule, N, len(rates), STEPS), flush=True)
np.savez_compressed(OUT, **store)
print("saved", OUT)
