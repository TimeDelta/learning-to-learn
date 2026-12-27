"""Reviewer's experiment for legacy-4 (nothing in the repository is modified).

usage: python latent_exp_main.py SEED FAST NCALLS [main.py arguments...]

Runs the repository's main.py with seeded RNGs. At each of the first NCALLS calls of
GuidedPopulation.generate_guided_offspring it executes two variants of that method's own latent loop on the
same inputs and RNG state, built by transforming the method's source at run time:
  as_written : the loop exactly as in population.py (step after the loop), plus one extra evaluation pass
  inside     : the three lines opt.zero_grad(); loss.backward(); opt.step() moved into the loop
Both variants stop right after the loop (no decoding). Then the unmodified method runs so main.py continues.
"""
import inspect
import os
import random
import runpy
import sys
import textwrap

import numpy as np
import torch

REPO = "/home/user/learning-to-learn"
sys.path.insert(0, REPO)
seed = int(sys.argv[1])
fast = int(sys.argv[2])
ncalls = int(sys.argv[3])
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.set_num_threads(1)

import population  # noqa: E402

GP = population.GuidedPopulation

if fast:
    _orig_reduce = GP._apply_test_epoch_reduction
    _orig_tf = GP._teacher_force_schedule

    def _one_epoch(self, schedule):
        scaled = dict(_orig_reduce(self, schedule))
        scaled.update(epochs=1, warmup_epochs=1, baseline_window=1)
        return scaled

    def _one_tf(self, *a, **k):
        epochs, weight = _orig_tf(self, *a, **k)
        return (min(1, epochs), weight)

    GP._apply_test_epoch_reduction = _one_epoch
    GP._teacher_force_schedule = _one_tf


class _Stop(Exception):
    pass


def _build_variants():
    src = textwrap.dedent(inspect.getsource(GP.generate_guided_offspring))
    lines = src.split("\n")
    i_for = lines.index("    for _ in range(latent_steps):")
    i_zero = lines.index("    opt.zero_grad()", i_for)
    assert lines[i_zero + 1] == "    loss.backward()" and lines[i_zero + 2] == "    opt.step()", lines[i_zero : i_zero + 3]
    body = lines[i_for + 1 : i_zero]
    assert all((not ln.strip()) or ln.startswith("        ") for ln in body), "loop body indentation changed"
    marker = "        structure_penalty = self._latent_structure_penalty(z_g)"
    j = body.index(marker)
    body = body[:j] + ["        _rv_base.append(float(loss.detach()))"] + body[j:]
    body = body + ["        _rv_total.append(float(loss.detach()))"]
    head = lines[:i_for] + ["    _rv_base = []", "    _rv_total = []"]
    tail = [
        "    raise _RvStop(z_g.detach().clone(), z_g_initial.detach().clone(), _rv_base, _rv_total, latent_steps, latent_lr,"
        " best_tensor.detach().clone(), weight_tensor.detach().clone())"
    ]
    step = ["opt.zero_grad()", "loss.backward()", "opt.step()"]
    as_written = (
        head
        + ["    for _rv_it in range(latent_steps):"]
        + body
        + ["    " + s for s in step]
        + ["    for _rv_it in range(1):"]
        + body
        + tail
    )
    inside = (
        head
        + ["    for _rv_it in range(latent_steps + 1):"]
        + body
        + ["        if _rv_it == latent_steps:", "            break"]
        + ["        " + s for s in step]
        + tail
    )
    out = {}
    for name, new_lines in (("as_written", as_written), ("inside", inside)):
        namespace = dict(population.__dict__)
        namespace["_RvStop"] = _Stop
        code = "\n".join(new_lines).replace("def generate_guided_offspring(", "def _rv_fn(", 1)
        exec(compile(code, "<legacy4-%s>" % name, "exec"), namespace)
        out[name] = namespace["_rv_fn"]
    return out, len(body) - 2


VARIANTS, BODY_LINES = _build_variants()
print("[latent-exp] built variants from population.py source; loop body has %d lines" % BODY_LINES, flush=True)
_orig = GP.generate_guided_offspring
_state = {"calls": 0}


def _rng_get():
    return random.getstate(), np.random.get_state(), torch.get_rng_state()


def _rng_set(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])


def _wrapped(self, *args, **kwargs):
    _state["calls"] += 1
    call = _state["calls"]
    rng = _rng_get()
    results = {}
    for name, fn in VARIANTS.items():
        _rng_set(rng)
        try:
            fn(self, *args, **kwargs)
            results[name] = None
        except _Stop as stop:
            results[name] = stop.args
    for name, res in results.items():
        if res is None:
            print("[latent-exp] call %d %s: returned before the loop (no latents)" % (call, name), flush=True)
            continue
        z, z0, base, total, steps, lr, best_t, weight_t = res

        def deterministic(zz):
            """Noise-free versions of the loop's objective, evaluated without gradient."""
            with torch.no_grad():
                pred, _unused = self.guide.fitness_predictor(zz)
                canonical = population.canonical_log_distance(pred, best_t)
                canon_sq = canonical.pow(2) * weight_t
                all_metrics = float(canon_sq.sum(dim=1).mean())          # non-Pareto form of the loss
                eps = self.guided_pareto_epsilon
                delta = torch.clamp(canonical.abs() - eps, min=0.0) if eps > 0 else canonical.abs()
                cons = delta.pow(2) * weight_t
                m = canonical.size(1)
                # exact expectation over the uniformly random primary metric used by _pareto_latent_loss
                expected = float((canon_sq.sum(dim=1) / m + self.guided_pareto_constraint_weight * cons.sum(dim=1) * (m - 1) / m).mean())
                pen = float(self._latent_structure_penalty(zz)) + float(self._latent_decoder_relax_penalty(zz))
            return all_metrics, expected, pen

        a0, e0, p0 = deterministic(z0)
        a1, e1, p1 = deterministic(z)
        move = (z - z0).norm(dim=1)
        norm0 = z0.norm(dim=1)
        rel = move / norm0.clamp_min(1e-12)
        noise = torch.tensor(base[:steps]) if name == "as_written" else None
        print(
            "[latent-exp] call %d %-10s latents=%d dim=%d steps=%d lr=%.4f | mean||z0||=%.3f | mean||z-z0||=%.4f max|dz|=%.4f "
            "relative move=%.2f%% | all-metric distance %.4f -> %.4f (%+.3f%%) | expected Pareto loss %.4f -> %.4f (%+.3f%%) | "
            "expected loss + penalties %.4f -> %.4f (%+.3f%%)%s"
            % (
                call, name, z.size(0), z.size(1), steps, lr, float(norm0.mean()), float(move.mean()),
                float((z - z0).abs().max()), 100 * float(rel.mean()),
                a0, a1, 100 * (a1 - a0) / a0, e0, e1, 100 * (e1 - e0) / e0,
                e0 + p0, e1 + p1, 100 * (e1 + p1 - e0 - p0) / (e0 + p0),
                "" if noise is None else " | loop's own loss at fixed z over %d evaluations: min %.3f max %.3f (distinct values %d)" % (
                    steps, float(noise.min()), float(noise.max()), len(set(base[:steps]))),
            ),
            flush=True,
        )
    if call >= ncalls:
        print("[latent-exp] done after %d calls" % call, flush=True)
        sys.stdout.flush()
        os._exit(0)
    _rng_set(rng)
    if os.environ.get('LATENT_EXP_SKIP_REAL') == '1':
        return []  # skip decoding; the species gets NEAT children instead
    return _orig(self, *args, **kwargs)


GP.generate_guided_offspring = _wrapped
sys.argv = [REPO + "/main.py"] + sys.argv[4:]
runpy.run_path(REPO + "/main.py", run_name="__main__")
