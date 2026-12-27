"""Seeded, instrumented main.py run for coverage and for counting latent-optimisation steps.

usage: python fast_main.py SEED [main.py arguments...]

Differences from a plain `main.py --test` run (none of them change which code paths exist):
  * RNGs are seeded (main.py has no --seed option);
  * the surrogate trainer runs 1 epoch per generation and teacher forcing 1 epoch, so that two
    generations fit into the 5 minute cap on a shared machine;
  * torch.optim.Adam.step and GuidedPopulation._latent_decoder_relax_penalty are counted while
    GuidedPopulation.generate_guided_offspring is running.
"""
import random
import runpy
import sys

import numpy as np
import torch

REPO = "/home/user/learning-to-learn"
sys.path.insert(0, REPO)
seed = int(sys.argv[1])
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.set_num_threads(1)

import population  # noqa: E402

GP = population.GuidedPopulation
_orig_reduce = GP._apply_test_epoch_reduction
_orig_tf = GP._teacher_force_schedule
_orig_generate = GP.generate_guided_offspring
_orig_relax = GP._latent_decoder_relax_penalty
_orig_adam_step = torch.optim.Adam.step

STATE = {"active": False, "iterations": 0, "steps": 0, "max_dz": [], "calls": []}


def _one_epoch(self, schedule):
    scaled = dict(_orig_reduce(self, schedule))
    scaled["epochs"] = 1
    scaled["warmup_epochs"] = 1
    scaled["baseline_window"] = 1
    return scaled


def _tf_one(self):
    epochs, weight = _orig_tf(self)
    return min(1, epochs), weight


def _relax(self, latents):
    if STATE["active"]:
        STATE["iterations"] += 1
    return _orig_relax(self, latents)


def _adam_step(self, closure=None):
    if not STATE["active"]:
        return _orig_adam_step(self, closure)
    first = self.param_groups[0]["params"][0]
    before = first.detach().clone()
    out = _orig_adam_step(self, closure)
    STATE["steps"] += 1
    STATE["max_dz"].append(float((first.detach() - before).abs().max()))
    return out


def _generate(self, *args, **kwargs):
    STATE.update(active=True, iterations=0, steps=0, max_dz=[])
    try:
        return _orig_generate(self, *args, **kwargs)
    finally:
        STATE["active"] = False
        STATE["calls"].append((STATE["iterations"], STATE["steps"], list(STATE["max_dz"])))
        print(
            f"[audit] generate_guided_offspring call {len(STATE['calls'])}: "
            f"loss evaluations in latent loop={STATE['iterations']} Adam.step calls={STATE['steps']} "
            f"max|dz| per step={['%.5f' % v for v in STATE['max_dz']]}",
            flush=True,
        )


GP._apply_test_epoch_reduction = _one_epoch
GP._teacher_force_schedule = _tf_one
GP._latent_decoder_relax_penalty = _relax
GP.generate_guided_offspring = _generate
torch.optim.Adam.step = _adam_step

sys.argv = [REPO + "/main.py"] + sys.argv[2:]
runpy.run_path(REPO + "/main.py", run_name="__main__")
