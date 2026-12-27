"""tasks-1 proposed change 4 ('not run' by the auditor): the ten seeds on the repaired generator.
Families added to the reviewer's prototype driver:
  regression_repaired1: latent_dim <= min(3, observed_dim), noise pi/50
  regression_repaired2: projections scaled by 1/sqrt(latent_dim), noise pi/50
Both keep the repository regime otherwise: a fixed training set (100..1000 samples times the clamped train ratio), full batch,
the [d, 20, 20, 1] sin/tanh network; validation on 1000 fresh samples (proposed change 2)."""
import math
import random
import sys

import numpy as np
import torch

import v6_families as fam
import vlib

SIGMA = math.pi / 50


def _draw(par, n, rng):
    z = rng.uniform(-np.pi / 2, np.pi / 2, size=(n, par["latent"]))
    x = np.sin(z @ par["p_in"]) + rng.normal(scale=SIGMA, size=(n, par["observed"]))
    y = np.tanh(z @ par["p_out"]) + rng.normal(scale=SIGMA, size=(n, 1))
    return x, y


def _repaired(variant):
    def build(count, seed, pool_steps, args):
        rng = np.random.default_rng(seed)
        gen = torch.Generator().manual_seed(seed + 17)
        out = []
        for _ in range(count):
            if variant == 1:
                observed = int(rng.integers(1, 11))
                latent = int(rng.integers(1, min(3, observed) + 1))
                scale = 1.0
            else:
                latent, observed = int(rng.integers(1, 11)), int(rng.integers(1, 11))
                scale = 1.0 / math.sqrt(latent)
            par = dict(latent=latent, observed=observed, p_in=rng.standard_normal((latent, observed)) * scale, p_out=rng.standard_normal((latent, 1)) * scale)
            total = int(rng.integers(100, 1001))
            ratio = max(0.5, min(float(rng.random()), 0.7))
            n_train = int(total * ratio)
            x, y = _draw(par, n_train, rng)
            xv, yv = _draw(par, fam.VAL_N, rng)
            sizes = [observed, 20, 20, 1]
            out.append(
                vlib.VProblem(
                    vlib.mlp_forward(sizes, [torch.sin, torch.tanh, None]),
                    vlib.mlp_init(sizes, gen),
                    torch.nn.functional.mse_loss,
                    fam.fixed(fam.t32(x), fam.t32(y)),
                    fam.t32(xv),
                    fam.t32(yv),
                    info=dict(latent=latent, d=observed, n_train=n_train),
                )
            )
        return out

    return build


fam.FAMILIES["regression_repaired1"] = _repaired(1)
fam.FAMILIES["regression_repaired2"] = _repaired(2)
if __name__ == "__main__":
    fam.main()
