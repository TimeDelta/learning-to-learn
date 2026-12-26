"""Three memorized seed rules at the script's default settings, plus cheap interventions (finding 4, 5, 6).

usage: v3_three.py <config> ...
"""
import sys

from vcommon import *  # noqa: F401,F403

THREE = ["sgd", "sign_sgd", "momentum"]
CONFIGS = {
    "base_long": dict(names=THREE, epochs=1000, checkpoints=(200, 500), cheap_every=5),
    "base200": dict(names=THREE, epochs=200, cheap_every=5),
    "kl0": dict(names=THREE, epochs=200, kl_weight=0.0),
    "latent64": dict(names=THREE, epochs=200, latent=64),
    "noprune": dict(names=THREE, epochs=200, min_active_dims=16),
    "recon10": dict(names=THREE, epochs=200, recon_scale=10.0),
    "one_default": dict(names=["sgd"], epochs=200, samples=20, cheap_every=5),
    "seed1": dict(names=THREE, epochs=200, seed=1),
}
for label in sys.argv[1:]:
    settings = dict(CONFIGS[label])
    settings.setdefault("samples", 10)
    result, model, _ = train_run("three_" + label, **settings)
    show(result)
    sys.stdout.flush()
