"""Task 4: cheap interventions on three memorized seed rules (sgd, sign_sgd, momentum)."""
import sys
from harness import *  # noqa: F401,F403
from harness import run, print_result

GRAPHS3 = ["sgd", "sign_sgd", "momentum"]
CONFIGS = {
    # default settings of scripts/evaluate_latent_guidance.py; checkpoints give the 200-epoch baseline and "more epochs"
    "base_long": dict(graph_names=GRAPHS3, epochs=1000, checkpoints=(200, 500)),
    "kl0": dict(graph_names=GRAPHS3, epochs=200, kl_weight=0.0),
    "latent64": dict(graph_names=GRAPHS3, epochs=200, latent=64),
    "noprune": dict(graph_names=GRAPHS3, epochs=200, min_active_dims=16),
    "recon10": dict(graph_names=GRAPHS3, epochs=200, recon_scale=10.0),
    "fit0": dict(graph_names=GRAPHS3, epochs=200, fitness_weight=0.0),
    "bs1": dict(graph_names=GRAPHS3, epochs=200, batch_size=1),
    "two": dict(graph_names=["sgd", "sign_sgd"], epochs=200),
    "base200_seed1": dict(graph_names=GRAPHS3, epochs=200, seed=1),
    # one memorized graph, decoder patched in-process: attribute value conditioned on the attribute name, no GDN refinement
    "momentum1_valuefix_nogdn": dict(graph_names=["momentum"], epochs=300, batch_size=1, kl_weight=0.0, min_active_dims=16, learning_rate=3e-3, patches=("name_conditioned_values", "no_gdn")),
    "sgd1_valuefix_nogdn_600": dict(graph_names=["sgd"], epochs=600, batch_size=1, kl_weight=0.0, min_active_dims=16, learning_rate=3e-3, patches=("name_conditioned_values", "no_gdn")),
    "sgd1_nopatch_600": dict(graph_names=["sgd"], epochs=600, batch_size=1, kl_weight=0.0, min_active_dims=16, learning_rate=3e-3),
    "momentum1_nopatch": dict(graph_names=["momentum"], epochs=300, batch_size=1, kl_weight=0.0, min_active_dims=16, learning_rate=3e-3),
    # sufficiency test: every graph supervised each step (batch 1), no KL noise, 3x learning rate
    "combo_nopatch": dict(graph_names=GRAPHS3, epochs=300, batch_size=1, kl_weight=0.0, min_active_dims=16, learning_rate=3e-3, checkpoints=(150,)),
    "combo_valuefix": dict(graph_names=GRAPHS3, epochs=300, batch_size=1, kl_weight=0.0, min_active_dims=16, learning_rate=3e-3, checkpoints=(150,), patches=("name_conditioned_values",)),
    "combo_valuefix_nogdn": dict(graph_names=GRAPHS3, epochs=300, batch_size=1, kl_weight=0.0, min_active_dims=16, learning_rate=3e-3, checkpoints=(150,), patches=("name_conditioned_values", "no_gdn")),
}
for label in sys.argv[1:]:
    result, _ = run(label, samples=(5 if label.startswith("momentum1") else 10), verbose=False, **CONFIGS[label])
    print_result(result, per_graph=(label in ("base_long",) or label.startswith("combo") or label.startswith("momentum1") or label.startswith("sgd1")))
