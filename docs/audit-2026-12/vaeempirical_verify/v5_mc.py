"""Finding 5: is the probability that one sampled decode has the target node count and edge set really the product
of the per-decision probabilities computed from the latent alone (i.e. no dependence on sampled outcomes)?

Train the SGD seed alone (batch 1, lr 3e-3, KL 0) and, at several steps while the model is half trained, compare the
analytic product with the frequency over 300 sampled decodes of the same latent mean."""
import sys

from vcommon import *  # noqa: F401,F403

checkpoints = (105, 115, 125, 135, 145, 160, 180)
samples = int(sys.argv[1]) if len(sys.argv) > 1 else 300
result, model, _ = train_run("mc_sgd", ["sgd"], epochs=200, batch_size=1, kl_weight=0.0, learning_rate=3e-3,
                             min_active_dims=16, samples=samples, checkpoints=checkpoints)
rows = [(int(k), v["sgd"]) for k, v in result["checkpoints_per_graph"].items()] + [(200, result["per_graph"]["sgd"])]
print(f"sampled decodes per checkpoint: {samples}")
for step, entry in sorted(rows):
    p_count, p_exact = entry["p_count"], entry["p_count_and_edges"]
    sampled = entry["sampled"]
    types_right = entry["tf"]["type_right"] == entry["tf"]["nodes"]
    se = math.sqrt(max(p_exact * (1 - p_exact), 1e-12) / samples)
    se_count = math.sqrt(max(p_count * (1 - p_count), 1e-12) / samples)
    print(f"  step {step:3d}: types all right {types_right} | P(count right) analytic {p_count:.3f} vs sampled {sampled['node_count_right'] / samples:.3f} (binomial se {se_count:.3f})"
          f" | P(count and edges right) analytic {p_exact:.3f} vs sampled exact types+edges {sampled['exact'] / samples:.3f} (se {se:.3f}) | distinct outputs {entry['sampled_distinct']}"
          f" | greedy exact {entry['greedy']['exact_types_and_edges']} deterministic {entry['greedy_deterministic']}")
