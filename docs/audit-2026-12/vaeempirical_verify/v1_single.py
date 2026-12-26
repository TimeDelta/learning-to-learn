"""Memorize ONE seed rule (batch 1, lr 3e-3, KL 0, no pruning) with the repo decoder or an in-memory variant,
then decode it greedily and score the decoded rule.

usage: v1_single.py <seed name> <variant> [epochs] [random seed]
variants: repo | p1 | p2 | p1p2 | gdn0 | p1gdn0
"""
import sys

from vcommon import *  # noqa: F401,F403
from vcommon import bridge, elg

VARIANTS = {
    "repo": ((), None),
    "p1": (("p1",), None),
    "p2": (("p2",), None),
    "p1p2": (("p1", "p2"), None),
    "gdn0": ((), 0),
    "p1gdn0": (("p1",), 0),
    "p1p2p4": (("p1", "p2", "p4"), None),
    "p1p4": (("p1", "p4"), None),
}
seed_name, variant = sys.argv[1], sys.argv[2]
epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 300
random_seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
patches, gdn_layers = VARIANTS[variant]
checkpoints = tuple(e for e in (50, 100, 200, 300, 400) if e < epochs)
result, model, (module, cfg, seeds, names, genomes, graphs) = train_run(
    f"{seed_name}1_{variant}_{epochs}_s{random_seed}", [seed_name], epochs=epochs, batch_size=1, kl_weight=0.0, min_active_dims=16,
    learning_rate=3e-3, patches=patches, gdn_layers=gdn_layers, samples=10, checkpoints=checkpoints, cheap_every=10, seed=random_seed,
)
show(result)
print("  value MSE (teacher-forced, from the decoder's own aux) at checkpoints:",
      {epoch: round(per_graph[seed_name]["tf_attr"]["aux_value_mse"], 5) for epoch, per_graph in result["checkpoints_per_graph"].items()},
      "final:", round(result["per_graph"][seed_name]["tf_attr"]["aux_value_mse"], 5))
first_perfect = next((e for e in sorted(h["epoch"] for h in result["full_history"] if "cheap" in h)
                      if all(c["type_acc"] == 1.0 and c["edge_acc"] == 1.0 and c["stops_found"] == 1
                             for c in [next(h["cheap"] for h in result["full_history"] if h["epoch"] == e)])), None)
print("  first evaluated epoch with type acc 1.0, edge acc 1.0 and the true stop found:", first_perfect)

graph, genome = graphs[0], genomes[0]
latent, _ = latent_mean(model, graph)
with thresholded_bernoulli():
    decoded = free_decode(model, latent)
print("  greedy decode vs target:", compare(graph, decoded))
print("  greedy decoded attribute values per node (index 8..):")
for index, attributes in enumerate(decoded["node_attributes"]):
    values = {k: round(scalar(v), 4) for k, v in attributes.items() if not k.startswith("pin_")}
    if values:
        target = graph.node_attributes[index] if index < len(graph.node_attributes) else None
        print(f"     {index:2d} {short_type(torch.as_tensor(decoded['node_types']).reshape(-1)[index]):22s} decoded {values} | target {target}")
decoded_genome, report = to_genome(decoded, cfg.genome_config)
problems = elg.make_problems(8, random_seed=0)
reference = elg.score_rule(genome, cfg.genome_config, problems, 30)
print(f"  seed rule: {describe_update_rule(genome)!r} valid={reference.valid} final {reference.final_validation_log_ratio:.3f} area {reference.training_area_log_ratio:.3f}")
if decoded_genome is None:
    print("  decoded graph not readable:", report)
else:
    score = elg.score_rule(decoded_genome, cfg.genome_config, problems, 30)
    print(f"  decoded rule: {describe_update_rule(decoded_genome)!r} repairs {dict(report.repairs)}")
    print(f"  decoded rule valid={score.valid} final {score.final_validation_log_ratio:.3f} area {score.training_area_log_ratio:.3f}"
          f" | same structure {elg._structure_only(decoded_genome) == elg._structure_only(genome)}"
          f" | canonical 3 decimals equal {bridge.canonical_form(decoded_genome) == bridge.canonical_form(genome)}"
          f" | 1 decimal equal {bridge.canonical_form(decoded_genome, weight_decimals=1) == bridge.canonical_form(genome, weight_decimals=1)}")
