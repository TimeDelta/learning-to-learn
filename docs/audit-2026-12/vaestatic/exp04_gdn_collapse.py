"""Exp 04: what does the GraphDeconvNet refinement keep of a node's own embedding?

For each seed graph, with its TRUE edges, pass two different random node-embedding matrices through the
decoder's two GDN layers (random weights, random non-zero biases so nothing is hidden by zero init).
A node whose refined embedding is identical for both inputs carries no information from the latent.
Then list groups of nodes (over all ten graphs) that get bit-identical refined embeddings although their
attribute targets differ: for those the attribute decoder cannot fit both targets, whatever its weights.
"""
from collections import defaultdict

import torch

from common import build, make_config, seed_everything, seed_rules
from update_rule_graph import INPUT_NAMES
from update_rule_vae_bridge import genome_to_graph_data

seed_everything(0)
config = make_config()
names, rules = seed_rules(config)
graphs = [genome_to_graph_data(g) for g in rules]
model, _trainer = build()
decoder = model.decoder
with torch.no_grad():
    for gdn in decoder.gdns:
        gdn.bias.normal_()  # zero-initialised in the repository; randomise to show the general case
hidden = decoder.node_head.out_features


def refine(edges, embeddings):
    out = embeddings
    with torch.no_grad():
        for gdn in decoder.gdns:
            out = gdn(edges, out)
    return out


print("rule       nodes | refined rows that ignore the input embeddings | distinct refined rows | of which computing nodes")
groups = defaultdict(list)
for name, graph in zip(names, graphs):
    count = graph.node_types.numel()
    first = refine(graph.edge_index, torch.randn(count, hidden))
    second = refine(graph.edge_index, torch.randn(count, hidden))
    ignores_input = (first - second).abs().max(dim=1).values < 1e-6
    distinct = len({tuple(round(float(v), 5) for v in row) for row in first})
    computing = [i for i in range(len(INPUT_NAMES), count) if "output_slot" in graph.node_attributes[i]]
    computing_ignoring = sum(1 for i in computing if ignores_input[i])
    print(
        "%-10s %5d | %3d of %3d | %3d | computing nodes %2d, of which latent-independent %2d"
        % (name, count, int(ignores_input.sum()), count, distinct, len(computing), computing_ignoring)
    )
    for i in range(count):
        if ignores_input[i]:
            key = tuple(round(float(v), 5) for v in first[i])
            attrs = graph.node_attributes[i]
            groups[key].append((name, i, {k: round(float(v), 3) for k, v in sorted(attrs.items())}))

print("\nlatent-independent refined embeddings shared by nodes with different attribute targets:")
for key, members in groups.items():
    targets = {tuple(sorted(attrs.items())) for _, _, attrs in members}
    if len(targets) > 1:
        slots = sorted({attrs.get("output_slot") for _, _, attrs in members if "output_slot" in attrs})
        weights = sorted({attrs.get("weight_log10") for _, _, attrs in members if "weight_log10" in attrs})
        kinds = "computing" if slots else ("weight" if weights else "pin")
        print(
            "  %3d nodes share one embedding | kind=%s | distinct attribute targets=%d | output_slot values %s | "
            "weight_log10 range %s"
            % (len(members), kinds, len(targets), slots, (weights[0], weights[-1]) if weights else None)
        )
