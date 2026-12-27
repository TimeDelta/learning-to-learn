"""Exp 06: for a checkpoint whose thresholded decode has the right nodes, types and edges, what do the decoded
attributes look like? Prints target vs decoded attribute values per non-pin node and the bridge's verdict.

usage: exp06_attributes.py CKPT.pt
"""
import sys

import torch

from common import (
    compare_graph,
    decode_one,
    greedy_bernoulli,
    install_interventions,
    make_config,
    seed_everything,
    seed_rules,
    structure_only,
    to_genome,
)
from update_rule_graph import INPUT_NAMES
from update_rule_vae_bridge import genome_to_graph_data, register_update_rule_vocabulary

seed_everything(0)
register_update_rule_vocabulary()
config = make_config()
all_names, all_rules = seed_rules(config)
state = torch.load(sys.argv[1], weights_only=False)
model = state["model"]
names = state["names"]
rules = [all_rules[all_names.index(n)] for n in names]
graphs = [genome_to_graph_data(g) for g in rules]
flags = state.get("flags", {})
install_interventions(model, {k: v for k, v in flags.items() if k in ("gdn_identity", "oracle_latent", "name_conditioned_values", "positional_structure")}, graphs, state.get("codes"))
model.eval()
gdn_out = []
model.decoder.gdns[-1].register_forward_hook(lambda m, i, o: gdn_out.append(o.detach()))


def scalar(value):
    return round(float(torch.as_tensor(value).reshape(-1)[0]), 2)


for name, graph, rule in zip(names, graphs, rules):
    with torch.no_grad():
        batch_vector = torch.zeros(graph.node_types.numel(), dtype=torch.long)
        mu, _ = model.encode(graph.node_types, graph.edge_index, [graph.node_attributes], batch_vector, num_graphs=1)
        gdn_out.clear()
        with greedy_bernoulli():
            decoded = decode_one(model, mu[0] * model.graph_latent_mask)
    comparison = compare_graph(decoded, graph)
    genome, report = to_genome(decoded, config)
    same = genome is not None and structure_only(genome) == structure_only(rule)
    print(
        "\n%s: nodes %d/%d types_ok=%s edges missing/extra=%d/%d | readable=%s same_structure=%s"
        % (name, comparison["decoded_nodes"], comparison["target_nodes"], comparison["types_all_equal"],
           comparison["edges_missing"], comparison["edges_extra"], genome is not None, same)
    )
    if genome is None:
        print("   bridge error:", report)
    else:
        print("   bridge repairs:", dict(report.repairs))
    refined = gdn_out[-1]
    row_id = {}
    count = min(comparison["decoded_nodes"], comparison["target_nodes"])
    for index in range(len(INPUT_NAMES), count):
        target = {k: scalar(v) for k, v in sorted(graph.node_attributes[index].items())}
        got = {k: scalar(v) for k, v in sorted(decoded["node_attributes"][index].items()) if k in target}
        extra = sorted(k for k in decoded["node_attributes"][index] if k not in target)
        key = tuple(round(float(v), 4) for v in refined[index])
        group = row_id.setdefault(key, len(row_id))
        print("   node %2d  embedding-group %d  target %s\n            decoded %s%s" % (index, group, target, got, (" extra names " + str(extra)) if extra else ""))
