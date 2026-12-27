"""Exp 05d: in a trained, unmodified model, do the attributes of one node decode to different values?
usage: exp05d_values_identical.py CKPT.pt [CKPT2.pt ...]"""
import sys

import torch

from common import decode_one, greedy_bernoulli, install_interventions, make_config, seed_everything, seed_rules
from update_rule_vae_bridge import genome_to_graph_data, register_update_rule_vocabulary

seed_everything(0)
register_update_rule_vocabulary()
config = make_config()
all_names, all_rules = seed_rules(config)
for path in sys.argv[1:]:
    state = torch.load(path, weights_only=False)
    model, names = state["model"], state["names"]
    graphs = [genome_to_graph_data(all_rules[all_names.index(n)]) for n in names]
    flags = state.get("flags", {})
    install_interventions(model, {k: v for k, v in flags.items() if k in ("gdn_identity", "oracle_latent", "name_conditioned_values", "positional_structure")}, graphs, state.get("codes"))
    model.eval()
    nodes, identical, target_nodes_distinct = 0, 0, 0
    with torch.no_grad():
        for graph in graphs:
            batch_vector = torch.zeros(graph.node_types.numel(), dtype=torch.long)
            mu, _ = model.encode(graph.node_types, graph.edge_index, [graph.node_attributes], batch_vector, num_graphs=1)
            for sampled in (False, True):
                if sampled:
                    decoded = decode_one(model, mu[0] * model.graph_latent_mask)
                else:
                    with greedy_bernoulli():
                        decoded = decode_one(model, mu[0] * model.graph_latent_mask)
                for attrs in decoded["node_attributes"]:
                    values = [round(float(v.reshape(-1)[0]), 5) for k, v in attrs.items() if k not in ("pin_role", "pin_slot_index")]
                    if len(values) >= 2:
                        nodes += 1
                        identical += len(set(values)) == 1
            for attrs in graph.node_attributes:
                if len(attrs) >= 2 and len(set(round(float(v), 5) for v in attrs.values())) > 1:
                    target_nodes_distinct += 1
    print("%s\n   decoded nodes with >= 2 attributes: %d | of these, all attribute values identical: %d | training-graph nodes "
          "whose attributes are NOT all equal: %d" % (path.split("/")[-1], nodes, identical, target_nodes_distinct))
