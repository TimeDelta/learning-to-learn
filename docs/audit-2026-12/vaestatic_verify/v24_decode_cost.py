"""Cost of single sampled decodes from the README-setting checkpoint: nodes, edges, calls of the attribute-name GRU."""
import signal
import sys
import time

import torch

import vpatch  # noqa: F401
from vcommon import decode_row, genome_to_graph_data, latent_means, register_update_rule_vocabulary, set_seed

set_seed(int(sys.argv[3]))
register_update_rule_vocabulary()
state = torch.load(sys.argv[1], weights_only=False)
model, rules, names = state["model"], state["train_rules"], state["names"]
graphs = [genome_to_graph_data(g) for g in rules]
means, _ = latent_means(model, graphs)
model.eval()
decoder = model.decoder
print("max_attributes_per_node", decoder.max_attributes_per_node, "| max_nodes", decoder.max_nodes, "| max_edges_per_node",
      decoder.max_edges_per_node, "| max_edges_per_graph", decoder.max_edges_per_graph, "| eos bias base/slope",
      decoder.attr_eos_bias_base, decoder.attr_eos_bias_slope, "| vocabulary", list(model.shared_attr_vocab.name_to_index))
calls = {"name": 0, "edge": 0}
decoder.attr_name_rnn.register_forward_hook(lambda *a: calls.__setitem__("name", calls["name"] + 1))
decoder.edge_rnn.register_forward_hook(lambda *a: calls.__setitem__("edge", calls["edge"] + 1))


class TooSlow(Exception):
    pass


def alarm(_s, _f):
    raise TooSlow()


signal.signal(signal.SIGALRM, alarm)
latent = means[names.index(sys.argv[2])]
for draw in range(int(sys.argv[4])):
    calls["name"] = calls["edge"] = 0
    start = time.perf_counter()
    signal.alarm(20)
    try:
        graph = decode_row(model, latent)
        signal.alarm(0)
        edges = graph["edge_index"]
        attribute_counts = [len([k for k in a if k not in ("pin_role", "pin_slot_index")]) for a in graph["node_attributes"]]
        print("draw %2d: nodes %3d edges %4d | edge-GRU calls %6d | name-GRU calls %7d | max attributes on a node %d | %.2f s"
              % (draw, len(graph["node_attributes"]), 0 if edges.numel() == 0 else edges.size(1), calls["edge"], calls["name"],
                 max(attribute_counts), time.perf_counter() - start), flush=True)
    except TooSlow:
        print("draw %2d: not finished after 20 s | edge-GRU calls %6d | name-GRU calls %7d" % (draw, calls["edge"], calls["name"]), flush=True)
