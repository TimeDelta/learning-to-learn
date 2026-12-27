"""Where does the time go when decoding from the README-setting checkpoint?"""
import sys
import time

import torch

import vpatch  # noqa: F401
from vcommon import (decode_row, elg, genome_to_graph_data, greedy_structure, latent_means, neat_config, read_genome,
                     register_update_rule_vocabulary, set_seed, threshold_draws)

set_seed(5)
register_update_rule_vocabulary()
config = neat_config()
state = torch.load(sys.argv[1], weights_only=False)
model, rules, names = state["model"], state["train_rules"], state["names"]
graphs = [genome_to_graph_data(g) for g in rules]
means, _ = latent_means(model, graphs)
model.eval()
latent = means[names.index("sgd")]
for label in ("sampled", "sampled", "sampled", "thresholded"):
    start = time.perf_counter()
    if label == "thresholded":
        with threshold_draws():
            graph = decode_row(model, latent)
    else:
        graph = decode_row(model, latent)
    decode_seconds = time.perf_counter() - start
    edges = graph["edge_index"]
    edge_count = 0 if edges.numel() == 0 else edges.size(1)
    start = time.perf_counter()
    genome, report = read_genome(graph, config)
    read_seconds = time.perf_counter() - start
    start = time.perf_counter()
    if genome is not None:
        connections = len(genome.connections)
        structure = elg._structure_only(genome)
    else:
        connections = None
    structure_seconds = time.perf_counter() - start
    print("%-11s nodes %3d edges %4d | decode %.1f s | graph_to_genome %.2f s (readable %s, connections %s) | _structure_only %.2f s"
          % (label, len(graph["node_attributes"]), edge_count, decode_seconds, read_seconds, genome is not None, connections, structure_seconds), flush=True)
start = time.perf_counter()
types, edges = greedy_structure(model.decoder, latent)
print("verifier's structure-only greedy pass: nodes %d edges %d in %.1f s" % (len(types), len(edges), time.perf_counter() - start))
