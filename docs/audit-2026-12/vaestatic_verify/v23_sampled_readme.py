"""README-setting checkpoint: the script's own (sampled) decode, N draws per training rule from its latent mean.
Each bridge read + structure comparison runs under a time limit so that a pathological decode cannot stall the run."""
import collections
import signal
import sys
import time

import torch

import vpatch  # noqa: F401
from vcommon import (decode_row, edge_pairs, genome_to_graph_data, latent_means, neat_config, read_genome,
                     register_update_rule_vocabulary, same_structure, set_seed)

samples = int(sys.argv[2])
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 10
set_seed(int(sys.argv[4]) if len(sys.argv) > 4 else 0)
register_update_rule_vocabulary()
config = neat_config()
state = torch.load(sys.argv[1], weights_only=False)
model, rules, names = state["model"], state["train_rules"], state["names"]
graphs = [genome_to_graph_data(g) for g in rules]
means, _ = latent_means(model, graphs)
model.eval()


class TooSlow(Exception):
    pass


def alarm(_signum, _frame):
    raise TooSlow()


signal.signal(signal.SIGALRM, alarm)
total = collections.Counter()
start_all = time.perf_counter()
for name, graph, rule, latent in zip(names, graphs, rules, means):
    target_types, target_edges = graph.node_types.tolist(), edge_pairs(graph.edge_index)
    row = collections.Counter()
    sizes, slow_sizes, repairs_when_same = [], [], []
    for _ in range(samples):
        signal.alarm(6)
        try:
            decoded = decode_row(model, latent)
            signal.alarm(0)
        except TooSlow:
            row["decode_stalled"] += 1
            continue
        types = torch.as_tensor(decoded["node_types"]).view(-1).tolist()
        edges = edge_pairs(decoded["edge_index"])
        sizes.append(len(types))
        row["exact_count"] += len(types) == len(target_types)
        row["exact_types"] += types == target_types
        row["exact_edges"] += edges == target_edges
        row["exact_graph"] += types == target_types and edges == target_edges
        signal.alarm(limit)
        try:
            genome, report = read_genome(decoded, config)
            same = same_structure(genome, rule)
            signal.alarm(0)
        except TooSlow:
            row["timed_out"] += 1
            slow_sizes.append((len(types), len(edges)))
            continue
        row["readable"] += genome is not None
        row["same"] += same
        if same:
            repairs_when_same.append(sum(report.repairs.values()))
    total.update(row)
    sizes.sort()
    print("%-10s target nodes %2d | sampled node counts min %3d median %3d max %3d | exact count %2d types %2d edges %2d whole graph %2d | "
          "readable %2d same structure %2d (repairs in those: %s) | decodes that did not return in 6 s: %d | comparisons over %d s: %d %s"
          % (name, len(target_types), sizes[0], sizes[len(sizes) // 2], sizes[-1], row["exact_count"], row["exact_types"],
             row["exact_edges"], row["exact_graph"], row["readable"], row["same"], repairs_when_same, row["decode_stalled"], limit,
             row["timed_out"], slow_sizes), flush=True)
print("all rules: %d sampled decodes | exact node count %d | exact types %d | exact edges %d | exact graph %d | readable %d | "
      "same structure %d | decodes that did not return %d | comparisons that exceeded %d s: %d | %.0f s"
      % (samples * len(names), total["exact_count"], total["exact_types"], total["exact_edges"], total["exact_graph"],
         total["readable"], total["same"], total["decode_stalled"], limit, total["timed_out"], time.perf_counter() - start_all), flush=True)
