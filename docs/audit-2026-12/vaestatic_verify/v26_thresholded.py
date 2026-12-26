"""Thresholded free-running decode of every training rule from its own latent (encoder mean or fixed code):
the repository's decoder with torch.bernoulli(p) -> p > 0.5, and the verifier's own structure-only pass."""
import signal
import sys
import time

import torch

import vpatch  # noqa: F401
from vcommon import (decode_row, edge_pairs, genome_to_graph_data, greedy_structure, latent_means, neat_config, read_genome,
                     register_update_rule_vocabulary, same_structure, set_seed, threshold_draws)

set_seed(0)
register_update_rule_vocabulary()
config = neat_config()
state = torch.load(sys.argv[1], weights_only=False)
model, rules, names = state["model"], state["train_rules"], state["names"]
graphs = [genome_to_graph_data(g) for g in rules]
if state.get("auditor_flags"):
    # the auditor's prototypes are attached by closures that pickle does not keep; re-attach them (inference only)
    import common as auditor_common

    auditor_common.install_interventions(model, state["auditor_flags"], graphs, state.get("codes"))
    print("auditor prototypes re-attached:", state["auditor_flags"])
means, _ = latent_means(model, graphs)
latents = state.get("codes") if state.get("codes") is not None else means
model.eval()
positional = isinstance(model.decoder.node_rnn, vpatch.StepAwareNodeGRU)


class TooSlow(Exception):
    pass


def alarm(_s, _f):
    raise TooSlow()


signal.signal(signal.SIGALRM, alarm)
signatures, own_signatures = [], []
counts = {"exact": 0, "same": 0, "same_no_repair": 0, "count_exact": 0, "count_within_2": 0, "types_exact": 0, "edges_exact": 0}
start = time.perf_counter()
for name, graph, rule, latent in zip(names, graphs, rules, latents):
    target_types, target_edges = graph.node_types.tolist(), edge_pairs(graph.edge_index)
    own = "n/a"
    if not positional:
        own_types, own_edges = greedy_structure(model.decoder, latent)
        own_signatures.append((tuple(own_types), tuple(sorted(own_edges))))
    signal.alarm(40)
    try:
        with threshold_draws():
            decoded = decode_row(model, latent)
        signal.alarm(0)
    except TooSlow:
        torch.bernoulli = torch.bernoulli if not hasattr(threshold_draws, "saved") else torch.bernoulli
        print("%-10s decode did not return in 40 s (own pass: %d nodes, %d edges)" % (name, len(own_types), len(own_edges)), flush=True)
        continue
    types = torch.as_tensor(decoded["node_types"]).view(-1).tolist()
    edges = edge_pairs(decoded["edge_index"])
    signatures.append((tuple(types), tuple(sorted(edges))))
    if not positional:
        own = str(own_types == types and own_edges == edges)
    genome, report = read_genome(decoded, config)
    same = same_structure(genome, rule)
    repairs = None if genome is None else dict(report.repairs)
    total_repairs = None if genome is None else sum(report.repairs.values())
    counts["exact"] += types == target_types and edges == target_edges
    counts["count_exact"] += len(types) == len(target_types)
    counts["count_within_2"] += abs(len(types) - len(target_types)) <= 2
    counts["types_exact"] += types == target_types
    counts["edges_exact"] += edges == target_edges
    counts["same"] += same
    counts["same_no_repair"] += same and total_repairs == 0
    print("%-10s nodes %3d (target %2d) | types exact %-5s | true edges missed %2d of %2d, spurious %3d | readable %-5s same structure %-5s "
          "repairs %s | own pass agrees %s"
          % (name, len(types), len(target_types), types == target_types, len(target_edges - edges), len(target_edges),
             len(edges - target_edges), genome is not None, same, total_repairs if not same else repairs, own), flush=True)
print("thresholded decodes over %d rules: exact node count %d (within two: %d) | exact types %d | exact edges %d | exact nodes+types+edges %d | "
      "same structure %d (with zero repairs %d) | distinct decoded structures %d | node counts %s | %.0f s"
      % (len(names), counts["count_exact"], counts["count_within_2"], counts["types_exact"], counts["edges_exact"], counts["exact"],
         counts["same"], counts["same_no_repair"], len(set(signatures)), sorted({len(s[0]) for s in signatures}), time.perf_counter() - start), flush=True)
if own_signatures:
    print("verifier's own structure-only pass: distinct structures %d | node counts %s" % (len(set(own_signatures)), sorted({len(s[0]) for s in own_signatures})))
