"""Diagnose a checkpoint written by v10_readme_run.py or v20_trainer_run.py: decode every training graph from
its own latent (encoder mean, or the fixed code of an oracle run).

usage: v21_diagnose.py CKPT.pt [--samples 20] [--show-values]
"""
import argparse
import math

import torch

import vpatch  # noqa: F401  (classes needed to unpickle patched models)
from vcommon import (
    decode_row, edge_pairs, genome_to_graph_data, greedy_structure, latent_means, minimum_nodes, neat_config,
    read_genome, register_update_rule_vocabulary, same_structure, set_seed, structure_probabilities, threshold_draws,
)

parser = argparse.ArgumentParser()
parser.add_argument("ckpt")
parser.add_argument("--samples", type=int, default=20)
parser.add_argument("--show-values", action="store_true")
parser.add_argument("--table-only", action="store_true", help="per-decision probabilities only, no free-running decode")
args = parser.parse_args()

set_seed(2024)
register_update_rule_vocabulary()
config = neat_config()
state = torch.load(args.ckpt, weights_only=False)
model, rules, names = state["model"], state["train_rules"], state["names"]
graphs = [genome_to_graph_data(g) for g in rules]
if state.get("auditor_flags"):
    # the auditor's prototypes are attached by closures that pickle does not keep; re-attach them (inference only)
    import common as auditor_common

    auditor_common.install_interventions(model, state["auditor_flags"], graphs, state.get("codes"))
    print("auditor prototypes re-attached:", state["auditor_flags"])
decoder = model.decoder
positional = isinstance(decoder.node_rnn, vpatch.StepAwareNodeGRU)
codes = state.get("codes")
print("checkpoint %s | epoch %s | optimizer steps %s | active dims %d of %d" % (
    args.ckpt.split("/")[-1], state.get("epoch"), state.get("steps"), int(model.graph_latent_mask.sum()), model.graph_latent_mask.numel()))

means, sigmas = latent_means(model, graphs)
latents = codes if codes is not None else means
active = model.graph_latent_mask.bool()
distances = torch.cdist(latents, latents)
off = distances[~torch.eye(len(graphs), dtype=torch.bool)]
noise = sigmas[:, active].pow(2).sum(dim=1).sqrt()
print("latents: %s | pair distance min %.3f median %.3f max %.3f | posterior noise norm mean %.3f | centroid norm %.2f"
      % ("fixed codes" if codes is not None else "encoder means", off.min(), off.median(), off.max(), noise.mean(), latents.mean(dim=0).norm()))
if codes is None:
    close = [(names[i], names[j], round(float(distances[i, j]), 3)) for i in range(len(names)) for j in range(i + 1, len(names)) if distances[i, j] < 0.02]
    print("pairs of training graphs whose latent means are closer than 0.02:", close)

floor = minimum_nodes(decoder)
model.eval()


class TooSlow(Exception):
    pass


def _alarm(_signum, _frame):
    raise TooSlow()


import signal

signal.signal(signal.SIGALRM, _alarm)
stalled = {"n": 0}
EMPTY = {"nodes": 0, "count_ok": False, "types_ok": False, "edges_ok": False, "missing": -1, "extra": -1, "readable": False,
         "same": False, "repairs": None, "repair_detail": "decode did not return", "multi": 0, "identical": 0, "types": [], "edge_set": set()}


def safe_decode(latent):
    """decode_row with a 15 s limit: the free-running attribute-name loop of the decoder can fail to terminate."""
    signal.alarm(15)
    try:
        graph = decode_row(model, latent)
        signal.alarm(0)
        return graph
    except TooSlow:
        stalled["n"] += 1
        return None


def judge(decoded, graph, rule):
    if decoded is None:
        return dict(EMPTY)
    target_types = graph.node_types.tolist()
    types = torch.as_tensor(decoded["node_types"]).view(-1).tolist()
    target_edges, edges = edge_pairs(graph.edge_index), edge_pairs(decoded["edge_index"])
    genome, report = read_genome(decoded, config)
    multi = identical = 0
    for attrs in decoded["node_attributes"]:
        values = [float(torch.as_tensor(v).view(-1)[0]) for k, v in attrs.items() if k not in ("pin_role", "pin_slot_index")]
        if len(values) >= 2:
            multi += 1
            identical += int(max(values) - min(values) == 0.0)
    return {
        "nodes": len(types), "count_ok": len(types) == len(target_types), "types_ok": types == target_types,
        "edges_ok": edges == target_edges, "missing": len(target_edges - edges), "extra": len(edges - target_edges),
        "readable": genome is not None, "same": same_structure(genome, rule),
        "repairs": None if genome is None else sum(report.repairs.values()),
        "repair_detail": None if genome is None else dict(report.repairs), "multi": multi, "identical": identical,
        "types": types, "edge_set": edges,
    }


print("minimum node count forced at inference:", floor)
if not positional:
    print("\n== per-decision probabilities from the graph's own latent (verifier's re-implementation of the structure pass) ==")
    print("rule        nodes | stop wrong | types wrong | true edges missed spurious | mean p(true edge) / p(non-edge) | P(exact count) | P(exact edges)")
totals = {"stop": 0, "types": 0, "edges": 0, "all": 0}
probabilities = {}
for name, graph, latent in zip(names, graphs, latents):
    if positional:
        break
    count = int(graph.node_types.numel())
    stop, type_logits, edge_probability = structure_probabilities(decoder, latent, count)
    stop_target = torch.zeros(count + 1)
    stop_target[count] = 1.0
    considered = torch.arange(count + 1) >= floor
    stop_wrong = int((((stop > 0.5).float() != stop_target) & considered).sum())
    types_wrong = int((type_logits.argmax(dim=1) != graph.node_types).sum())
    target = torch.zeros(count, count)
    for a, b in graph.edge_index.t().tolist():
        target[a, b] = 1.0
    upper = torch.triu(torch.ones(count, count), diagonal=1).bool()
    p, t = edge_probability[upper], target[upper]
    missed, spurious = int(((t == 1) & (p <= 0.5)).sum()), int(((t == 0) & (p > 0.5)).sum())
    log_count = float(torch.log((1 - stop[floor:count]).clamp_min(1e-30)).sum() + torch.log(stop[count].clamp_min(1e-30)))
    log_edges = float(torch.log(torch.where(t == 1, p, 1 - p).clamp_min(1e-30)).sum())
    probabilities[name] = (math.exp(log_count), math.exp(log_edges))
    totals["stop"] += stop_wrong == 0
    totals["types"] += types_wrong == 0
    totals["edges"] += missed == 0 and spurious == 0
    totals["all"] += stop_wrong == 0 and types_wrong == 0 and missed == 0 and spurious == 0
    print("%-10s %6d | %10d | %5d of %2d | %10d %6d %8d | %14.3f / %.3f | %14.2e | %13.2e"
          % (name, count, stop_wrong, types_wrong, count, int(t.sum()), missed, spurious,
             float(p[t == 1].mean()) if (t == 1).any() else float("nan"), float(p[t == 0].mean()), math.exp(log_count), math.exp(log_edges)))
if not positional:
    print("graphs with every thresholded decision right: stop %(stop)d, types %(types)d, edges %(edges)d, all three %(all)d of" % totals, len(graphs))

if args.table_only:
    raise SystemExit
print("\n== free-running decode from the graph's own latent ==")
print("rule       | sampled x%d: exact count, exact types, exact edges, readable, same structure | thresholded: nodes/target "
      "types_ok missing/extra readable same repairs | agrees with verifier's own greedy pass" % args.samples)
summary = {"sampled_same": 0, "greedy_same": 0, "greedy_exact": 0, "greedy_same_no_repair": 0, "multi": 0, "identical": 0}
signatures = []
for name, graph, rule, latent in zip(names, graphs, rules, latents):
    sampled = [judge(safe_decode(latent), graph, rule) for _ in range(args.samples)]
    with threshold_draws():
        greedy_graph = safe_decode(latent)
    greedy = judge(greedy_graph, graph, rule)
    agreement = "n/a"
    if not positional:
        own_types, own_edges = greedy_structure(decoder, latent)
        agreement = str(own_types == greedy["types"] and own_edges == greedy["edge_set"])
    signatures.append((tuple(greedy["types"]), tuple(sorted(greedy["edge_set"]))))
    count_of = lambda key: sum(1 for c in sampled if c[key])
    summary["sampled_same"] += count_of("same")
    summary["greedy_same"] += greedy["same"]
    summary["greedy_exact"] += greedy["count_ok"] and greedy["types_ok"] and greedy["edges_ok"]
    summary["greedy_same_no_repair"] += greedy["same"] and greedy["repairs"] == 0
    summary["multi"] += greedy["multi"] + sum(c["multi"] for c in sampled)
    summary["identical"] += greedy["identical"] + sum(c["identical"] for c in sampled)
    expected = ""
    if name in probabilities:
        expected = " | expected from probabilities: count %.1f, edges %.1f" % (args.samples * probabilities[name][0], args.samples * probabilities[name][1])
    print("%-10s | %2d %2d %2d %2d %2d | %3d/%2d %-5s %2d/%3d %-5s %-5s %s | %s%s"
          % (name, count_of("count_ok"), count_of("types_ok"), count_of("edges_ok"), count_of("readable"), count_of("same"),
             greedy["nodes"], graph.node_types.numel(), greedy["types_ok"], greedy["missing"], greedy["extra"], greedy["readable"],
             greedy["same"], greedy["repair_detail"], agreement, expected))
    if args.show_values and greedy["count_ok"] and greedy_graph is not None:
        for index in range(8, greedy["nodes"]):
            decoded_attrs = {k: round(float(torch.as_tensor(v).view(-1)[0]), 2) for k, v in greedy_graph["node_attributes"][index].items()
                             if k not in ("pin_role", "pin_slot_index")}
            print("      node %2d target %s decoded %s" % (index, graph.node_attributes[index], decoded_attrs))
print("same structure: sampled %d of %d decodes | thresholded %d of %d graphs (%d with zero bridge repairs) | thresholded with exact "
      "nodes+types+edges %d of %d" % (summary["sampled_same"], args.samples * len(graphs), summary["greedy_same"], len(graphs),
                                      summary["greedy_same_no_repair"], summary["greedy_exact"], len(graphs)))
print("distinct thresholded decodes (node types + edges) over the %d training graphs: %d" % (len(graphs), len(set(signatures))))
print("decoded nodes with >= 2 attributes: %d | of these, all attribute values bit-identical: %d" % (summary["multi"], summary["identical"]))
print("decodes that did not return within 15 s:", stalled["n"])
