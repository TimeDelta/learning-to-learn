"""Exp 03: where does a trained checkpoint fail to return its own training graphs?

usage: exp03_diagnose.py CKPT.pt [--samples 20]
For every training graph, decoding from its own latent mean:
  * teacher-forced per-decision probabilities (stop, node type, edge), read with forward hooks
  * the probability that Bernoulli sampling returns the exact node count / the exact edge set
  * free-running decodes: sampled (what evaluate_latent_guidance.decode_latents does) and thresholded
"""
import argparse
import math

import torch

from common import (
    compare_graph,
    decode_one,
    greedy_bernoulli,
    install_interventions,
    make_config,
    seed_everything,
    seed_rules,
    ssc,
    structure_only,
    to_genome,
)
from update_rule_vae_bridge import genome_to_graph_data, register_update_rule_vocabulary

parser = argparse.ArgumentParser()
parser.add_argument("ckpt")
parser.add_argument("--samples", type=int, default=20)
args = parser.parse_args()

seed_everything(123)
register_update_rule_vocabulary()
config = make_config()
all_names, all_rules = seed_rules(config)
state = torch.load(args.ckpt, weights_only=False)
model, trainer = state["model"], state["trainer"]
names = state["names"]
rules = [all_rules[all_names.index(n)] for n in names]
graphs = [genome_to_graph_data(g) for g in rules]
flags = state.get("flags", {})
install_interventions(model, {k: v for k, v in flags.items() if k in ("gdn_identity", "oracle_latent", "name_conditioned_values", "positional_structure")}, graphs, state.get("codes"))
decoder = model.decoder
mask = model.graph_latent_mask
print("checkpoint", args.ckpt, "| epochs", state["epochs_done"], "| args", state["args"])
print("active latent dims: %d of %d" % (int(mask.sum()), mask.numel()))
print("log_alpha_g:", [round(float(v), 2) for v in model.log_alpha_g.detach()])

embedding_weight = model.shared_attr_vocab.embedding.weight
held = any(p is embedding_weight for group in trainer.optimizer.param_groups for p in group["params"])
grad_norm = None if embedding_weight.grad is None else float(embedding_weight.grad.norm())
other = [p.grad.norm().item() for p in model.parameters() if p.grad is not None and p is not embedding_weight]
print(
    "attribute-name embedding: rows=%d held_by_optimizer=%s accumulated_grad_norm=%s | norm of all other grads=%.3f"
    % (embedding_weight.shape[0], held, grad_norm, math.sqrt(sum(v * v for v in other)))
)

# ---- latent statistics -------------------------------------------------------------------------
model.eval()
mus, stds = [], []
with torch.no_grad():
    for graph in graphs:
        batch_vector = torch.zeros(graph.node_types.numel(), dtype=torch.long)
        mu, logvar = model.encode(graph.node_types, graph.edge_index, [graph.node_attributes], batch_vector, num_graphs=1)
        mus.append(mu[0] * mask)
        stds.append(torch.exp(0.5 * ssc._sanitize_logvar(logvar[0])) * mask)
mus, stds = torch.stack(mus), torch.stack(stds)
active = mask.bool()
pair = torch.cdist(mus, mus)
off_diagonal = pair[~torch.eye(len(graphs), dtype=torch.bool)]
noise_norm = stds[:, active].pow(2).sum(dim=1).sqrt()
print(
    "latent means: |mu| per active dim mean %.2f | posterior std per active dim mean %.3f (min %.3f max %.3f)"
    % (mus[:, active].abs().mean(), stds[:, active].mean(), stds[:, active].min(), stds[:, active].max())
)
print(
    "distance between latent means of two training graphs: min %.2f median %.2f | norm of posterior noise: mean %.2f"
    % (off_diagonal.min(), off_diagonal.median(), noise_norm.mean())
)

# ---- hooks -------------------------------------------------------------------------------------
record = {"stop": [], "type": [], "edge": [], "gdn": []}
decoder.stop_head.register_forward_hook(lambda m, i, o: record["stop"].append(o.detach().view(-1)))
decoder.type_head.register_forward_hook(lambda m, i, o: record["type"].append(o.detach().view(-1)))
decoder.edge_head.register_forward_hook(lambda m, i, o: record["edge"].append(o.detach().view(-1)))
decoder.gdns[-1].register_forward_hook(lambda m, i, o: record["gdn"].append(o.detach()))


def clear():
    for values in record.values():
        values.clear()


def teacher_forced(graph, latent):
    """Train-mode decode with the trainer's targets; returns per-decision probabilities."""
    count = graph.node_types.numel()
    attrs = [graph.node_attributes]
    attr_targets = ssc.build_teacher_attr_targets(attrs, None, model.shared_attr_vocab)
    value_targets = ssc.build_teacher_attr_value_targets(attrs, None, model.shared_attr_vocab, model.max_value_dim)
    adj_targets = ssc.build_teacher_adj_targets(graph.edge_index, torch.zeros(count, dtype=torch.long), [count])
    clear()
    model.train()
    with torch.no_grad():
        _decoded, aux = model.decode(
            latent.view(1, -1),
            teacher_attr_targets=attr_targets,
            teacher_adj_targets=adj_targets,
            teacher_attr_value_targets=value_targets,
            teacher_node_types=[graph.node_types],
        )
    model.eval()
    stop_probability = torch.sigmoid(torch.cat(record["stop"]))  # count + 1 entries
    type_logits = torch.stack(record["type"])  # count rows
    edge_probability = torch.sigmoid(torch.cat(record["edge"])) if record["edge"] else torch.zeros(0)
    adjacency = adj_targets[0]
    edge_targets = torch.tensor([float(adjacency[i, t]) for t in range(count) for i in range(t)])
    return stop_probability, type_logits, edge_probability, edge_targets, aux


minimum_nodes = max(decoder._min_required_nodes, decoder._resolved_required_input_slots() + len(decoder.required_output_slots), 1)
print("\nminimum (forced) node count at inference:", minimum_nodes)
print("\n== teacher-forced decisions from the latent mean (threshold 0.5 / argmax) ==")
print("rule       nodes | stop wrong | types wrong | edges: true  missed  spurious | P(sample has exact node count) | "
      "P(sample has exact edge set) | E[spurious sampled edges]")
totals = {"stop_ok": 0, "types_ok": 0, "edges_ok": 0, "all_ok": 0}
tf_results = []
for name, graph, mu in zip(names, graphs, mus):
    count = graph.node_types.numel()
    stop_p, type_logits, edge_p, edge_t, aux = teacher_forced(graph, mu)
    stop_target = torch.zeros(count + 1)
    stop_target[count] = 1.0
    considered = torch.arange(count + 1) >= minimum_nodes  # earlier steps are forced to continue at inference
    stop_wrong = int((((stop_p > 0.5).float() != stop_target) & considered).sum())
    log_p_count = float((torch.log((1 - stop_p[minimum_nodes:count]).clamp_min(1e-30)).sum() + torch.log(stop_p[count].clamp_min(1e-30))))
    types_wrong = int((type_logits.argmax(dim=1) != graph.node_types).sum())
    predicted_edge = edge_p > 0.5
    missed = int(((edge_t == 1) & ~predicted_edge).sum())
    spurious = int(((edge_t == 0) & predicted_edge).sum())
    log_p_edges = float(torch.log(torch.where(edge_t == 1, edge_p, 1 - edge_p).clamp_min(1e-30)).sum())
    expected_spurious = float(edge_p[edge_t == 0].sum())
    mean_p_true = float(edge_p[edge_t == 1].mean()) if (edge_t == 1).any() else float("nan")
    mean_p_false = float(edge_p[edge_t == 0].mean())
    tf_results.append((mean_p_true, mean_p_false))
    totals["stop_ok"] += stop_wrong == 0
    totals["types_ok"] += types_wrong == 0
    totals["edges_ok"] += (missed == 0 and spurious == 0)
    totals["all_ok"] += (stop_wrong == 0 and types_wrong == 0 and missed == 0 and spurious == 0)
    print(
        "%-10s %5d | %10d | %5d of %2d | %11d %7d %9d | %30.2e | %27.2e | %6.1f"
        % (name, count, stop_wrong, types_wrong, count, int(edge_t.sum()), missed, spurious, math.exp(log_p_count),
           math.exp(log_p_edges), expected_spurious)
    )
print("graphs with every thresholded decision right: stop %(stop_ok)d, types %(types_ok)d, edges %(edges_ok)d, all three %(all_ok)d of" % totals, len(graphs))
print("mean edge probability on true edges / on non-edges, per graph:", ["%.3f/%.3f" % pair_ for pair_ in tf_results])

# ---- free-running decodes ----------------------------------------------------------------------


def judge(decoded, graph, rule):
    comparison = compare_graph(decoded, graph)
    genome, _report = to_genome(decoded, config)
    comparison["readable"] = genome is not None
    comparison["same_structure"] = genome is not None and structure_only(genome) == structure_only(rule)
    return comparison


print("\n== free-running decode from the latent mean ==")
print("rule       | sampled x%d: exact node count, exact types, exact edges, readable, same structure | thresholded: "
      "nodes(decoded/target) types_ok edges(missing/extra) readable same_structure distinct_gdn_rows" % args.samples)
summary = {"sampled_same": 0, "greedy_same": 0, "greedy_raw_exact": 0}
greedy_signatures = []
for name, graph, rule, mu in zip(names, graphs, rules, mus):
    sampled = []
    with torch.no_grad():
        for _ in range(args.samples):
            sampled.append(judge(decode_one(model, mu), graph, rule))
        clear()
        with greedy_bernoulli():
            greedy_graph = decode_one(model, mu)
    refined = record["gdn"][-1]
    distinct_rows = len({tuple(round(float(v), 5) for v in row) for row in refined})
    greedy = judge(greedy_graph, graph, rule)
    greedy_signatures.append(
        (tuple(torch.as_tensor(greedy_graph["node_types"]).view(-1).tolist()), tuple(sorted(map(tuple, torch.as_tensor(greedy_graph["edge_index"]).t().tolist()))))
    )
    count_of = lambda key: sum(1 for c in sampled if c[key])
    summary["sampled_same"] += count_of("same_structure")
    summary["greedy_same"] += greedy["same_structure"]
    summary["greedy_raw_exact"] += greedy["same_node_count"] and greedy["types_all_equal"] and greedy["edges_all_equal"]
    print(
        "%-10s | %2d %2d %2d %2d %2d | %2d/%2d %-5s %2d/%2d %-5s %-5s %d of %d"
        % (
            name,
            count_of("same_node_count"), count_of("types_all_equal"), count_of("edges_all_equal"), count_of("readable"),
            count_of("same_structure"),
            greedy["decoded_nodes"], greedy["target_nodes"], greedy["types_all_equal"], greedy["edges_missing"],
            greedy["edges_extra"], greedy["readable"], greedy["same_structure"], distinct_rows, refined.shape[0],
        )
    )
print(
    "same structure: sampled %d of %d decodes; thresholded %d of %d graphs; thresholded with exact nodes+types+edges %d of %d"
    % (summary["sampled_same"], args.samples * len(graphs), summary["greedy_same"], len(graphs),
       summary["greedy_raw_exact"], len(graphs))
)
print("distinct thresholded decodes (node types + edges) over the %d training graphs: %d" % (len(graphs), len(set(greedy_signatures))))
