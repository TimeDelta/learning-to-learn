"""Verifier helpers (written independently of the auditor's common.py). Import with cwd = repository root."""
import math
import os
import random
import sys
import warnings

import numpy as np
import torch

REPO = "/home/user/learning-to-learn"
if REPO not in sys.path:
    sys.path.insert(0, REPO)
if os.path.join(REPO, "scripts") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "scripts"))
torch.set_num_threads(1)
warnings.filterwarnings("ignore")

import neat  # noqa: E402

import search_space_compression as ssc  # noqa: E402

# The repository is read-only for the verifier: GraphDecoder writes a JSON file under the current working
# directory from _emit_pin_debug_snapshot. Replace it by a counter unless a script opts back in.
SNAPSHOT_CALLS = []
_ORIGINAL_SNAPSHOT = ssc.GraphDecoder._emit_pin_debug_snapshot


def _count_snapshot(self, node_attributes):
    SNAPSHOT_CALLS.append(len(node_attributes))


ssc.GraphDecoder._emit_pin_debug_snapshot = _count_snapshot

import evaluate_latent_guidance as elg  # noqa: E402
from evolve_update_rules import FinalValidationLoss, RuleComplexity, TrainingLossArea  # noqa: E402
from update_rule_graph import INPUT_NAMES, UpdateRuleGenome, build_seed_genomes, rule_complexity  # noqa: E402
from update_rule_vae_bridge import (  # noqa: E402
    UndecodableGraphError,
    genome_to_graph_data,
    graph_to_genome,
    register_update_rule_vocabulary,
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def neat_config():
    return neat.Config(
        UpdateRuleGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        os.path.join(REPO, "neat-config-update-rules"),
    )


def seeds(config):
    genomes = build_seed_genomes(config.genome_config)
    return list(genomes), list(genomes.values())


def placeholder_fitness(genome, position):
    return {
        FinalValidationLoss: 0.6 + 0.02 * position,
        TrainingLossArea: 0.5 + 0.03 * position,
        RuleComplexity: float(rule_complexity(genome)),
    }


def teacher_targets(model, graph):
    """The four teacher arguments OnlineTrainer.train builds, for one graph."""
    count = int(graph.node_types.numel())
    attrs = [graph.node_attributes]
    names = ssc.build_teacher_attr_targets(attrs, None, model.shared_attr_vocab)
    values = ssc.build_teacher_attr_value_targets(attrs, None, model.shared_attr_vocab, max_value_dim=model.max_value_dim)
    adjacency = ssc.build_teacher_adj_targets(graph.edge_index, torch.zeros(count, dtype=torch.long), [count])
    return dict(
        teacher_attr_targets=names,
        teacher_attr_value_targets=values,
        teacher_adj_targets=adjacency,
        teacher_node_types=[graph.node_types],
    )


def edge_pairs(edge_index):
    edge_index = torch.as_tensor(edge_index)
    if edge_index.numel() == 0:
        return set()
    return {(int(a), int(b)) for a, b in edge_index.t().tolist()}


def minimum_nodes(decoder):
    return max(decoder._min_required_nodes, decoder._resolved_required_input_slots() + len(decoder.required_output_slots), 1)


@torch.no_grad()
def structure_probabilities(decoder, latent_row, node_count):
    """Re-implementation of the structure part of GraphDecoder.forward (no sampling, no caps): returns the
    stop probability at steps 0..node_count, the type logits of nodes 0..node_count-1 and the edge
    probability matrix p[i, t] for i < t. Uses only the decoder's own layers."""
    hidden = torch.relu(decoder.node_hidden_state_init(latent_row.view(-1))).unsqueeze(0)
    stop, type_logits = [], []
    edge_probability = torch.zeros(node_count, node_count)
    for t in range(node_count + 1):
        hidden = decoder.node_rnn(torch.zeros(1, 0), hidden)
        stop.append(torch.sigmoid(decoder.stop_head(hidden)).item())
        if t == node_count:
            break
        embedding = decoder.node_head(hidden).squeeze(0)
        type_logits.append(decoder.type_head(embedding))
        hidden_edge, edge_input = hidden, torch.zeros(1, 1)
        for i in range(t):
            hidden_edge = decoder.edge_rnn(edge_input, hidden_edge)
            p = torch.sigmoid(decoder.edge_head(hidden_edge).view(-1))
            edge_probability[i, t] = p
            edge_input = p.unsqueeze(0)
    return torch.tensor(stop), torch.stack(type_logits), edge_probability


@torch.no_grad()
def greedy_structure(decoder, latent_row):
    """Free-running structure decode with every Bernoulli draw replaced by a 0.5 threshold, written from the
    decoder's layers (not by patching torch.bernoulli). Applies the same node-count floor and continue decay
    as GraphDecoder.forward. Returns (node types, edge set)."""
    floor = minimum_nodes(decoder)
    hidden = torch.relu(decoder.node_hidden_state_init(latent_row.view(-1))).unsqueeze(0)
    types, edges, t = [], set(), 0
    while True:
        if t > decoder.max_nodes:
            break
        hidden = decoder.node_rnn(torch.zeros(1, 0), hidden)
        continue_probability = 1.0 - torch.sigmoid(decoder.stop_head(hidden))
        if t >= floor:
            continue_probability = decoder._apply_node_continue_decay(continue_probability, t, floor)
            if not bool((continue_probability > 0.5).item()) and t > 0:
                break
        embedding = decoder.node_head(hidden).squeeze(0)
        types.append(int(decoder.type_head(embedding).argmax()))
        hidden_edge, edge_input = hidden, torch.zeros(1, 1)
        for i in range(t):
            hidden_edge = decoder.edge_rnn(edge_input, hidden_edge)
            p = torch.sigmoid(decoder.edge_head(hidden_edge).view(-1))
            if bool((p > 0.5).item()):
                edges.add((i, t))
            edge_input = p.unsqueeze(0)
        t += 1
    return types, edges


class threshold_draws:
    """with threshold_draws(): every torch.bernoulli(p) returns (p > 0.5)."""

    def __enter__(self):
        self.saved = torch.bernoulli
        torch.bernoulli = lambda probability, *args, **kwargs: (probability > 0.5).to(probability.dtype)

    def __exit__(self, *exc):
        torch.bernoulli = self.saved


@torch.no_grad()
def decode_row(model, latent_row):
    out = model.decode(latent_row.view(1, -1))
    graphs = out[0] if isinstance(out, tuple) else out
    return graphs[0]


def read_genome(graph, config, key=1):
    try:
        return graph_to_genome(graph["node_types"], graph["edge_index"], graph["node_attributes"], config.genome_config, genome_key=key)
    except (UndecodableGraphError, ValueError, KeyError) as error:
        return None, error


def same_structure(genome, original):
    """The condition scripts/evaluate_latent_guidance.py:327-333 counts as same_structure_ignoring_constants."""
    from update_rule_vae_bridge import canonical_form

    return (
        genome is not None
        and canonical_form(genome, weight_decimals=0)[0] is not None
        and elg._structure_only(genome) == elg._structure_only(original)
    )


@torch.no_grad()
def latent_means(model, graphs):
    model.eval()
    rows, sigmas = [], []
    for graph in graphs:
        batch_vector = torch.zeros(graph.node_types.numel(), dtype=torch.long)
        mean, logvar = model.encode(graph.node_types, graph.edge_index, [graph.node_attributes], batch_vector, num_graphs=1)
        rows.append(mean[0] * model.graph_latent_mask)
        sigmas.append(torch.exp(0.5 * ssc._sanitize_logvar(logvar[0])) * model.graph_latent_mask)
    return torch.stack(rows), torch.stack(sigmas)
