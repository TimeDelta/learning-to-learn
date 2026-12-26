"""Shared helpers for the vaestatic audit scratch scripts. Run with cwd=/home/user/learning-to-learn."""
import copy
import math
import os
import random
import sys
import warnings

import numpy as np
import torch

REPO = "/home/user/learning-to-learn"
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
torch.set_num_threads(1)
warnings.filterwarnings("ignore")

import neat  # noqa: E402

import evaluate_latent_guidance as elg  # noqa: E402
import search_space_compression as ssc  # noqa: E402
from evolve_update_rules import OBJECTIVES, FinalValidationLoss, RuleComplexity, TrainingLossArea  # noqa: E402
from update_rule_graph import INPUT_NAMES, UpdateRuleGenome, build_seed_genomes, rule_complexity  # noqa: E402
from update_rule_vae_bridge import (  # noqa: E402
    UndecodableGraphError,
    canonical_form,
    genome_to_graph_data,
    graph_to_genome,
    register_update_rule_vocabulary,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_config():
    return neat.Config(
        UpdateRuleGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        os.path.join(REPO, "neat-config-update-rules"),
    )


def seed_rules(config):
    """The ten seed rules with their default learning rates (no tuning, no scoring)."""
    genomes = build_seed_genomes(config.genome_config)
    return list(genomes.keys()), list(genomes.values())


def dummy_fitness(genome, index: int):
    """Stand-in fitness targets so no rule has to be scored: distinct, positive, finite."""
    return {
        FinalValidationLoss: 0.5 + 0.03 * index,
        TrainingLossArea: 0.4 + 0.04 * index,
        RuleComplexity: float(rule_complexity(genome)),
    }


def build(latent_dimension=16, learning_rate=1e-3):
    return elg.build_vae(latent_dimension, learning_rate)


def add_rules(trainer, rules):
    trainer.add_data(
        [genome_to_graph_data(g) for g in rules],
        [dummy_fitness(g, i) for i, g in enumerate(rules)],
        invalid_flags=[False] * len(rules),
    )


class greedy_bernoulli:
    """Context manager: torch.bernoulli(p) -> (p > 0.5), i.e. threshold instead of sample."""

    def __enter__(self):
        self._orig = torch.bernoulli
        torch.bernoulli = lambda p, *a, **k: (p > 0.5).to(p.dtype)
        return self

    def __exit__(self, *exc):
        torch.bernoulli = self._orig


def decode_one(model, latent_row):
    decoded = model.decode(latent_row.view(1, -1))
    graphs = decoded[0] if isinstance(decoded, tuple) else decoded
    return graphs[0]


def to_genome(graph, config, key=1):
    try:
        genome, report = graph_to_genome(
            graph["node_types"], graph["edge_index"], graph["node_attributes"], config.genome_config, genome_key=key
        )
    except (UndecodableGraphError, ValueError, KeyError) as error:
        return None, str(error)
    return genome, report


def structure_only(genome):
    return elg._structure_only(genome)


def edge_set(edge_index):
    edge_index = torch.as_tensor(edge_index)
    if edge_index.numel() == 0:
        return set()
    return set(map(tuple, edge_index.t().tolist()))


def compare_graph(decoded, target):
    """Raw comparison of a decoded graph dict with a target Data: node count, types, edges."""
    target_types = target.node_types.tolist()
    decoded_types = torch.as_tensor(decoded["node_types"]).view(-1).tolist()
    same_count = len(decoded_types) == len(target_types)
    common = min(len(decoded_types), len(target_types))
    type_matches = sum(1 for a, b in zip(decoded_types[:common], target_types[:common]) if a == b)
    target_edges = edge_set(target.edge_index)
    decoded_edges = edge_set(decoded["edge_index"])
    return {
        "target_nodes": len(target_types),
        "decoded_nodes": len(decoded_types),
        "same_node_count": same_count,
        "type_matches": type_matches,
        "types_all_equal": same_count and type_matches == len(target_types),
        "target_edges": len(target_edges),
        "decoded_edges": len(decoded_edges),
        "edges_missing": len(target_edges - decoded_edges),
        "edges_extra": len(decoded_edges - target_edges),
        "edges_all_equal": target_edges == decoded_edges,
    }


# ---- interventions applied by monkeypatching instances only (the repository is never edited) ----------
def graph_key(node_types, node_attributes) -> str:
    types = tuple(int(v) for v in torch.as_tensor(node_types).view(-1).tolist())
    attrs = tuple(tuple(sorted((k, round(float(v), 6)) for k, v in a.items())) for a in node_attributes)
    return repr((types, attrs))


def install_oracle_latent(model, graphs, codes):
    """Replace model.encode by a lookup of a fixed, well separated code per training graph (logvar = -20)."""
    table = {graph_key(g.node_types, g.node_attributes): codes[i] for i, g in enumerate(graphs)}

    def encode(node_types, edge_index, node_attributes, batch, num_graphs=None):
        per_graph_types = ssc.group_node_types(node_types, batch, num_graphs)
        per_graph_attrs = ssc.group_node_attributes(node_attributes, batch)
        mu = torch.stack([table[graph_key(t, a)] for t, a in zip(per_graph_types, per_graph_attrs)])
        return mu, torch.full_like(mu, -20.0)

    model.encode = encode


class NameConditionedValueRNN(torch.nn.Module):
    """Prototype fix: add a projection of the current attribute name's embedding to the value GRU's state.

    GraphDecoder.forward.add_attribute starts attr_val_rnn from the node embedding and a zero input for every
    attribute, so all attributes of one node decode to the same value. The decoder calls
    shared_attr_vocab.ensure_index(name) right before add_attribute; a hook on it records the name.
    """

    def __init__(self, inner, vocab_holder, holder):
        super().__init__()
        self.inner = inner
        self.project = torch.nn.Linear(vocab_holder[0].embedding.embedding_dim, inner.hidden_size)
        self.vocab_holder = vocab_holder  # list, so the vocabulary is not registered twice as a submodule
        self.holder = holder

    def forward(self, value_input, value_hidden):
        name_vector = self.vocab_holder[0].embedding.weight[self.holder["name_index"]].detach()
        return self.inner(value_input, value_hidden + self.project(name_vector).view(1, 1, -1))


def install_name_conditioning(model, trainer=None):
    decoder, vocab = model.decoder, model.shared_attr_vocab
    if not isinstance(decoder.attr_val_rnn, NameConditionedValueRNN):
        wrapper = NameConditionedValueRNN(decoder.attr_val_rnn, [vocab], {"name_index": vocab.eos_index})
        decoder.attr_val_rnn = wrapper
        if trainer is not None:
            trainer.optimizer.add_param_group({"params": list(wrapper.project.parameters())})
    wrapper = decoder.attr_val_rnn
    wrapper.vocab_holder = [vocab]
    original = type(vocab).ensure_index

    def ensure_index(name):
        index = original(vocab, name)
        wrapper.holder["name_index"] = index
        return index

    vocab.ensure_index = ensure_index


class PositionalNodeRNN(torch.nn.Module):
    """Prototype: the node GRU gets a learned embedding of the step index instead of a zero-width input."""

    def __init__(self, hidden_size, max_steps=512, dim=32):
        super().__init__()
        self.cell = torch.nn.GRUCell(dim, hidden_size)
        self.position = torch.nn.Embedding(max_steps, dim)
        self.state = {"t": 0}

    def forward(self, _empty_input, hidden):
        t = min(self.state["t"], self.position.num_embeddings - 1)
        self.state["t"] += 1
        return self.cell(self.position.weight[t].view(1, -1), hidden)


class SourceAwareEdgeRNN(torch.nn.Module):
    """Prototype: at edge step i the edge GRU gets the embedding of candidate source node i (and the previous
    edge probability, as before) instead of the previous edge probability alone."""

    def __init__(self, hidden_size):
        super().__init__()
        self.cell = torch.nn.GRUCell(hidden_size + 1, hidden_size)
        self.state = {"i": 0, "embeddings": []}

    def forward(self, edge_in, hidden):
        i = self.state["i"]
        self.state["i"] += 1
        source = self.state["embeddings"][i]
        return self.cell(torch.cat([source.view(1, -1), edge_in.view(1, 1)], dim=1), hidden)


_POSITIONAL_HOOKS = []


def install_positional_structure(model, trainer=None):
    decoder = model.decoder
    if not isinstance(decoder.node_rnn, PositionalNodeRNN):
        hidden = decoder.node_head.in_features
        decoder.node_rnn = PositionalNodeRNN(hidden)
        decoder.edge_rnn = SourceAwareEdgeRNN(hidden)
        if trainer is not None:
            trainer.optimizer.add_param_group(
                {"params": list(decoder.node_rnn.parameters()) + list(decoder.edge_rnn.parameters())}
            )
    node_rnn, edge_rnn = decoder.node_rnn, decoder.edge_rnn

    def start_graph(_module, _inputs, _output):
        node_rnn.state["t"] = 0
        edge_rnn.state["embeddings"] = []

    def new_node(_module, _inputs, output):
        edge_rnn.state["embeddings"].append(output.reshape(-1))
        edge_rnn.state["i"] = 0

    _POSITIONAL_HOOKS.append(decoder.node_hidden_state_init.register_forward_hook(start_graph))
    _POSITIONAL_HOOKS.append(decoder.node_head.register_forward_hook(new_node))


def install_per_graph_decode(model):
    """Emulate moving the GDN + attribute block of GraphDecoder.forward inside its `for l` loop: call the
    original forward once per latent row with that graph's teacher targets and merge graphs and loss sums."""
    decoder = model.decoder
    original = type(decoder).forward

    def pick(targets, index):
        return None if targets is None else [targets[index]]

    def forward(latent, teacher_attr_targets=None, teacher_adj_targets=None, teacher_attr_value_targets=None,
                teacher_node_types=None):
        graphs, totals = [], {}
        for index in range(latent.size(0)):
            out = original(
                decoder,
                latent[index : index + 1],
                teacher_attr_targets=pick(teacher_attr_targets, index),
                teacher_adj_targets=pick(teacher_adj_targets, index),
                teacher_attr_value_targets=pick(teacher_attr_value_targets, index),
                teacher_node_types=pick(teacher_node_types, index),
            )
            if isinstance(out, tuple):
                for key, value in out[1].items():
                    totals[key] = value if key not in totals else totals[key] + value
                out = out[0]
            graphs.extend(out)
        return (graphs, totals) if totals else graphs

    decoder.forward = forward


def install_interventions(model, flags, graphs=None, codes=None, trainer=None):
    if flags.get("per_graph_decode"):
        install_per_graph_decode(model)
    if flags.get("name_conditioned_values"):
        install_name_conditioning(model, trainer)
    if flags.get("positional_structure"):
        install_positional_structure(model, trainer)
    if flags.get("no_noise"):
        model.reparameterize = lambda mu, logvar, mask: mu if mask is None else mu * mask
    if flags.get("gdn_identity"):
        for gdn in model.decoder.gdns:
            gdn.forward = lambda edge_index, x: x
    if flags.get("no_prune"):
        model.prune_latent_dims = lambda num_prune=1: None
    if flags.get("oracle_latent"):
        install_oracle_latent(model, graphs, codes)


def remove_interventions(model):
    for name in ("reparameterize", "prune_latent_dims", "encode"):
        model.__dict__.pop(name, None)
    model.decoder.__dict__.pop("forward", None)
    while _POSITIONAL_HOOKS:
        _POSITIONAL_HOOKS.pop().remove()
    if isinstance(model.decoder.edge_rnn, SourceAwareEdgeRNN):
        model.decoder.edge_rnn.state = {"i": 0, "embeddings": []}
    for gdn in model.decoder.gdns:
        gdn.__dict__.pop("forward", None)
    model.shared_attr_vocab.__dict__.pop("ensure_index", None)
    if isinstance(model.decoder.attr_val_rnn, NameConditionedValueRNN):
        model.decoder.attr_val_rnn.vocab_holder = []
